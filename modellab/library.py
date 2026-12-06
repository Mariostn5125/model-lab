"""External model registry, test selections, and aggregate result history."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import fcntl
import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

from modellab import privacy
from modellab.domain import Result
from modellab.runner import _atomic_json
from modellab.sampling import Sampling, engine_options, sampler_values
from modellab.suites.schema import _constant, _pairs


ENGINES = ("openai", "llamacpp", "ik_llamacpp", "strata", "onecat_vllm")
SIZES = ("small", "medium", "big")
SETS = tuple(f"{suite}:{size}" for suite in ("tools", "rp") for size in SIZES)


class LibraryPathError(ValueError):
    """The external library path crossed the checkout boundary."""


def slug(value: object) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", value) is None or len(value) > 64:
        raise ValueError("model and preset IDs must be lowercase slugs")
    return value


def endpoint(value: object) -> str:
    if not isinstance(value, str) or len(value) > 2048 or any(ord(char) <= 32 or ord(char) >= 127 for char in value):
        raise ValueError("invalid endpoint URL")
    try:
        parts = urlsplit(value)
        if (parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None
                or parts.password is not None or "?" in value or "#" in value or parts.port == 0):
            raise ValueError
    except ValueError:
        raise ValueError("endpoint must be an HTTP(S) URL without credentials or query") from None
    return value


def _text(value: object, limit: int, *, empty: bool = False) -> str:
    if (not isinstance(value, str) or len(value) > limit or "\0" in value or
            not (empty or value.strip())):
        raise ValueError("invalid registry text")
    return value


def _list(value: object) -> list:
    if not isinstance(value, list) or len(value) > 128:
        raise ValueError("invalid registry list")
    return value


def preset(value: object) -> Sampling:
    if not isinstance(value, dict):
        raise ValueError("invalid preset")
    result = Sampling(sampler_values({k: v for k, v in value.items() if k != "engine_options"}),
                      engine_options(value.get("engine_options", {})))
    return result


@dataclass(frozen=True)
class ModelEntry:
    id: str
    display_name: str
    base_url: str
    served_model_id: str
    engine: str
    context_limit: int
    gguf: list[str] = field(default_factory=list)
    storage_shards: list[int] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    notes: str = ""
    api_key_env: str | None = None
    presets: dict[str, dict] = field(default_factory=dict)

    @classmethod
    def from_record(cls, value: object) -> "ModelEntry":
        required = {"id", "display_name", "base_url", "served_model_id", "engine", "context_limit"}
        if not isinstance(value, dict) or not required <= value.keys() or value.keys() - cls.__dataclass_fields__.keys():
            raise ValueError("missing or unsupported model fields")
        row = cls(**value)
        slug(row.id)
        _text(row.display_name, 256)
        endpoint(row.base_url)
        _text(row.served_model_id, 256)
        if row.engine not in ENGINES or type(row.context_limit) is not int or not 1 <= row.context_limit <= 2**31 - 1:
            raise ValueError("invalid engine or context limit")
        for path in _list(row.gguf):
            _text(path, 4096)
        indices = _list(row.storage_shards)
        if any(type(n) is not int or not 1 <= n <= len(row.gguf) for n in indices) or len(indices) != len(set(indices)):
            raise ValueError("storage shards must be unique 1-based GGUF positions")
        for tag in _list(row.tags):
            _text(tag, 128)
        _text(row.notes, 8192, empty=True)
        if row.api_key_env is not None and not privacy.pattern(row.api_key_env, r"[A-Za-z_][A-Za-z_0-9]{0,127}"):
            raise ValueError("expected an API key environment variable name")
        if not isinstance(row.presets, dict) or len(row.presets) > 64:
            raise ValueError("invalid presets")
        for name, options in row.presets.items():
            slug(name)
            preset(options)
        return row

    def sampling(self, name: str | None) -> Sampling:
        if name is None:
            return Sampling()
        if slug(name) not in self.presets:
            raise ValueError("unknown preset")
        return preset(self.presets[name])


def updates(items: list[str], allowed: set[str], *, numeric: set[str] = frozenset(),
            structured: set[str] = frozenset()) -> dict[str, object]:
    result = {}
    for item in items:
        key, separator, value = item.partition("=")
        key = key.replace("-", "_")
        if not separator or key not in allowed or key in result:
            raise ValueError("expected unique --set key=value fields")
        result[key] = (json.loads(value, object_pairs_hook=_pairs, parse_constant=_constant)
                       if key in numeric or key in structured else value)
    return result


class Library:
    def __init__(self, path: Path | None = None) -> None:
        try:
            self.root = privacy.scratch_path((path or Path(os.environ.get("MODELLAB_LIBRARY") or
                                                          "~/.local/share/modellab")).expanduser())
        except (RuntimeError, ValueError):
            raise LibraryPathError("library directory must resolve outside the workspace") from None

    def _model_path(self, model: str) -> Path:
        return self.root / "models" / (slug(model) + ".json")

    @staticmethod
    def _read(path: Path) -> object:
        with privacy.open_case(path, single_link=True) as handle:
            raw = handle.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise ValueError("library record exceeds size limit")
        try:
            return json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant)
        except (ValueError, RecursionError):
            raise ValueError("invalid library record") from None

    @staticmethod
    def _write(path: Path, value: object) -> None:
        # Keep records readable by the bounded library loader.
        if len(json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode()) >= 1024 * 1024:
            raise ValueError("library record exceeds size limit")
        with privacy.open_directory(path.parent, create=True):
            _atomic_json(path, value)

    @contextmanager
    def _locked(self):
        with privacy.open_directory(self.root, create=True) as directory:
            fd = os.open(".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=directory)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                yield
            finally:
                os.close(fd)

    def get(self, model: str) -> ModelEntry:
        try:
            row = ModelEntry.from_record(self._read(self._model_path(model)))
        except FileNotFoundError:
            raise ValueError("unknown registered model") from None
        if row.id != model:
            raise ValueError("registry file does not match model ID")
        return row

    def list(self) -> list[ModelEntry]:
        try:
            with privacy.open_directory(self.root / "models") as directory:
                names = os.listdir(directory)
        except FileNotFoundError:
            return []
        return [self.get(name[:-5]) for name in sorted(names) if name.endswith(".json") and not name.startswith(".")]

    def add(self, value: dict) -> ModelEntry:
        model = ModelEntry.from_record(value)
        path = self._model_path(model.id)
        with self._locked():
            with privacy.open_directory(path.parent, create=True) as directory:
                try:
                    os.stat(path.name, follow_symlinks=False, dir_fd=directory)
                except FileNotFoundError:
                    pass
                else:
                    raise ValueError("model already exists")
            self._write(path, asdict(model))
        return model

    def edit(self, model: str, changes: dict) -> ModelEntry:
        if "id" in changes or "presets" in changes:
            raise ValueError("model ID and presets use dedicated commands")
        with self._locked():
            row = ModelEntry.from_record({**asdict(self.get(model)), **changes})
            self._write(self._model_path(model), asdict(row))
        return row

    def remove(self, model: str) -> None:
        with self._locked():
            self.get(model)
            for path in (self._test_path(model), self._model_path(model)):
                self._unlink(path, missing_ok=True)

    @staticmethod
    def _unlink(path: Path, *, missing_ok: bool = False) -> None:
        try:
            with privacy.open_directory(path.parent) as directory:
                os.unlink(path.name, dir_fd=directory)
        except FileNotFoundError:
            if not missing_ok:
                raise

    def change_preset(self, model: str, name: str, value: dict | None, *, overwrite: bool = True) -> None:
        slug(name)
        with self._locked():
            row = asdict(self.get(model))
            if value is None:
                if name not in row["presets"]:
                    raise ValueError("unknown preset")
                del row["presets"][name]
            else:
                if name in row["presets"] and not overwrite:
                    raise ValueError("preset already exists; use --overwrite to replace it")
                preset(value)
                row["presets"][name] = value
            self._write(self._model_path(model), asdict(ModelEntry.from_record(row)))

    def _test_path(self, model: str) -> Path:
        return self.root / "tests" / (slug(model) + ".json")

    def selections(self, model: str) -> dict[str, str | None]:
        self.get(model)
        try:
            value = self._read(self._test_path(model))
        except FileNotFoundError:
            return {}
        if (not isinstance(value, dict) or value.keys() - set(SETS) or any(
                path is not None and (not isinstance(path, str) or not Path(path).is_absolute())
                for path in value.values())):
            raise ValueError("invalid test selections")
        return value

    def change_selection(self, model: str, selection: str, private_cases: Path | None = None, *, remove: bool = False) -> None:
        if selection not in SETS:
            raise ValueError("unknown test set")
        with self._locked():
            rows = self.selections(model)
            if remove:
                if selection not in rows:
                    raise ValueError("test set is not selected")
                del rows[selection]
            else:
                rows[selection] = str(privacy.case_path(private_cases, private=True)) if private_cases is not None else None
            self._write(self._test_path(model), rows)

    def save_summary(self, model: str, run_id: str, selection: str, status: str, result: Result | None) -> None:
        self.get(model)
        if not privacy.ATTEMPT_ID.fullmatch(run_id) or selection not in SETS or status not in ("complete", "partial"):
            raise ValueError("invalid test result identity")
        if result is not None:
            result = privacy.public_result(result, run_id, selection.split(":")[0])
        summary = {"set": selection, "run_id": run_id, "status": status,
                   "sample_count": result.sample_count if result is not None else 0,
                   "metrics": {key: metric.value for key, metric in result.metrics.items()} if result is not None else {},
                   "judge_mode": privacy.choice(result.settings.engine_options.get("judge_mode"),
                                                ("self_judged", "separate_judge")) if result is not None else None,
                   "reason_code": privacy._result_reason(result.reason_code) if result is not None else None}
        self.write_history(model, run_id, summary)

    def write_history(self, model: str, run_id: str, summary: dict[str, object]) -> None:
        """Store a caller-projected aggregate record under a neutral run ID."""
        self.get(model)
        if not privacy.ATTEMPT_ID.fullmatch(run_id):
            raise ValueError("invalid history run ID")
        path = self.root / "history" / slug(model) / (run_id + ".json")
        with privacy.open_directory(path.parent, create=True):
            _atomic_json(path, summary)
