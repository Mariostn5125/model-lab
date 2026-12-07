"""Reproducible run manifests and atomic aggregate checkpoints."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns, time_ns
from uuid import uuid4
from modellab.sampling import Sampling

from modellab import privacy
from modellab.benchmark import GENERATOR_VERSION, SpeedConfig, Tokenizer, prompt_cache_policy, run_speed_cell
from modellab.domain import HardwareProfile, Result, ResultStatus
from modellab.engines import EngineAdapter, LlamaCppAdapter
from modellab.errors import UserError
from modellab.engines.llama_cpp import LaunchCode
from modellab.engines.openai import OpenAIAdapter


@dataclass(frozen=True)
class ArtifactDigests:
    model_sha256: str | None = None
    quantization_sha256: str | None = None
    tokenizer_sha256: str | None = None

    def __post_init__(self) -> None:
        for value in (self.model_sha256, self.quantization_sha256, self.tokenizer_sha256):
            if value is not None and privacy.digest(value) is None:
                raise UserError("artifact identities must be lowercase SHA-256 digests")


@dataclass(frozen=True)
class SpeedRun:
    id: str
    status: str
    directory: Path
    results: tuple[Result, ...]
    v100_preflight: dict[str, object] | None = None


def _atomic_json(path: Path, value: object) -> None:
    with privacy.open_directory(path.parent) as directory:
        temporary = ".pending-" + uuid4().hex + ".json"
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path.name, src_dir_fd=directory, dst_dir_fd=directory)
        finally:
            try:
                os.unlink(temporary, dir_fd=directory)
            except FileNotFoundError:
                pass


_SOURCE_ROOT = Path(__file__).resolve().parents[1]
_SOURCE_ASSETS = ("bin/modellab", "suites/data/reasoning.json", "suites/data/tools.json", "suites/data/tools-v1.json",
                  "suites/data/rp.json")


def _git(root: Path, *args: str) -> bytes | None:
    try:
        return subprocess.run(["git", *args], cwd=root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=5, check=True, shell=False,
                              env={"PATH": os.defpath, "GIT_CONFIG_NOSYSTEM": "1",
                                   "GIT_CONFIG_GLOBAL": os.devnull}).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def _source_identity(root: Path = _SOURCE_ROOT) -> tuple[str | None, str | None]:
    revision_bytes = _git(root, "rev-parse", "--verify", "HEAD") or b""
    revision = privacy.pattern(revision_bytes.decode("ascii", errors="replace").strip(), r"(?:[a-f0-9]{40}|[a-f0-9]{64})")
    def fail(error: OSError) -> None:
        raise error

    snapshot = sha256()
    try:
        package = root / "modellab"
        if package.is_symlink():
            return revision, None
        sources = {root / name for name in _SOURCE_ASSETS}
        for directory, _, filenames in package.walk(on_error=fail):
            sources.update(directory / name for name in filenames if name.endswith(".py"))
        for path in sorted(sources):
            if path.resolve() != path:
                return revision, None
            snapshot.update(os.fsencode(path.relative_to(root)) + b"\0")
            try:
                with privacy.open_case(path) as handle:
                    snapshot.update(b"file\0" + file_digest(handle, "sha256").digest())
            except FileNotFoundError:
                snapshot.update(b"missing\0")
    except (OSError, RuntimeError, ValueError):
        return revision, None
    return revision, snapshot.hexdigest()


_VERSION = r"b?[0-9]{1,12}(?:\.[0-9]{1,12}){0,3}"
_ARCH = r"sm_[0-9]{2,3}"
_GPU_REASONS = {
    "conflicting_build_metadata", "pinned_fork_id_mismatch", "pinned_binary_digest_mismatch",
    "fork_identity_unverified", "invalid_reported_build_architectures", "invalid_reported_build_cuda_target",
    "build_architecture_configuration_mismatch", "build_cuda_configuration_mismatch", "nvidia_smi_missing",
    "gpu_visibility_unresolved", "driver_cuda_ceiling_unknown", "nvidia_smi_invalid_output",
    "profile_missing_sm70", "profile_cuda_target_mismatch", "build_architectures_unknown", "build_missing_sm70",
    "build_cuda_target_unknown", "build_cuda_target_mismatch", "device_sm70_absent", "driver_cuda_too_old",
    "gpu_probe_unverified", "nvidia_smi_invalid_probe_timeout", "nvidia_smi_probe_unavailable",
    "nvidia_smi_probe_output_limit", "nvidia_smi_probe_timeout", "nvidia_smi_probe_nonzero_exit",
    "nvidia_smi_probe_invalid_encoding",
}
_VERIFICATION = ("verified", "rejected", "unverified")


def _engine_manifest(adapter: EngineAdapter) -> dict[str, object]:
    engine: dict[str, object] = {"family": "unknown", "version": None, "binary_sha256": None}
    if isinstance(adapter, OpenAIAdapter):
        style = privacy.choice(adapter.engine_style, ("openai", "llamacpp"))
        engine.update(family="llama.cpp" if style == "llamacpp" else "openai_compatible",
                      socket_timeout_seconds=privacy.number(adapter._timeout))
        if (label := privacy.choice(adapter.engine_label, privacy.ENGINE_LABELS)) is not None:
            engine["label"] = label
    if not isinstance(adapter, LlamaCppAdapter):
        return engine
    settings = adapter.settings
    engine.update(
        family=privacy.choice(adapter.family, ("llama.cpp", "ik_llama.cpp", "strata", "onecat_vllm")),
        binary_sha256=privacy.digest(adapter.binary_sha256), version=privacy.pattern(adapter.version, _VERSION),
        revision=privacy.pattern(adapter.revision, r"[a-f0-9]{7,40}"),
        socket_timeout_seconds=privacy.number(adapter.request_timeout),
        ready_timeout_seconds=privacy.number(adapter.ready_timeout),
        settings={
            "context_size": privacy.number(settings.context_size), "n_gpu_layers": privacy.number(settings.n_gpu_layers),
            "tensor_split": [privacy.number(value) for value in settings.tensor_split],
            "expert_offload": privacy.choice(settings.expert_offload, ("none", "all"))
            or privacy.pattern(settings.expert_offload, r"[0-9]{1,5}-[0-9]{1,5}"),
            "key_cache_type": privacy.choice(settings.key_cache_type, ("f16", "q8_0", "q4_0")),
            "value_cache_type": privacy.choice(settings.value_cache_type, ("f16", "q8_0", "q4_0")),
            "flash_attention": privacy.choice(settings.flash_attention, ("on", "off", "auto")),
            "speculative_tokens": privacy.number(settings.speculative_tokens), "seed": privacy.number(settings.seed),
        },
        mtp_modes_started=sorted(mode for mode in privacy.MODES if mode in adapter._modes_used),
        last_error=adapter.last_error.value if isinstance(adapter.last_error, LaunchCode) else None,
        launch_count=privacy.number(adapter._launch_count),
    )
    if (serve := getattr(adapter, "serve_settings", None)) is not None:
        engine["serve_settings"] = {
            "gpu_memory_utilization": privacy.number(serve.gpu_memory_utilization),
            "tensor_parallel_size": privacy.number(serve.tensor_parallel_size),
            "kv_cache_dtype": privacy.choice(serve.kv_cache_dtype, ("auto", "fp8", "fp8_e4m3", "fp8_e5m2", "bfloat16")),
            "tool_call_parser": privacy.choice(serve.tool_call_parser, ("hermes", "llama3_json", "qwen3_coder", "mistral")),
        }
    if (build := getattr(adapter, "build_info", None)) is not None:
        engine["fork_build"] = {
            "fork_id": privacy.pattern(build.get("fork_id"), r"[A-Za-z0-9_-]{1,64}@[a-f0-9]{7,64}"),
            "binary_sha256": privacy.digest(build.get("binary_sha256")),
            "version_output_sha256": privacy.digest(build.get("version_output_sha256")),
            "build_architectures": [arch for value in build.get("build_architectures") or ()
                                    if (arch := privacy.pattern(value, _ARCH))],
            "build_cuda_target": privacy.pattern(build.get("build_cuda_target"), _VERSION),
            "status": privacy.choice(build.get("status"), _VERIFICATION),
            "reasons": [reason for reason in build.get("reasons", ()) if reason in _GPU_REASONS],
            "build_evidence": privacy.choice(build.get("build_evidence"),
                                             ("digest_pinned_configuration", "reported_build_metadata")),
        }
    if (check := getattr(adapter, "v100_check", None)) is not None:
        engine["v100_preflight"] = {
            "status": privacy.choice(check.status, _VERIFICATION),
            "reasons": [reason for reason in check.reasons if reason in _GPU_REASONS],
            "inventory": {
                "status": privacy.choice(check.inventory.status, _VERIFICATION),
                "driver_cuda_ceiling": privacy.pattern(check.inventory.driver_cuda_ceiling, _VERSION),
                "devices": [{"index": privacy.number(gpu.index), "architecture": privacy.pattern(gpu.architecture, _ARCH),
                             "memory_total_bytes": privacy.number(gpu.memory_total_bytes),
                             "driver_version": privacy.pattern(gpu.driver_version, _VERSION)}
                            for gpu in check.inventory.devices],
            },
        }
    return engine



def _profile_budgets(profile: HardwareProfile) -> dict[str, object]:
    return {"host_ram_budget_bytes": profile.host_ram_budget_bytes,
            "gpus": [{"slot": index, "usable_vram_bytes": gpu.usable_vram_bytes,
                      "reserved_margin_bytes": gpu.reserved_margin_bytes,
                      "architecture_constraints": [arch for value in gpu.architecture_constraints
                                                   if (arch := privacy.pattern(value, _ARCH))],
                      "cuda_target": privacy.pattern(gpu.cuda_target, _VERSION)}
                     for index, gpu in enumerate(profile.gpus)]}


def _identity(value: object) -> str | None:
    return value if isinstance(value, str) and privacy.ATTEMPT_ID.fullmatch(value) else None


def report_attempts(manifests: Iterable[Mapping[str, object]]) -> tuple[str, ...]:
    """Select one attempt per run lineage, preferring the latest complete attempt."""
    selected: dict[str, tuple[bool, int, str]] = {}
    for manifest in manifests:
        attempt = _identity(manifest.get("id"))
        group = _identity(manifest.get("run_group_id", attempt))
        ended = manifest.get("ended_at_ns")
        status = manifest.get("status")
        if attempt and group and type(ended) is int and status in ("complete", "partial"):
            candidate = (status == "complete", ended, attempt)
            selected[group] = max(candidate, selected.get(group, candidate))
    return tuple(selected[group][2] for group in sorted(selected))


class RunJournal:
    """One attempt, with a durable snapshot of each successful checkpoint."""

    def __init__(self, adapter: EngineAdapter, suite: str, *, runs_directory: Path | None, retry_of: str | None,
                 speed: SpeedConfig | None = None, output_tokens: int = 256,
                 source: str = "synthetic_builtin", min_count: int | None = None,
                 artifacts: ArtifactDigests = ArtifactDigests(), profile: HardwareProfile | None = None,
                 suite_version: int = 1, wall_clock: Callable[[], int] = time_ns,
                 sampling: Sampling | None = None, test_size: str | None = None,
                 judge_mode: str | None = None, judge_max_tokens: int = privacy.RP_JUDGE_MAX_TOKENS) -> None:
        if suite not in privacy.SUITES or (suite == "speed") != (speed is not None):
            raise UserError("invalid run suite")
        if type(suite_version) is not int or (suite_version != 1 and (suite != "tools" or suite_version != 2)):
            raise UserError("invalid run suite version")
        self.adapter, self.suite, self.wall_clock = adapter, suite, wall_clock
        self.id = "run-" + uuid4().hex
        root = privacy.output_root(runs_directory)
        self.started = wall_clock()
        revision, source_digest = _source_identity()
        if profile is None and isinstance(adapter, LlamaCppAdapter):
            profile = getattr(adapter, "profile", None)
        settings = {"output_tokens": output_tokens, "temperature": 0, "stream": False, "concurrency": 1,
                    "seed": None, "warmups": 0, "repeats": 1}
        if speed is not None:
            settings.update(model_context_limit=speed.model_context_limit, contexts=list(speed.contexts),
                            mtp_modes=list(speed.mtp_modes), output_tokens=speed.output_tokens, stream=speed.stream,
                            seed=speed.seed, warmups=speed.warmups, repeats=speed.repeats)
            sampling = speed.sampling
        if sampling is not None:
            sampling.validate()
            settings.update({key: value for key, value in sampling.settings.items() if key != "max_tokens"})
            if sampling.extra:
                settings["extra_engine_options_unrecorded"] = True
        if test_size is not None:
            if suite not in ("tools", "rp") or test_size not in ("small", "medium", "big"):
                raise UserError("invalid test set size")
            settings["test_size"] = test_size
        if judge_mode is not None:
            if suite != "rp" or judge_mode not in ("self_judged", "separate_judge"):
                raise UserError("invalid RP judge mode")
            settings.update(judge_mode=judge_mode, rubric=privacy.RP_RUBRIC_VERSION,
                            judge_temperature=0, judge_max_tokens=judge_max_tokens)
        source = privacy.choice(source, ("synthetic_builtin", "synthetic_file", "private", "synthetic_generated"))
        engine = _engine_manifest(adapter)
        self.manifest: dict[str, object] = {
            "schema_version": 1, "id": self.id, "attempt_id": self.id, "run_group_id": self.id, "retry_of": None,
            "suite": f"{suite}-v{suite_version}", "source": source, "status": "running", "created_at_ns": self.started,
            "started_at_ns": self.started, "ended_at_ns": None, "reason_code": None, "settings": settings,
            "engine": engine, "capabilities": privacy.public_capabilities(adapter.capabilities),
            "profile_id": privacy.public_profile_id(profile.id) if profile is not None else None,
            "hardware_budgets": _profile_budgets(profile) if profile is not None else None,
            "model_sha256": privacy.digest(artifacts.model_sha256),
            "quantization_sha256": privacy.digest(artifacts.quantization_sha256),
            "tokenizer_sha256": privacy.digest(artifacts.tokenizer_sha256),
            "python_version": ".".join(str(part) for part in sys.version_info[:3]),
            "package_git_revision": revision, "dirty_source_sha256": source_digest,
            "reproducibility": "partial_unverified_runtime",
            "seeded_execution": "server_and_hardware_determinism_unverified",
            "prompt_cache": prompt_cache_policy(adapter, distinct_prompts=speed is not None),
        }
        if speed is not None:
            self.manifest.update(generator=GENERATOR_VERSION, prompt_variation="distinct_leading_nonce_per_run_and_sample",
                                 concurrency=1, output_length="max_tokens_cap_exact_usage_checked_when_available")
        else:
            self.manifest.update(normalization_contract=f"per-case-v{suite_version}", min_count=min_count)
        if retry_of is not None:
            self.manifest.update(run_group_id=self._retry_group(root, retry_of), retry_of=retry_of)
        self.directory = root / self.id
        with privacy.open_directory(root, create=True) as directory:
            os.mkdir(self.id, dir_fd=directory)
        self.results: dict[str, Result] = {}

    def _retry_group(self, root: Path, attempt: str) -> str:
        if not _identity(attempt):
            raise UserError("invalid retry attempt")
        path = root / attempt / "manifest.json"
        try:
            with privacy.open_case(path) as handle:
                previous = json.loads(handle.read(1024 * 1024))
            group = _identity(previous.get("run_group_id", previous.get("id")))
            comparable = ("suite", "source", "settings", "min_count", "profile_id",
                          "model_sha256", "quantization_sha256", "tokenizer_sha256", "hardware_budgets", "prompt_cache")
            engine_keys = ("family", "label", "version", "binary_sha256", "settings", "serve_settings", "fork_build",
                           "socket_timeout_seconds")
            if (previous.get("id") != attempt or group is None
                    or any(previous.get(key) != self.manifest.get(key) for key in comparable)
                    or any(previous["engine"].get(key) != self.manifest["engine"].get(key) for key in engine_keys)):
                raise ValueError
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
            raise UserError("retry requires a compatible attempt in the same results directory") from None
        return group

    @property
    def status(self) -> str:
        return str(self.manifest["status"])

    @property
    def v100_preflight(self) -> dict[str, object] | None:
        engine = self.manifest["engine"]
        return engine.get("v100_preflight") if isinstance(engine, dict) else None

    def checkpoint(self, result: Result | None = None) -> None:
        updated = self.results.copy()
        if result is not None:
            public = privacy.public_result(result, self.id, self.suite)
            updated[public.id] = public
        _atomic_json(self.directory / "results.json", [item.to_dict() for item in updated.values()])
        self.results = updated

    def _finish(self, reason: str | None) -> None:
        self.manifest.update(status="partial" if reason else "complete", reason_code=reason,
                             ended_at_ns=max(self.started, self.wall_clock()),
                             engine=_engine_manifest(self.adapter))
        _atomic_json(self.directory / "manifest.json", self.manifest)

    def execute(self, work: Callable[[], str | None]) -> None:
        initialized = False
        try:
            self.checkpoint()
            initialized = True
            _atomic_json(self.directory / "manifest.json", self.manifest)
            reason = work()
        except KeyboardInterrupt:
            reason = "interrupted"
        except Exception:
            reason = "runner_error"
        try:
            if not initialized:
                self.checkpoint()
            self._finish(reason if reason is None or reason in privacy.RUN_CODES else "runner_error")
        except (KeyboardInterrupt, OSError) as error:
            self._finish("interrupted" if isinstance(error, KeyboardInterrupt) else "runner_error")


def run_speed(adapter: EngineAdapter, model: str, config: SpeedConfig, *,
              tokenizer: Tokenizer | None = None, runs_directory: Path | None = None,
              artifacts: ArtifactDigests = ArtifactDigests(), retry_of: str | None = None,
              profile: HardwareProfile | None = None,
              clock: Callable[[], int] = perf_counter_ns, wall_clock: Callable[[], int] = time_ns) -> SpeedRun:
    """Checkpoint aggregate cells/repeats. The caller owns the adapter."""
    journal = RunJournal(adapter, "speed", runs_directory=runs_directory, speed=config, source="synthetic_generated",
                         artifacts=artifacts, retry_of=retry_of, profile=profile, wall_clock=wall_clock)

    def work() -> str | None:
        for context in config.contexts:
            for mode in config.mtp_modes:
                cell = run_speed_cell(adapter, model, config, run_id=journal.id, input_tokens=context, mtp_mode=mode,
                                      tokenizer=tokenizer, clock=clock, progress=journal.checkpoint)
                journal.checkpoint(cell)
        return ("incomplete_matrix" if any(result.status != ResultStatus.COMPLETE for result in journal.results.values())
                else None)

    journal.execute(work)
    return SpeedRun(journal.id, journal.status, journal.directory, tuple(journal.results.values()),
                    journal.v100_preflight)
