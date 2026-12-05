"""Path, endpoint and serialization boundaries for public run artifacts."""

from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from ipaddress import ip_address
import json
import math
import os
from pathlib import Path
import re
from stat import S_ISREG
from typing import BinaryIO, TextIO
from uuid import uuid4
from urllib.parse import urlsplit

from modellab.benchmark import GENERATOR_VERSION, METRICS
from modellab.domain import ExperimentSettings, Metric, Result, ResultStatus
from modellab.engines import ErrorCode, Feature, Support

WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_MIN_COUNT = 5
ATTEMPT_ID = re.compile(r"run-[0-9a-f]{32}")
CACHE_POLICIES = ("disabled", "distinct_prompts", "uncontrolled")
MODES = ("off", "on", "uncontrolled")
SUITES = ("speed", "reasoning", "tools")
SUITE_COUNTS = ("case_count", "evaluated_count", "passed_count", "wrong_count", "invalid_outputs",
                "failure_count", "unsupported_count", "unattempted_count")
TOOL_COMPONENTS = ("function_choice", "required_calls", "arguments_valid", "arguments_match")
RUN_CODES = {"interrupted", "runner_error", "incomplete_suite", "incomplete_matrix"}
SPEED_ERRORS = {code.value for code in ErrorCode} | {
    "observed_input_exceeds_context_reserve", "input_length_mismatch", "output_length_mismatch",
}
RESULT_CODES = RUN_CODES | SPEED_ERRORS | {
    "group_suppressed", "context_limit_exceeded_with_output_reserve", "preflight_error",
    "measurement_in_progress", "measurement_failures", "warmup_failures",
}


def _resolve(path: Path, *, inside: bool, strict: bool) -> Path:
    try:
        # Keep both the supplied location and its symlink target on the correct side.
        lexical = Path(os.path.abspath(path))
        resolved = path.resolve(strict=strict)
        if any(location.is_relative_to(WORKSPACE) != inside for location in (lexical, resolved)):
            raise ValueError
        return resolved
    except (OSError, RuntimeError, ValueError):
        raise ValueError("invalid run path or path crosses the workspace boundary") from None


def output_root(path: Path | None) -> Path:
    return _resolve(path if path is not None else WORKSPACE / "runs", inside=True, strict=False)


def case_path(path: Path, *, private: bool) -> Path:
    return _resolve(path, inside=not private, strict=True)


def scratch_path(path: Path) -> Path:
    return _resolve(path, inside=False, strict=False)


@contextmanager
def open_directory(path: Path, *, create: bool = False) -> Iterator[int]:
    directory = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in path.parts[1:]:
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            try:
                child = os.open(part, flags, dir_fd=directory)
            except FileNotFoundError:
                if not create:
                    raise
                try:
                    os.mkdir(part, dir_fd=directory)
                except FileExistsError:
                    pass
                child = os.open(part, flags, dir_fd=directory)
            os.close(directory)
            directory = child
        yield directory
    finally:
        os.close(directory)


@contextmanager
def open_case(path: Path) -> Iterator[BinaryIO]:
    """Open the resolved regular file without following replacement symlinks."""
    with open_directory(path.parent) as directory:
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        try:
            if not S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("case path must be a regular file")
            handle = os.fdopen(fd, "rb")
        except BaseException:
            os.close(fd)
            raise
        with handle:
            yield handle


@contextmanager
def scratch_replay(path: Path) -> Iterator[TextIO]:
    """Create one owner-only replay file and remove it when the run exits."""
    with open_directory(path, create=True) as directory:
        name = "modellab-" + uuid4().hex + ".json"
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                yield handle
        finally:
            os.unlink(name, dir_fd=directory)


def local_endpoint(url: str | None) -> tuple[str, str, int | None, str]:
    """Accept an explicit HTTP(S) literal loopback address without DNS lookup."""
    try:
        if not url or any(ord(char) <= 32 or ord(char) >= 127 for char in url):
            raise ValueError
        parts = urlsplit(url)
        address = parts.hostname
        if (parts.scheme not in ("http", "https") or not address or "%" in address
                or not ip_address(address).is_loopback or parts.username is not None
                or parts.password is not None or parts.query or parts.fragment):
            raise ValueError
        path = parts.path.rstrip("/")
        return parts.scheme, address, parts.port, path if path.endswith("/v1") else path + "/v1"
    except (TypeError, ValueError):
        raise ValueError("private cases require an explicit loopback endpoint or managed engine") from None


def pattern(value: object, expression: str) -> str | None:
    return value if isinstance(value, str) and re.fullmatch(expression, value, re.ASCII) else None


def digest(value: object) -> str | None:
    return pattern(value, r"[0-9a-f]{64}")


def number(value: object) -> int | float | None:
    if type(value) is int or (type(value) is float and math.isfinite(value)):
        return value
    return None


def choice(value: object, allowed: tuple[str, ...] | set[str]) -> str | None:
    return str(value) if isinstance(value, str) and value in allowed else None


def public_profile_id(value: str) -> str:
    builtins = {"rtx4080super-16g", "rtx3080-20g", "v100-32g-pcie", "rtx2060-6g", "mixed-v100-rtx4080super"}
    return value if value in builtins else "profile-sha256-" + sha256(value.encode()).hexdigest()


def public_capabilities(capabilities: object) -> dict[str, str]:
    fields = (*[feature.value for feature in Feature], "disable_prompt_cache", "gpu_layers", "tensor_split",
              "expert_offload", "flash_attention", "speculative_tokens", "gpu_memory_utilization",
              "tensor_parallel_size", "kv_cache_dtype")
    return {name: value.value for name in fields if isinstance(value := getattr(capabilities, name, None), Support)}


_SPEED_NUMBERS = ("input_tokens_requested", "seed", "model_context_limit", "warmups", "repeats",
                  "measured_attempts", "failure_count", "warmup_failure_count")
_OPTION_VALUES = {
    "mtp_mode": MODES,
    "input_length_verification": ("not_checked", "verified_chat", "content_only", "tokenizer_failed",
                                  "tokenizer_unavailable", "tokenizer_invalid", "exact_length_not_found", "mixed_verification"),
    "output_length_verification": ("not_checked", "verified_usage", "unverified_usage_missing"),
    "prompt_cache": CACHE_POLICIES,
    "generation_seed": ("requested_server_compliance_unverified", "adapter_uncontrolled"),
    "temperature": ("0",),
    "generator": (GENERATOR_VERSION,),
    "context_limit_source": ("caller_asserted",),
    "cache_types": ("uncontrolled_schema_placeholders",),
    "stream": ("true", "false"),
    "spread": ("max_minus_min",),
    "median_integer_rounding": ("half_up",),
    "context_tokens": ("unmeasured_schema_placeholder",),
    "suite": ("tools-v1", "reasoning-v1"),
}


def _result_options(options: dict[str, str]) -> dict[str, str]:
    public = {key: value for key, allowed in _OPTION_VALUES.items() if (value := choice(options.get(key), allowed))}
    for key in _SPEED_NUMBERS:
        if (value := pattern(options.get(key), r"[0-9]{1,10}")) is not None:
            public[key] = value
    timeout = options.get("socket_timeout_seconds")
    if timeout == "adapter_defined" or pattern(timeout, r"[0-9]{1,6}(?:\.[0-9]+)?(?:e[+-][0-9]+)?"):
        public["socket_timeout_seconds"] = timeout
    if "error_counts" in options:
        try:
            errors = json.loads(options["error_counts"])
        except (ValueError, RecursionError):
            errors = None
        if isinstance(errors, dict):
            public["error_counts"] = json.dumps({key: value for key, value in errors.items()
                                                 if key in SPEED_ERRORS and type(value) is int and value >= 0},
                                                sort_keys=True)
    return public


def _result_reason(value: str | None) -> str | None:
    if value is None or value in RESULT_CODES:
        return value
    # Speed preflight can append a sequence of engine-neutral feature codes.
    for code in ErrorCode:
        prefix = code.value + "_"
        if value.startswith(prefix):
            remaining = value[len(prefix):]
            features = [feature.value for feature in Feature]
            while remaining:
                match = next((name for name in features if remaining == name or remaining.startswith(name + "_")), None)
                if match is None:
                    break
                if remaining == match:
                    return value
                features.remove(match)
                remaining = remaining[len(match) + 1:]
    return "runner_error"


def public_result(result: Result, run_id: str, suite: str) -> Result:
    """Project a domain result onto the supported output schema."""
    settings = result.settings
    options = _result_options(settings.engine_options)
    if suite == "speed":
        units = {**METRICS, **{name + "_samples": "count" for name in METRICS}, "failure_count": "count"}
        cell = options["input_tokens_requested"] + "-" + options["mtp_mode"]
        identifier, group = run_id + "-" + cell, "speed-" + cell
    else:
        units = {**dict.fromkeys(SUITE_COUNTS, "count"), "pass_rate": "fraction"}
        if suite == "tools":
            units.update({name + "_passed": "count" for name in TOOL_COMPONENTS})
        identifier, group = run_id + "-aggregate", suite + "-aggregate"
    reason = _result_reason(result.reason_code)
    if result.status in (ResultStatus.FAILED, ResultStatus.UNSUPPORTED) and reason is None:
        reason = "runner_error"
    return Result(schema_version=1, id=identifier, run_id=run_id, case_group_id=group,
                  settings=ExperimentSettings(context_tokens=settings.context_tokens, output_tokens=settings.output_tokens,
                                              concurrency=settings.concurrency, key_cache_type=settings.key_cache_type,
                                              value_cache_type=settings.value_cache_type, mtp_enabled=settings.mtp_enabled,
                                              engine_options=options),
                  status=result.status, sample_count=result.sample_count,
                  metrics={key: Metric(unit=unit, value=number(metric.value), uncertainty=number(metric.uncertainty))
                           for key, unit in units.items()
                           if (metric := result.metrics.get(key)) is not None and metric.unit == unit},
                  fit=None, reason_code=reason)


def markdown_cell(value: object) -> str:
    """Escape a plain-text cell before inserting it in a Markdown table."""
    return re.sub(r"([^\w ])", lambda match: f"&#{ord(match[0])};", str(value), flags=re.ASCII)


def csv_cell(value: object) -> object:
    """Prepare a field for csv.writer, including spreadsheet formula protection."""
    if isinstance(value, str) and (value.startswith(("\t", "\r", "\n")) or value.lstrip().startswith(("=", "+", "-", "@"))):
        return "'" + value
    return value
