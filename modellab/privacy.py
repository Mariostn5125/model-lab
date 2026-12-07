"""Path, endpoint and serialization boundaries for public run artifacts."""

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from ipaddress import IPv4Network, IPv6Network, ip_address, ip_network
import json
import math
import os
from pathlib import Path
import re
from stat import S_ISREG
from typing import BinaryIO, Literal, TextIO
from uuid import uuid4
from urllib.parse import urlsplit

from modellab.benchmark import GENERATOR_VERSIONS, METRICS, PREFIX_CACHE_REUSE
from modellab.domain import ExperimentSettings, Metric, Result, ResultStatus
from modellab.engines import ErrorCode, Feature, Support
from modellab.errors import UserError

WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_MIN_COUNT = 5
ATTEMPT_ID = re.compile(r"run-[0-9a-f]{32}")
CACHE_POLICIES = ("disabled", "distinct_prompts", "uncontrolled")
MODES = ("off", "on", "uncontrolled")
SUITES = ("speed", "reasoning", "tools", "rp")
ENGINE_LABELS = ("llamacpp", "ik_llamacpp", "strata", "onecat_vllm")
SUITE_COUNTS = ("case_count", "evaluated_count", "passed_count", "wrong_count", "invalid_outputs",
                "failure_count", "unsupported_count", "unattempted_count")
TOOL_COMPONENTS = ("function_choice", "required_calls", "arguments_valid", "arguments_match")
TOOL_CATEGORIES = ("simple", "multiple", "parallel", "parallel_multiple", "irrelevance", "missing_info",
                   "nested_arrays", "enums_bounds", "type_coercion", "long_tool_lists", "multi_turn")
TOOL_CATEGORY_MEASURES = {"evaluated_count": "count", "passed_count": "count", "invalid_outputs": "count",
                          "pass_rate": "fraction"}
TOOL_CATEGORY_UNITS = {
    f"tools_{category}_{metric}": unit
    for category in TOOL_CATEGORIES
    for metric, unit in TOOL_CATEGORY_MEASURES.items()
}
RP_CHECKS = ("non_empty", "length", "spoken_lines", "addressed_character_answers", "world_action_narration",
             "no_speaking_for_persona", "no_invented_surname", "character_limit", "repetition", "ooc_shorter",
             "required_facts")
RP_JUDGE_CRITERIA = ("in_character", "scenario_adherence", "continuity", "prose_quality")
RP_RUBRIC_VERSION = "rp-rubric-v1"
RP_JUDGE_MAX_TOKENS = 2048
RP_JUDGE_ERRORS = ("truncated", "no_json", "schema")
RP_METRICS = {**dict.fromkeys(SUITE_COUNTS, "count"), "pass_rate": "fraction",
              **{name + "_pass_rate": "fraction" for name in RP_CHECKS}, "judge_error": "count",
              "judge_scored_count": "count", **{name + "_score": "score" for name in RP_JUDGE_CRITERIA},
              **{f"judge_error_{reason}": "count" for reason in RP_JUDGE_ERRORS}}
RUN_CODES = {"interrupted", "runner_error", "incomplete_suite", "incomplete_matrix"}
SPEED_ERRORS = {code.value for code in ErrorCode} | {
    "observed_input_exceeds_context_reserve", "input_length_mismatch", "output_length_mismatch", PREFIX_CACHE_REUSE,
}
RESULT_CODES = RUN_CODES | SPEED_ERRORS | {
    "group_suppressed", "context_limit_exceeded_with_output_reserve", "preflight_error",
    "measurement_in_progress", "measurement_failures", "warmup_failures", "input_length_unreached",
    "context_exceeds_limit_with_template", "judge_error",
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
        raise UserError("invalid run path or path crosses the workspace boundary") from None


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
def open_case(path: Path, *, single_link: bool = False) -> Iterator[BinaryIO]:
    """Open the resolved regular file without following replacement symlinks."""
    with open_directory(path.parent) as directory:
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        try:
            status = os.fstat(fd)
            if not S_ISREG(status.st_mode):
                raise UserError("case path must be a regular file")
            if single_link and status.st_nlink != 1:
                raise UserError("linked files are not allowed")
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


EndpointClass = Literal["loopback", "private_network"]
Network = IPv4Network | IPv6Network
_ALLOWED_NETWORKS = tuple(map(ip_network, (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7", "127.0.0.0/8", "::1/128",  # privacy-gate: allow (synthetic private range for tests)
)))
_PRIVATE_NETWORKS: ContextVar[tuple[Network, ...]] = ContextVar("private_networks", default=())
_PRIVATE_ENDPOINT: ContextVar[EndpointClass | None] = ContextVar("private_endpoint", default=None)


def _private_networks(cidrs: Iterable[str]) -> tuple[Network, ...]:
    networks = []
    for cidr in cidrs:
        prefix = cidr.rpartition("/")[2]
        try:
            if not prefix.isascii() or not prefix.isdecimal():
                raise ValueError
            network = ip_network(cidr, strict=True)
            if not any(network.version == allowed.version and network.subnet_of(allowed) for allowed in _ALLOWED_NETWORKS):
                raise ValueError
        except ValueError:
            raise UserError("private endpoint networks must be CIDRs entirely within private or loopback space") from None
        networks.append(network)
    return tuple(networks)


def local_endpoint(url: str | None) -> tuple[str, str, int | None, str]:
    """Accept an explicit literal loopback or opted-in private IP without DNS."""
    try:
        if not url or any(ord(char) <= 32 or ord(char) >= 127 for char in url):
            raise ValueError
        parts = urlsplit(url)
        address = parts.hostname
        if (parts.scheme not in ("http", "https") or not address or "%" in address
                or parts.username is not None or parts.password is not None or parts.query or parts.fragment):
            raise ValueError
        ip = ip_address(address)
        if not ip.is_loopback and not any(ip in network for network in _PRIVATE_NETWORKS.get()):
            raise ValueError
        path = parts.path.rstrip("/")
        return parts.scheme, str(ip), parts.port, path if path.endswith("/v1") else path + "/v1"
    except (TypeError, ValueError):
        raise UserError("private cases require an explicit permitted IP endpoint or managed engine") from None


@contextmanager
def private_endpoint_policy(url: str | None, cidrs: Iterable[str], *, managed: bool) -> Iterator[None]:
    """Apply the validated destination policy for the lifetime of one private run."""
    networks_token = _PRIVATE_NETWORKS.set(_private_networks(cidrs))
    try:
        endpoint: EndpointClass = "loopback"
        if not managed and not ip_address(local_endpoint(url)[1]).is_loopback:
            endpoint = "private_network"
        endpoint_token = _PRIVATE_ENDPOINT.set(endpoint)
        try:
            yield
        finally:
            _PRIVATE_ENDPOINT.reset(endpoint_token)
    finally:
        _PRIVATE_NETWORKS.reset(networks_token)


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
    public = {name: value.value for name in fields if isinstance(value := getattr(capabilities, name, None), Support)}
    if (endpoint := _PRIVATE_ENDPOINT.get()) is not None:
        public["private_endpoint"] = endpoint
    return public


_SPEED_NUMBERS = ("input_tokens_requested", "seed", "model_context_limit", "warmups", "repeats",
                  "measured_attempts", "failure_count", "warmup_attempts", "warmup_failure_count",
                  "calibration_requests", "calibration_input_tokens", "min_rejected_processed_tokens")
_OPTION_VALUES = {
    "mtp_mode": MODES,
    "input_length_verification": ("not_checked", "verified_chat", "content_only", "tokenizer_failed",
                                  "tokenizer_unavailable", "tokenizer_invalid", "exact_length_not_found", "mixed_verification",
                                  "tokenizer", "server_count_calibrated", "unverified"),
    "output_length_verification": ("not_checked", "verified_usage", "unverified_usage_missing"),
    "prompt_cache": CACHE_POLICIES,
    "generation_seed": ("requested_server_compliance_unverified", "adapter_uncontrolled"),
    "generator": GENERATOR_VERSIONS,
    "context_limit_source": ("caller_asserted",),
    "cache_types": ("uncontrolled_schema_placeholders",),
    "stream": ("true", "false"),
    "spread": ("max_minus_min",),
    "median_integer_rounding": ("half_up",),
    "context_tokens": ("unmeasured_schema_placeholder",),
    "suite": ("tools-v1", "tools-v2", "reasoning-v1", "rp-v1"),
    "judge_mode": ("self_judged", "separate_judge"),
}


def _result_options(options: dict[str, str]) -> dict[str, str]:
    public = {key: value for key, allowed in _OPTION_VALUES.items() if (value := choice(options.get(key), allowed))}
    for key in _SPEED_NUMBERS:
        if (value := pattern(options.get(key), r"[0-9]{1,10}")) is not None:
            public[key] = value
    temperature = pattern(options.get("temperature"), r"[0-9](?:\.[0-9]{1,24})?(?:e[+-][0-9]{1,3})?")
    if temperature is not None and 0 <= float(temperature) <= 2:
        public["temperature"] = temperature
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
            if options.get("suite") == "tools-v2":
                units.update(TOOL_CATEGORY_UNITS)
        if suite == "rp":
            units = RP_METRICS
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
