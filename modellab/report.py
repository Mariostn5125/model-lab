"""Render reports from the runner's stored public aggregates."""

from collections.abc import Iterable
import csv
from dataclasses import dataclass
from io import StringIO
import json
import os
from pathlib import Path
import re
from uuid import uuid4

from modellab import privacy
from modellab.benchmark import GENERATOR_VERSIONS, METRICS
from modellab.domain import CacheType, ResultStatus, RunStatus, _object
from modellab.engines import Feature, Support
from modellab.engines.llama_cpp import LaunchCode
from modellab.placement import Decision, STORAGE_ASSUMPTION, STORAGE_EXPLANATION
from modellab.runner import report_attempts
from modellab.suites import writing

Scalar = str | int | float | bool | None
Number = int | float
_SUITES = ("speed", "tools", "reasoning", "coding", "writing", "rp")
_SUITE_VERSIONS = (*(name + "-v1" for name in _SUITES), "tools-v2")
_SYNTHETIC_SOURCES = ("synthetic_builtin", "synthetic_file", "synthetic_generated")
_MANIFEST_NAMES = ("manifest.json", "results.json")
_MAX_RECORD_BYTES = 16 * 1024**2
_VERSION = r"b?[0-9]{1,12}(?:\.[0-9]{1,12}){0,3}"
_CACHE_TYPES = tuple(value.value for value in CacheType)
_JUDGE_MODES = ("self_judged", "separate_judge")
_DIGEST_FIELDS = ("model_sha256", "quantization_sha256", "tokenizer_sha256")
_BUILD_FIELDS = ("engine_family", "engine_version", "engine_revision", "engine_binary_sha256", "engine_fork_id")
_VISIBLE_WHEN_UNAVAILABLE = {"engine_family", "engine_version", "profile_id", "model_sha256", "quantization_sha256"}
_SPEED_UNITS = {**METRICS, **{name + "_samples": "count" for name in METRICS}, "failure_count": "count"}
_SUITE_UNITS = {
    "reasoning": {**dict.fromkeys(privacy.SUITE_COUNTS, "count"), "pass_rate": "fraction"},
    "coding": dict.fromkeys(("passed_count", "failed_count", "timeout_count"), "count"),
    "writing": {
        **dict.fromkeys(("wins", "ties", "losses", "abstentions", "invalid_verdicts", "generation_failures",
                         "order_comparisons"), "count"),
        **dict.fromkeys(("win_rate", "tie_rate", "loss_rate", "order_bias"), "fraction"),
    },
}
_SUITE_UNITS["tools"] = {**_SUITE_UNITS["reasoning"],
                        **{name + "_passed": "count" for name in privacy.TOOL_COMPONENTS}}
_SUITE_UNITS["rp"] = privacy.RP_METRICS
_RATE_NAMES = ("prefill_tokens_per_second", "decode_tokens_per_second", "end_to_end_output_tokens_per_second")
_SPEED_CSV_FIELDS = tuple(field for rate in _RATE_NAMES for field in (rate, rate + "_spread", rate + "_samples"))
_SUITE_CSV_FIELDS = tuple(dict.fromkeys(name for suite, units in _SUITE_UNITS.items() if suite != "rp" for name in units))
_RP_CSV_FIELDS = tuple(name for name in privacy.RP_METRICS if name not in _SUITE_CSV_FIELDS)
CSV_FIELDS = (
    "run_group_id", "attempt_id", "suite", "run_status", "group", "status", "reason", "profile_id", *_DIGEST_FIELDS,
    *_BUILD_FIELDS, "input_tokens_requested", "context_tokens", "output_tokens", "concurrency", "mtp_mode",
    "prompt_cache", "key_cache_type", "value_cache_type", "kv_cache_dtype", "judge_mode", "judge_sha256",
    "baseline_sha256", "sample_count", "measured_attempts", "warmup_failure_count", *_SPEED_CSV_FIELDS,
    "end_to_end_ns", "time_to_first_output_ns", "stream_duration_ns", *_SUITE_CSV_FIELDS, *privacy.TOOL_CATEGORY_UNITS,
    "calibration_input_tokens", "prefill_tokens", "min_rejected_processed_tokens", *_RP_CSV_FIELDS,
)
_LIFECYCLE_CODES = tuple(set(privacy.RUN_CODES) | {"isolation_unavailable"})
_REPRODUCIBILITY_CODES = (
    "partial_unverified_runtime", "partial_unverified_server_model_tokenizer_hardware", "unverified_endpoint_and_model",
)
_FIT_BYTE_FIELDS = ("budget_bytes", "reserved_margin_bytes", "persistent_bytes", "peak_bytes",
                    "required_bytes", "remaining_bytes")
_FIT_ASSUMPTIONS = {
    STORAGE_ASSUMPTION,
    STORAGE_EXPLANATION,
    "Model metadata is unresolved; no complete memory total is available.",
    "Layer membership uses blk.N.* or model.layers.N.* names; other tensor names are global unless declared MTP heads.",
    "Only routed expert weights offload; KV follows its layer device. No GPU budgets are pooled.",
    "Engine support for placement, offload, cache types, MTP and tied sharing is assumed, not probed.",
    "All engine allowances are uncalibrated; explicit zero asserts no extra allocation. Unknown amounts prevent a pass.",
    "Weight allocations include per-tensor alignment; reserved margins are added once to peak usage.",
    "Peak conservatively adds workspace and loading transients to persistent allocations; loading_bytes must cover retained copies or conversion peaks.",
    "Host expert weights are fully resident, not treated as free mmap backing; pinned and GPU staging buffers are additional.",
    "MTP inventory weights override a supplied fallback. Off retains heads unless engine unloading is explicitly asserted; base-used tied storage stays resident.",
    "Enabled MTP reserves speculative slots in base KV. Head-KV bytes are all-head totals per sequence at this context; draft bytes scale per speculative token and sequence.",
    "Artifact revision and full payload digests are unverified: this is an offline metadata-only estimate.",
    "KV calculation: Allocation follows requested context.",
    "KV calculation: An explicit allocation target models configured/preallocated capacity.",
    "KV calculation: Each token/KV-head row is contiguous in head dimension; GGML block overhead is included; no implicit row padding or transposition.",
    "KV calculation: Sliding windows are reclaimed and capped at the supplied window.",
    "KV calculation: Sliding windows are not reclaimed; their layers retain full allocation even if window size is unknown.",
    "KV calculation: Recurrent state is supplied bytes per sequence and does not scale with context; zero requested tokens still reserve that state.",
    "KV calculation: Totals cover only KV/state buffers; weights, MTP additions, page-table metadata, workspace and placement are excluded.",
}
_FIT_PATTERNS = (
    r"Placement policy is (?:single_gpu|per_layer); global tensors use gpu-[0-9]{1,4}; explicit policy overrides the profile's placement suggestion\.",
    r"Expert offload selection is (?:none|all|[0-9]{1,5}-[0-9]{1,5}); engine tied sharing is (?:True|False)\.",
    r"KV calculation: Allocation target is [0-9]{1,19} tokens per sequence before page/window rounding; requested context is [0-9]{1,19}\.",
    r"KV calculation: Each of [0-9]{1,10} sequences owns independent buffers; no prefix or page sharing is assumed\.",
    r"KV calculation: Attention slots round up to multiples of [0-9]{1,19} after any window cap\.",
    r"KV calculation: Key cache is (?:f16|q8_0|q4_0); value cache is (?:f16|q8_0|q4_0); engine support is assumed by the caller\.",
    r"KV calculation: K, V and recurrent buffers align separately per sequence to [0-9]{1,19} bytes; padding is reported separately\.",
)


class ReportError(ValueError):
    """Report input or destination failure with a public diagnostic."""


@dataclass(frozen=True)
class Measurement:
    value: Number | None
    spread: Number | None
    unit: str


@dataclass(frozen=True)
class FitDevice:
    label: str
    sizes: tuple[int | None, ...]
    decision: str | None
    stored_bytes: int | None = None


@dataclass(frozen=True)
class Fit:
    assumptions: tuple[str, ...]
    devices: tuple[FitDevice, ...]
    decision: str | None
    calibration: str | None


@dataclass(frozen=True)
class Cell:
    group: str
    status: str
    reason: str | None
    samples: int | None
    context: int | None
    input_tokens: int | None
    calibration_input_tokens: int | None
    min_rejected_processed_tokens: int | None
    output_tokens: int | None
    concurrency: int | None
    mtp: str | None
    prompt_cache: str | None
    key_cache: str | None
    value_cache: str | None
    judge_mode: str | None
    attempted: int | None
    failures: int | None
    warmup_failures: int | None
    errors: dict[str, int]
    metrics: dict[str, Measurement]
    fit: Fit


@dataclass(frozen=True)
class Attempt:
    id: str
    lineage: str
    retry_of: str | None
    suite: str
    suite_version: str
    status: str
    ended_at: int | None
    reason: str | None
    configuration: dict[str, Scalar]
    budgets: tuple[tuple[str, int, int], ...]
    fit: Fit
    limitations: tuple[str, ...]
    cells: tuple[Cell, ...]


def _mapping(value: object) -> dict[str, object]:
    return value if isinstance(value, dict) else {}


def _array(value: object) -> list:
    return value if isinstance(value, list) else []


def _integer(value: object, *, minimum: int = 0) -> int | None:
    return value if type(value) is int and minimum <= value <= 2**63 - 1 else None


def _count_option(value: object) -> int | None:
    text = privacy.pattern(value, r"[0-9]{1,10}")
    return int(text) if text is not None else None


def _attempt_id(value: object) -> str | None:
    return value if isinstance(value, str) and privacy.ATTEMPT_ID.fullmatch(value) else None


def _reason(value: object) -> str | None:
    if value == "isolation_unavailable":
        return "isolation_unavailable"
    return privacy._result_reason(value if isinstance(value, str) else None)


def _profile_id(value: object) -> str | None:
    if isinstance(value, str) and value.isascii() and len(value) <= 79:
        if privacy.public_profile_id(value) == value or privacy.pattern(value, r"profile-sha256-[a-f0-9]{64}"):
            return value
    return None


def _configuration(manifest: dict[str, object]) -> dict[str, Scalar]:
    settings = _mapping(manifest.get("settings"))
    engine = _mapping(manifest.get("engine"))
    runtime = _mapping(engine.get("settings"))
    serve = _mapping(engine.get("serve_settings"))
    build = _mapping(engine.get("fork_build"))
    caps = _mapping(manifest.get("capabilities"))
    values: dict[str, Scalar] = {
        "engine_family": privacy.choice(engine.get("family"), ("llama.cpp", "ik_llama.cpp", "strata", "onecat_vllm",
                                                               "openai_compatible", "unknown")),
        "engine_label": privacy.choice(engine.get("label"), privacy.ENGINE_LABELS),
        "engine_version": privacy.pattern(engine.get("version"), _VERSION),
        "engine_revision": privacy.pattern(engine.get("revision"), r"[a-f0-9]{7,40}"),
        "engine_binary_sha256": privacy.digest(engine.get("binary_sha256")) or privacy.digest(build.get("binary_sha256")),
        "engine_fork_id": privacy.pattern(build.get("fork_id"), r"[A-Za-z0-9_-]{1,64}@[a-f0-9]{7,64}"),
        "profile_id": _profile_id(manifest.get("profile_id")),
        **{key: privacy.digest(manifest.get(key)) for key in _DIGEST_FIELDS},
        "source": privacy.choice(manifest.get("source"), (*_SYNTHETIC_SOURCES, "private")),
        "prompt_cache": privacy.choice(manifest.get("prompt_cache"), (*privacy.CACHE_POLICIES, "uncontrolled_may_reuse_prefix")),
        "key_cache_type": privacy.choice(runtime.get("key_cache_type"), _CACHE_TYPES),
        "value_cache_type": privacy.choice(runtime.get("value_cache_type"), _CACHE_TYPES),
        "kv_cache_dtype": privacy.choice(serve.get("kv_cache_dtype"), ("auto", "fp8", "fp8_e4m3", "fp8_e5m2", "bfloat16")),
        "python_version": privacy.pattern(manifest.get("python_version"), _VERSION),
        "package_git_revision": privacy.pattern(manifest.get("package_git_revision"), r"(?:[a-f0-9]{40}|[a-f0-9]{64})"),
        "dirty_source_sha256": privacy.digest(manifest.get("dirty_source_sha256")),
        "generator": privacy.choice(manifest.get("generator"), GENERATOR_VERSIONS),
        "reproducibility": privacy.choice(manifest.get("reproducibility"), _REPRODUCIBILITY_CODES),
        "seeded_execution": privacy.choice(manifest.get("seeded_execution"), ("server_and_hardware_determinism_unverified",)),
        "private_endpoint": privacy.choice(caps.get("private_endpoint"), ("loopback", "private_network")),
        "server_phase_timings": privacy.choice(caps.get(Feature.SERVER_PHASE_TIMINGS.value),
                                              tuple(flag.value for flag in Support)),
        "min_count": _integer(manifest.get("min_count"), minimum=1),
        "judge_mode": privacy.choice(settings.get("judge_mode"), _JUDGE_MODES),
        "judge_sha256": privacy.digest(settings.get("judge_sha256")),
        "baseline_sha256": privacy.digest(settings.get("baseline_sha256")),
        "rubric": privacy.choice(settings.get("rubric"), (writing.RUBRIC_VERSION, privacy.RP_RUBRIC_VERSION)),
        "judge_template": privacy.choice(settings.get("judge_template"), (writing.TEMPLATE_VERSION,)),
        "judge_adapter": privacy.choice(settings.get("judge_adapter"), ("candidate_endpoint", "separate_endpoint")),
        "baseline_adapter": privacy.choice(settings.get("baseline_adapter"), ("candidate_endpoint", "separate_endpoint")),
        "isolation_backend": privacy.choice(settings.get("isolation_backend"), ("bubblewrap",)),
        "socket_timeout_seconds": privacy.number(engine.get("socket_timeout_seconds")),
        "ready_timeout_seconds": privacy.number(engine.get("ready_timeout_seconds")),
        "engine_context_size": _integer(runtime.get("context_size"), minimum=1),
        "n_gpu_layers": _integer(runtime.get("n_gpu_layers"), minimum=-1),
        "expert_offload": privacy.choice(runtime.get("expert_offload"), ("none", "all"))
        or privacy.pattern(runtime.get("expert_offload"), r"[0-9]{1,5}-[0-9]{1,5}"),
        "flash_attention": privacy.choice(runtime.get("flash_attention"), ("on", "off", "auto")),
        "speculative_tokens": _integer(runtime.get("speculative_tokens")),
        "engine_launch_error": privacy.choice(engine.get("last_error"), tuple(code.value for code in LaunchCode)),
        "v100_preflight": privacy.choice(_mapping(engine.get("v100_preflight")).get("status"), ("verified", "rejected", "unverified")),
    }
    # Earlier manifests stored some common task settings at the top level.
    for key in ("output_tokens", "concurrency", "seed", "warmups", "repeats", "model_context_limit",
                "judge_max_tokens", "judgments_per_pair"):
        values[key] = _integer(settings.get(key, manifest.get(key)))
    for key in ("temperature", "judge_temperature"):
        temperature = privacy.number(settings.get(key, manifest.get(key)))
        values[key] = temperature if temperature is not None and 0 <= temperature <= 2 else None
    stream = settings.get("stream", manifest.get("stream"))
    values["stream"] = stream if type(stream) is bool else None
    contexts = [_integer(item, minimum=1) for item in _array(settings.get("contexts"))]
    modes = [privacy.choice(item, privacy.MODES) for item in _array(settings.get("mtp_modes"))]
    split = [privacy.number(item) for item in _array(runtime.get("tensor_split"))]
    values["contexts"] = ", ".join(str(item) for item in contexts if item is not None) or None
    values["mtp_modes"] = ", ".join(mode for mode in modes if mode is not None) or None
    values["tensor_split"] = ", ".join(str(item) for item in split if item is not None and item >= 0) or None
    return values


def _budgets(value: object) -> tuple[tuple[str, int, int], ...]:
    record = _mapping(value)
    gpus: dict[int, tuple[int, int]] = {}
    for gpu in _array(record.get("gpus")):
        fields = _mapping(gpu)
        slot = _integer(fields.get("slot"))
        usable = _integer(fields.get("usable_vram_bytes"), minimum=1)
        reserve = _integer(fields.get("reserved_margin_bytes"))
        if slot is not None and usable is not None and reserve is not None and reserve < usable:
            gpus[slot] = (usable, reserve)
    rows = [(f"GPU {index}", *gpus[index]) for index in sorted(gpus)]
    if (host := _integer(record.get("host_ram_budget_bytes"), minimum=1)) is not None:
        rows.append(("Host", host, 0))
    return tuple(rows)


def _fit_view(value: object, assumptions: object = None) -> Fit:
    fit = _mapping(value)
    texts = []
    for item in _array(assumptions) + _array(fit.get("assumptions")):
        if isinstance(item, str) and (item in _FIT_ASSUMPTIONS or any(privacy.pattern(item, pattern) for pattern in _FIT_PATTERNS)):
            texts.append(item)
    devices = _mapping(fit.get("devices"))
    if not devices:
        devices = _mapping(fit.get("gpus")).copy()
        if "host" in fit:
            devices["host"] = fit["host"]
    rows = []
    for index, key in enumerate(sorted(devices, key=lambda name: (name in ("host", "storage"), name))):
        fields = _mapping(devices[key])
        sizes = tuple(_integer(fields.get(name), minimum=-2**63 if name == "remaining_bytes" else 0)
                      for name in _FIT_BYTE_FIELDS)
        if key == "storage":
            stored = _integer(_mapping(fields.get("components_bytes")).get("weights_bytes"))
            if stored is not None:
                rows.append(FitDevice("Storage", (None,) * len(_FIT_BYTE_FIELDS), None, stored))
            continue
        decision = privacy.choice(fields.get("decision"), tuple(item.value for item in Decision))
        if decision is not None or any(value is not None for value in sizes):
            label = "Host" if key == "host" else f"GPU {key[4:]}" if privacy.pattern(key, r"gpu-[0-9]{1,4}") else f"Device {index + 1}"
            rows.append(FitDevice(label, sizes, decision))
    return Fit(tuple(dict.fromkeys(texts)), tuple(rows), privacy.choice(fit.get("decision"), tuple(item.value for item in Decision)),
               privacy.choice(fit.get("calibration"), ("uncalibrated",)))


def _metrics(value: object, units: dict[str, str], hidden: bool) -> dict[str, Measurement]:
    fields = _mapping(value)
    metrics = {}
    for name, unit in units.items():
        metric = _mapping(fields.get(name))
        if metric.get("unit") != unit:
            continue
        converter = _integer if unit in ("ns", "count", "bytes") else privacy.number
        main = None if hidden else converter(metric.get("value"))
        if main is not None and (main < 0 and name != "order_bias" or unit == "fraction" and abs(main) > 1):
            main = None
        if main is not None and unit == "score" and not 1 <= main <= 5:
            main = None
        spread = converter(metric.get("uncertainty")) if main is not None else None
        metrics[name] = Measurement(main, spread if spread is not None and spread >= 0 else None, unit)
    return metrics


def _error_counts(value: object) -> dict[str, int]:
    if not isinstance(value, str):
        return {}
    try:
        values = _mapping(json.loads(value))
    except (ValueError, RecursionError):
        return {}
    return {key: count for key in sorted(privacy.SPEED_ERRORS) if (count := _integer(values.get(key)))}


def _cell(value: object, attempt: str, suite: str, suite_version: str, *, synthetic: bool) -> Cell:
    row = _mapping(value)
    status = privacy.choice(row.get("status"), tuple(item.value for item in ResultStatus))
    if type(row.get("schema_version")) is not int or row["schema_version"] != 1 or row.get("run_id") != attempt or status is None:
        raise ReportError(f"Invalid aggregate record for {attempt}.")
    settings = _mapping(row.get("settings"))
    options = _mapping(settings.get("engine_options"))
    input_tokens = _count_option(options.get("input_tokens_requested"))
    mtp = privacy.choice(options.get("mtp_mode"), privacy.MODES)
    if suite == "speed":
        if not input_tokens or mtp is None:
            group_id = privacy.pattern(row.get("case_group_id"), r"speed-[1-9][0-9]{0,9}-(?:off|on|uncontrolled)")
            if group_id is None:
                raise ReportError(f"Invalid speed cell for {attempt}.")
            _, count, mode = group_id.split("-")
            input_tokens, mtp = int(count), mode
        group = f"speed-{input_tokens}-{mtp}"
    else:
        group = suite + "-aggregate"
        input_tokens = None
    reason = _reason(row.get("reason_code"))
    if synthetic and reason == "group_suppressed":
        reason = None
    hidden = status in ("unsupported", "failed") or reason == "group_suppressed"
    units = _SPEED_UNITS if suite == "speed" else _SUITE_UNITS[suite]
    if suite_version == "tools-v2":
        units = {**units, **privacy.TOOL_CATEGORY_UNITS}
    metrics = _metrics(row.get("metrics"), units, hidden)
    cache_placeholder = options.get("cache_types") == "uncontrolled_schema_placeholders"
    speed_diagnostics = suite == "speed" and reason != "group_suppressed"
    failures = _count_option(options.get("failure_count")) if speed_diagnostics else None
    if failures is None and (measurement := metrics.get("failure_count")) is not None:
        failures = _integer(measurement.value)
    return Cell(
        group, status, reason, None if hidden else _integer(row.get("sample_count")),
        None if options.get("context_tokens") == "unmeasured_schema_placeholder" else _integer(settings.get("context_tokens")),
        input_tokens, _count_option(options.get("calibration_input_tokens")) if speed_diagnostics else None,
        _count_option(options.get("min_rejected_processed_tokens")) if speed_diagnostics else None,
        _integer(settings.get("output_tokens")), _integer(settings.get("concurrency")), mtp,
        privacy.choice(options.get("prompt_cache"), privacy.CACHE_POLICIES),
        None if cache_placeholder else privacy.choice(settings.get("key_cache_type"), _CACHE_TYPES),
        None if cache_placeholder else privacy.choice(settings.get("value_cache_type"), _CACHE_TYPES),
        privacy.choice(options.get("judge_mode"), _JUDGE_MODES),
        _count_option(options.get("measured_attempts")) if speed_diagnostics else None, failures,
        _count_option(options.get("warmup_failure_count")) if speed_diagnostics else None,
        _error_counts(options.get("error_counts")) if speed_diagnostics else {}, metrics,
        _fit_view(row.get("fit") if reason != "group_suppressed" else None),
    )


def _read_json(path: Path) -> object:
    with privacy.open_case(path, single_link=True) as handle:
        raw = handle.read(_MAX_RECORD_BYTES + 1)
    if len(raw) > _MAX_RECORD_BYTES:
        raise ValueError("aggregate exceeds size limit")
    return json.loads(raw, object_pairs_hook=_object)


def _load_attempt(directory: Path) -> Attempt | None:
    attempt = directory.name
    try:
        manifest = _mapping(_read_json(directory / "manifest.json"))
        raw_cells = _read_json(directory / "results.json")
    except FileNotFoundError:
        # A writer can be interrupted before both records have been installed.
        return None
    except (OSError, ValueError, RecursionError):
        raise ReportError(f"Unable to read stored aggregates for {attempt}.") from None
    suite_version = privacy.choice(manifest.get("suite"), _SUITE_VERSIONS)
    status = privacy.choice(manifest.get("status"), tuple(item.value for item in RunStatus))
    lineage = _attempt_id(manifest.get("run_group_id", attempt))
    if (type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1
            or manifest.get("id") != attempt or manifest.get("attempt_id", attempt) != attempt
            or lineage is None or suite_version is None or status is None or not isinstance(raw_cells, list)):
        raise ReportError(f"Invalid manifest or results for {attempt}.")
    suite = suite_version.rsplit("-", 1)[0]
    configuration = _configuration(manifest)
    synthetic = configuration["source"] in _SYNTHETIC_SOURCES
    cells = tuple(sorted((_cell(row, attempt, suite, suite_version, synthetic=synthetic) for row in raw_cells),
                         key=lambda cell: (cell.input_tokens or 0, privacy.MODES.index(cell.mtp) if cell.mtp else -1, cell.group)))
    if len({cell.group for cell in cells}) != len(cells):
        raise ReportError(f"Duplicate aggregate group for {attempt}.")
    limitations = []
    if configuration["reproducibility"] is not None:
        limitations.append("Runtime reproducibility is partial.")
    if configuration["engine_binary_sha256"] is None:
        limitations.append("The engine binary digest is unavailable.")
    if configuration["model_sha256"] is None:
        limitations.append("The model artifact digest is unavailable.")
    if suite == "speed" and configuration["tokenizer_sha256"] is None:
        limitations.append("The tokenizer digest is unavailable.")
    if configuration["seeded_execution"] is not None:
        limitations.append("Server and hardware determinism are unverified.")
    if configuration["judge_mode"] == "self_judged" or any(cell.judge_mode == "self_judged" for cell in cells):
        limitations.append("The candidate model judged its own roleplay." if suite == "rp"
                           else "The candidate model judged its own writing.")
    return Attempt(attempt, lineage, _attempt_id(manifest.get("retry_of")), suite, suite_version, status,
                   _integer(manifest.get("ended_at_ns")), privacy.choice(manifest.get("reason_code"), _LIFECYCLE_CODES),
                   configuration, _budgets(manifest.get("hardware_budgets")),
                   _fit_view(manifest.get("fit"), manifest.get("fit_assumptions")), tuple(limitations), cells)


def _markdown(value: Scalar) -> str:
    if value is None:
        return "n/a"
    if type(value) is bool:
        return "true" if value else "false"
    return privacy.markdown_cell(value) if isinstance(value, str) else str(value)


def _table(lines: list[str], headings: tuple[str, ...], rows: Iterable[Iterable[Scalar]]) -> None:
    lines.extend(["| " + " | ".join(headings) + " |", "| " + " | ".join("---" for _ in headings) + " |"])
    lines.extend("| " + " | ".join(map(_markdown, row)) + " |" for row in rows)
    lines.append("")


def _metric_value(cell: Cell, name: str) -> Number | None:
    metric = cell.metrics.get(name)
    return metric.value if metric is not None else None


def _rate_values(cell: Cell, name: str) -> tuple[Number | None, Number | None, Number | None]:
    metric = cell.metrics.get(name)
    if metric is None or metric.value is None:
        samples = _metric_value(cell, name + "_samples") if cell.status not in ("failed", "unsupported") else None
        return None, None, samples
    return metric.value, metric.spread, _metric_value(cell, name + "_samples")


def _phase_notes(cell: Cell) -> str | None:
    notes = []
    if cell.reason:
        notes.append(cell.reason)
    if cell.status not in ("failed", "unsupported"):
        for phase in ("prefill", "decode"):
            if _metric_value(cell, phase + "_tokens_per_second") is None:
                notes.append(f"Server {phase} timing or token count unavailable")
    elif not notes:
        notes.append("Measurement unavailable")
    return ". ".join(notes) or None


def _speed_report(lines: list[str], cells: tuple[Cell, ...]) -> None:
    lines.extend(["## Speed matrix", "", "Throughput uses the median in tokens per second. Spread is max minus min.", ""])
    _table(lines, ("Requested input tokens", "Calibrated input tokens", "Processed prompt tokens", "Min rejected processed tokens",
                   "MTP", "Status", "Samples", "Prefill tok/s", "Spread", "Prefill n",
                   "Decode tok/s", "Spread", "Decode n", "Reason"),
           ((cell.input_tokens, cell.calibration_input_tokens, _metric_value(cell, "prefill_tokens"),
             cell.min_rejected_processed_tokens, cell.mtp, cell.status, cell.samples, *_rate_values(cell, _RATE_NAMES[0]),
             *_rate_values(cell, _RATE_NAMES[1]), _phase_notes(cell)) for cell in cells))
    if any(_metric_value(cell, metric) is not None for cell in cells
           for metric in (_RATE_NAMES[2], "end_to_end_ns", "time_to_first_output_ns", "stream_duration_ns")):
        lines.extend(["### Client measurements", ""])
        _table(lines, ("Group", "End-to-end tok/s", "Spread", "n", "End-to-end ns", "First output ns", "Stream ns"),
               ((cell.group, *_rate_values(cell, _RATE_NAMES[2]), _metric_value(cell, "end_to_end_ns"),
                 _metric_value(cell, "time_to_first_output_ns"), _metric_value(cell, "stream_duration_ns")) for cell in cells))


def _label(name: str) -> str:
    words = name.split("_")
    acronyms = {"sha256": "SHA-256", "mtp": "MTP", "kv": "KV", "gpu": "GPU", "v100": "V100"}
    return " ".join(acronyms.get(word, word.capitalize() if index == 0 else word) for index, word in enumerate(words))


def _suite_report(lines: list[str], cell: Cell, suite: str) -> None:
    lines.extend(["## Suite aggregates", ""])
    if cell.reason == "group_suppressed":
        lines.extend(["The privacy threshold suppressed this group.", ""])
        return
    lines.extend([f"Status **{_markdown(cell.status)}**. Samples {_markdown(cell.samples)}.", ""])
    _table(lines, ("Metric", "Value", "Unit"),
           ((_label(name), cell.metrics[name].value, cell.metrics[name].unit) for name in _SUITE_UNITS[suite] if name in cell.metrics))
    categories = []
    for category in privacy.TOOL_CATEGORIES:
        keys = [f"tools_{category}_{metric}" for metric in privacy.TOOL_CATEGORY_MEASURES]
        if any(key in cell.metrics for key in keys):
            categories.append((_label(category), *(cell.metrics[key].value if key in cell.metrics else None for key in keys)))
    if categories:
        lines.extend(["### Tool categories", ""])
        _table(lines, ("Category", "Evaluated", "Passed", "Invalid", "Pass rate"), categories)


def _fit_report(lines: list[str], fits: tuple[tuple[str | None, Fit], ...]) -> None:
    relevant = [(group, fit) for group, fit in fits if fit.devices or fit.assumptions or fit.decision or fit.calibration]
    if not relevant:
        return
    lines.extend(["## Fit", ""])
    for group, fit in relevant:
        if group is not None:
            lines.extend([f"### {_markdown(group)}", ""])
        if fit.decision or fit.calibration:
            _table(lines, ("Decision", "Calibration"), [(fit.decision, fit.calibration)])
        if fit.assumptions:
            lines.extend(["Assumptions", "", *(f"- {_markdown(item)}" for item in fit.assumptions), ""])
        if fit.devices:
            stored = any(device.stored_bytes is not None for device in fit.devices)
            _table(lines, ("Device", "Budget bytes", "Reserve bytes", "Persistent bytes", "Peak bytes",
                           "Required bytes", "Remaining bytes", *(("Stored bytes",) if stored else ()), "Decision"),
                   ((device.label, *device.sizes, *((device.stored_bytes,) if stored else ()), device.decision)
                    for device in fit.devices))


def render_markdown(run: Attempt) -> str:
    lines = [f"# Run {_markdown(run.id)}", "", "## Configuration", ""]
    config = [("Suite", run.suite_version), ("Status", run.status), ("Lineage", run.lineage)]
    if run.retry_of:
        config.append(("Retry of", run.retry_of))
    config.extend((_label(key), value) for key, value in run.configuration.items()
                  if value is not None or key in _VISIBLE_WHEN_UNAVAILABLE)
    _table(lines, ("Setting", "Value"), config)
    if run.budgets:
        lines.extend(["## Hardware budgets", ""])
        _table(lines, ("Device", "Budget bytes", "Reserved bytes", "Workload bytes"),
               ((label, budget, reserve, budget - reserve) for label, budget, reserve in run.budgets))
    _fit_report(lines, ((None, run.fit), *((cell.group, cell.fit) for cell in run.cells)))
    if not run.cells:
        lines.extend(["## Aggregates", "", "No aggregate results were recorded.", ""])
    elif run.suite == "speed":
        _speed_report(lines, run.cells)
    else:
        _suite_report(lines, run.cells[0], run.suite)
    failures = tuple(cell for cell in run.cells
                     if cell.status != "complete" or cell.failures or cell.warmup_failures or cell.errors)
    if failures or run.reason or run.configuration["engine_launch_error"]:
        lines.extend(["## Failures and unsupported measurements", ""])
        if run.reason:
            lines.extend([f"Run reason **{_markdown(run.reason)}**.", ""])
        if run.configuration["engine_launch_error"]:
            lines.extend([f"Engine error **{_markdown(run.configuration['engine_launch_error'])}**.", ""])
        if failures:
            _table(lines, ("Group", "Status", "Reason", "Measured failures", "Warmup failures", "Error counts"),
                   ((cell.group, cell.status, cell.reason, cell.failures, cell.warmup_failures,
                     ", ".join(f"{key} ({count})" for key, count in cell.errors.items()) or None) for cell in failures))
    if run.limitations:
        lines.extend(["## Reproducibility limitations", "", *(f"- {_markdown(item)}" for item in run.limitations), ""])
    return "\n".join(lines).rstrip() + "\n"


def _csv_row(run: Attempt, cell: Cell | None) -> dict[str, Scalar]:
    configuration = run.configuration
    values: dict[str, Scalar] = {
        "run_group_id": run.lineage, "attempt_id": run.id, "suite": run.suite_version, "run_status": run.status,
        "profile_id": configuration["profile_id"], "reason": run.reason,
        **{key: configuration[key] for key in (*_DIGEST_FIELDS, *_BUILD_FIELDS, "kv_cache_dtype", "judge_mode",
                                               "judge_sha256", "baseline_sha256")},
        **{key: configuration[key] for key in ("output_tokens", "concurrency", "prompt_cache", "key_cache_type",
                                               "value_cache_type")},
    }
    if cell is None:
        return values
    values.update(group=cell.group, status=cell.status, reason=cell.reason or run.reason, sample_count=cell.samples,
                  context_tokens=cell.context, input_tokens_requested=cell.input_tokens, mtp_mode=cell.mtp,
                  calibration_input_tokens=cell.calibration_input_tokens,
                  min_rejected_processed_tokens=cell.min_rejected_processed_tokens)
    overrides = {"output_tokens": cell.output_tokens, "concurrency": cell.concurrency, "prompt_cache": cell.prompt_cache,
                 "key_cache_type": cell.key_cache, "value_cache_type": cell.value_cache, "judge_mode": cell.judge_mode}
    values.update({key: value for key, value in overrides.items() if value is not None})
    if cell.status not in ("failed", "unsupported") and cell.reason != "group_suppressed":
        values.update({name: metric.value for name, metric in cell.metrics.items() if name in CSV_FIELDS})
        values.update(measured_attempts=cell.attempted, warmup_failure_count=cell.warmup_failures, failure_count=cell.failures)
        for rate in _RATE_NAMES:
            if (metric := cell.metrics.get(rate)) is not None:
                values[rate + "_spread"] = metric.spread
    return values


def render_csv(attempts: Iterable[Attempt]) -> tuple[str, int]:
    runs = {run.id: run for run in attempts}
    selected = report_attempts({"id": run.id, "run_group_id": run.lineage, "status": run.status,
                                "ended_at_ns": run.ended_at} for run in runs.values())
    output = StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    writer.writerow(CSV_FIELDS)
    row_count = 0
    for attempt_id in selected:
        run = runs[attempt_id]
        for cell in run.cells or (None,):
            row = _csv_row(run, cell)
            writer.writerow(privacy.csv_cell(row.get(column)) for column in CSV_FIELDS)
            row_count += 1
    return output.getvalue(), row_count


def _write_text(path: Path, value: str) -> None:
    with privacy.open_directory(path.parent, create=True) as directory:
        temporary = ".pending-" + uuid4().hex
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
                handle.write(value)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path.name, src_dir_fd=directory, dst_dir_fd=directory)
        finally:
            try:
                os.unlink(temporary, dir_fd=directory)
            except FileNotFoundError:
                pass


def write_reports(runs_directory: Path, *, run_id: str | None = None, csv_path: Path | None = None,
                  out_directory: Path | None = None) -> tuple[int, int]:
    """Write requested Markdown reports and rebuild the cross-run CSV."""
    if run_id is not None and _attempt_id(run_id) is None:
        raise ReportError("Expected a runner attempt ID for --run.")
    try:
        root = privacy.output_root(runs_directory)
        out = privacy.output_root(out_directory) if out_directory is not None else root
        table = privacy.output_root(csv_path) if csv_path is not None else out / "results.csv"
        with privacy.open_directory(root) as directory, os.scandir(directory) as entries:
            names = sorted(entry.name for entry in entries if _attempt_id(entry.name) and entry.is_dir(follow_symlinks=False))
    except (OSError, ValueError):
        raise ReportError("Use readable report paths inside this workspace.") from None
    attempts = [run for name in names if (run := _load_attempt(root / name)) is not None]
    selected = [run for run in attempts if run_id is None or run.id == run_id]
    if run_id is not None and not selected:
        raise ReportError("No stored manifest and results were found for that attempt.")
    files = {out / run.id / "report.md": run for run in selected}
    if table.name in _MANIFEST_NAMES or table in files or any(path.is_relative_to(table) for path in files):
        raise ReportError("The CSV path conflicts with run data or a Markdown report.")
    csv_text, count = render_csv(attempts)
    try:
        for path, run in files.items():
            _write_text(path, render_markdown(run))
        _write_text(table, csv_text)
    except OSError:
        raise ReportError("Unable to write the report outputs.") from None
    return len(files), count
