"""Synthetic, serial speed experiments; no prompts or responses are persisted.

Token callbacks must count the complete chat input to assert exact input length.
Content-only tokenization is useful but stays explicitly unverified for chat.
Without a tokenizer, separate warmups calibrate length from server counts.
Spread is max minus min; nanosecond/count medians round half up to integers.
"""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from hashlib import sha256
from http.client import HTTPException
import json
import random
from statistics import mean, median
from time import perf_counter_ns
from typing import TYPE_CHECKING
from urllib.error import HTTPError, URLError
from urllib.request import Request

from modellab.domain import CacheType, ExperimentSettings, Metric, Result, ResultStatus
from modellab.engines import (
    EngineAdapter, ErrorCode, GenerationRequest, GenerationResponse, Message, Support,
)
from modellab.engines.openai import OpenAIAdapter, _Fault
from modellab.sampling import Sampling

if TYPE_CHECKING:
    from modellab.runner import SpeedRun


DEFAULT_CONTEXTS = (8192, 65536, 262144)
DEFAULT_TEMPLATE_MARGIN = 512
MAX_CALIBRATION_REQUESTS = 3
MAX_PROMPT_WORDS = 1400000
GENERATOR_VERSION = "synthetic-words-v3-leading-nonce"
GENERATOR_VERSIONS = (GENERATOR_VERSION, "synthetic-words-v2-distinct-prefix")
PREFIX_CACHE_REUSE = "prefix_cache_reuse_detected"
_NONCE_ALPHABET = "0123456789abcdefghjkmnpqrstvwxyz"


def prompt_cache_policy(adapter: EngineAdapter, *, distinct_prompts: bool = True) -> str:
    if getattr(adapter.capabilities, "disable_prompt_cache", Support.UNKNOWN) == Support.SUPPORTED:
        return "disabled"
    return "distinct_prompts" if distinct_prompts else "uncontrolled"


def run_speed(adapter: EngineAdapter, model: str, config: "SpeedConfig", **kwargs: object) -> "SpeedRun":
    """Run the benchmark through the shared aggregate writer."""
    from modellab.runner import run_speed as execute

    return execute(adapter, model, config, **kwargs)


@dataclass(frozen=True)
class SpeedConfig:
    model_context_limit: int
    contexts: tuple[int, ...] = DEFAULT_CONTEXTS
    mtp_modes: tuple[str, ...] = ("off", "on")
    output_tokens: int = 128
    warmups: int = 1
    repeats: int = 3
    seed: int = 0
    stream: bool = True
    sampling: Sampling | None = None

    def __post_init__(self) -> None:
        for value, minimum, maximum in ((self.model_context_limit, 1, 2**31 - 1),
                                        (self.output_tokens, 1, 1048576), (self.warmups, 0, 100),
                                        (self.repeats, 1, 1000), (self.seed, 0, 2**32 - 1)):
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError("speed settings contain an invalid integer or exceed limits")
        if (not isinstance(self.contexts, tuple) or not 1 <= len(self.contexts) <= 32
                or any(type(n) is not int or not 1 <= n <= 1048576 for n in self.contexts)
                or len(set(self.contexts)) != len(self.contexts)):
            raise ValueError("contexts require unique positive input lengths, at most 1048576 tokens")
        if (not isinstance(self.mtp_modes, tuple) or not self.mtp_modes
                or any(mode not in ("on", "off", "uncontrolled") for mode in self.mtp_modes)
                or len(set(self.mtp_modes)) != len(self.mtp_modes)):
            raise ValueError("MTP modes require unique on, off or uncontrolled entries")
        if type(self.stream) is not bool:
            raise ValueError("stream must be boolean")
        if self.sampling is not None:
            self.sampling.validate()


@dataclass(frozen=True)
class TokenMeasurement:
    count: int
    scope: str = "chat"


Tokenizer = Callable[[str], TokenMeasurement | int | None]


@dataclass(frozen=True)
class SyntheticPrompt:
    text: str = field(repr=False)
    verified: bool
    reason: str


def _prompt_words(count: int, seed: int, sample_index: int, run_id: str) -> list[str]:
    if type(sample_index) is not int or sample_index < 0:
        raise ValueError("sample index must be nonnegative")
    # Mix the run into the first word so repeated runs vary there too. XOR
    # preserves unique sample indices. Put the low digits first so consecutive
    # samples differ immediately, before any of the shared word vocabulary.
    salt = int.from_bytes(sha256(run_id.encode("utf-8")).digest()[:5])
    number = sample_index ^ salt
    nonce = []
    for _ in range(max(8, (number.bit_length() + 4) // 5)):
        number, digit = divmod(number, 32)
        nonce.append(_NONCE_ALPHABET[digit])
    rng = random.Random((seed << 32) + sample_index)
    words = ["".join(nonce)]
    words.extend(rng.choice(("red", "blue", "green", "gold")) for _ in range(count - 1))
    return words


def synthetic_prompt(target: int, seed: int, tokenizer: Tokenizer | None, *, sample_index: int = 0,
                     run_id: str = "") -> SyntheticPrompt:
    """Search bounded word prefixes and verify equality, never infer token counts.

    Search assumes approximately monotonic prefix counts only to find candidates.
    Equality from the callback is always required; unsuccessful searches remain
    unverified. No text-length estimate is used as a token measurement.
    """
    if type(target) is not int or not 1 <= target <= 1048576:
        raise ValueError("invalid synthetic input length")
    words = _prompt_words(target if tokenizer is None else min(target * 2 + 64, MAX_PROMPT_WORDS), seed, sample_index, run_id)
    candidate = " ".join(words[:target])
    if tokenizer is None:
        return SyntheticPrompt(candidate, False, "tokenizer_unavailable")
    low, high, size = 1, len(words), target
    best = candidate
    for _ in range(24):
        candidate = " ".join(words[:size])
        try:
            measured = tokenizer(candidate)
        except Exception:
            return SyntheticPrompt(best, False, "tokenizer_failed")
        if measured is None:
            return SyntheticPrompt(best, False, "tokenizer_unavailable")
        if type(measured) is int:
            measured = TokenMeasurement(measured)
        if (not isinstance(measured, TokenMeasurement) or type(measured.count) is not int
                or measured.count < 0 or measured.scope not in ("chat", "content")):
            return SyntheticPrompt(best, False, "tokenizer_invalid")
        best = candidate
        if measured.count == target:
            return SyntheticPrompt(candidate, measured.scope == "chat",
                                   "verified_chat" if measured.scope == "chat" else "content_only")
        if measured.count < target:
            low = size + 1
        else:
            high = size - 1
        if low > high:
            break
        size = (low + high) // 2
    return SyntheticPrompt(best, False, "exact_length_not_found")


class SpeedEndpoint(OpenAIAdapter):
    """Speed-specific seed option and optional llama.cpp tokenization probes.

    Seed is sent to chat completions, but server compliance remains unverified.
    Explicit llamacpp engine style disables prompt caching in the parent adapter.
    All probes use the exact configured endpoint and never follow redirects.
    """

    def __init__(self, *args: object, seed: int = 0, **kwargs: object) -> None:
        if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
            raise ValueError("speed seed must be an integer between zero and 2^32-1")
        super().__init__(*args, **kwargs)
        self.seed = seed

    def _request(self, route: str, data: bytes | None = None, *, stream: bool = False) -> Request:
        if route == "/chat/completions" and data is not None:
            body = json.loads(data)
            body["seed"] = self.seed
            data = json.dumps(body, separators=(",", ":")).encode()
            if len(data) > self._max_request:
                raise _Fault(ErrorCode.INVALID_REQUEST)
        return super()._request(route, data, stream=stream)

    def _probe(self, route: str, body: dict[str, object]) -> object:
        if self._closed:
            return None
        data = json.dumps(body, separators=(",", ":")).encode()
        if len(data) > self._max_request:
            return None
        request = super()._request(route, data)
        # llama.cpp auxiliary routes live beside /v1, including under a URL prefix.
        request.full_url = self._base_url.removesuffix("/v1") + route
        try:
            with self._opener.open(request, timeout=self._timeout) as response:
                return self._read_json(response)
        except HTTPError as error:
            error.close()
        except (_Fault, OSError, URLError, HTTPException, ValueError):
            pass
        return None

    def tokenize(self, text: str) -> TokenMeasurement | None:
        rendered = self._probe("/apply-template", {"messages": [{"role": "user", "content": text}],
                                                    "add_generation_prompt": True})
        full_chat = isinstance(rendered, dict) and isinstance(rendered.get("prompt"), str)
        content = rendered["prompt"] if full_chat else text
        parsed = self._probe("/tokenize", {"content": content, "add_special": False, "parse_special": True})
        if (not isinstance(parsed, dict) or not isinstance(parsed.get("tokens"), list)
                or any(type(token) is not int or token < 0 for token in parsed["tokens"])):
            return None
        return TokenMeasurement(len(parsed["tokens"]), "chat" if full_chat else "content")


METRICS = {
    "prefill_tokens_per_second": "tokens/s", "decode_tokens_per_second": "tokens/s",
    "end_to_end_output_tokens_per_second": "tokens/s",
    "end_to_end_ns": "ns", "time_to_first_output_ns": "ns", "stream_duration_ns": "ns",
    "prefill_ns": "ns", "decode_ns": "ns", "prefill_tokens": "count", "decode_tokens": "count",
    "input_tokens": "count", "output_tokens": "count",
}


def _aggregate(values: list[int | float], unit: str) -> Metric:
    if not values:
        return Metric(unit=unit, value=None, uncertainty=None)
    ordered = sorted(values)
    middle = len(ordered) // 2
    value = (int(ordered[middle]) if len(ordered) % 2 else
             (int(ordered[middle - 1]) + int(ordered[middle]) + 1) // 2) if unit in ("ns", "count") else median(ordered)
    return Metric(unit=unit, value=value, uncertainty=max(values) - min(values))


def _token_rate(tokens: int | None, duration_ns: int | None) -> float | None:
    if tokens is not None and duration_ns is not None and duration_ns > 0:
        return tokens * 1_000_000_000 / duration_ns
    return None


@dataclass(frozen=True)
class CaseSpeed:
    decode_tps: float | None = None
    latency_ns: float | None = None
    decode_samples: int = 0
    latency_samples: int = 0


class CaseTimings:
    """Use the speed benchmark's decode phase and client latency on suite replies."""

    def __init__(self) -> None:
        self.decode_rates: list[float] = []
        self.latencies: list[int] = []

    def add(self, response: GenerationResponse) -> None:
        timings = response.timings
        rate = _token_rate(timings.decode_tokens, timings.decode_ns)
        if rate is not None:
            self.decode_rates.append(rate)
        if timings.end_to_end_ns is not None and timings.end_to_end_ns > 0:
            self.latencies.append(timings.end_to_end_ns)

    def summary(self, min_count: int) -> CaseSpeed:
        decode_count = len(self.decode_rates) if len(self.decode_rates) >= min_count else 0
        latency_count = len(self.latencies) if len(self.latencies) >= min_count else 0
        return CaseSpeed(mean(self.decode_rates) if decode_count else None,
                         mean(self.latencies) if latency_count else None, decode_count, latency_count)


def _server_input_tokens(response: GenerationResponse) -> int | None:
    count = response.counts.input_tokens
    return count if count is not None else response.timings.prefill_tokens


def _within_input_tolerance(count: int | None, target: int) -> bool:
    return count is not None and abs(count - target) * 200 <= target


def _rescale_prompt(observations: list[tuple[int, int]], target: int) -> int:
    words, count = observations[-1]
    estimate = (words * target + count // 2) // count if count else words * 2
    if len(observations) > 1:
        previous_words, previous_count = observations[-2]
        word_change, count_change = words - previous_words, count - previous_count
        if word_change * count_change > 0:
            # Two observed sizes can account for a fixed template overhead.
            estimate = words + word_change * (target - count) // count_change
    if estimate == words:
        estimate += 1 if count < target else -1
    return min(MAX_PROMPT_WORDS, max(1, estimate))


def run_speed_cell(adapter: EngineAdapter, model: str, config: SpeedConfig, *,
                   run_id: str, input_tokens: int, mtp_mode: str,
                   tokenizer: Tokenizer | None = None, clock: Callable[[], int] = perf_counter_ns,
                   progress: Callable[[Result], None] | None = None) -> Result:
    """One serial cell; warmups never enter measured samples or their failures."""
    if input_tokens not in config.contexts or mtp_mode not in config.mtp_modes:
        raise ValueError("cell must belong to the configured speed matrix")
    if isinstance(adapter, SpeedEndpoint) and adapter.seed != config.seed:
        raise ValueError("endpoint seed must match the speed configuration")
    samples: dict[str, list[int | float]] = {name: [] for name in METRICS}
    successes = failures = warmup_attempts = warmup_failures = attempted = calibration_requests = 0
    errors: dict[str, int] = {}
    options = {
        "input_tokens_requested": str(input_tokens), "mtp_mode": mtp_mode,
        "input_length_verification": "unverified", "output_length_verification": "not_checked",
        "prompt_cache": prompt_cache_policy(adapter), "seed": str(config.seed),
        "generation_seed": "requested_server_compliance_unverified" if isinstance(adapter, SpeedEndpoint) else "adapter_uncontrolled",
        "socket_timeout_seconds": str(adapter._timeout) if isinstance(adapter, SpeedEndpoint) else "adapter_defined",
        "temperature": str(config.sampling.settings.get("temperature", 0) if config.sampling else 0),
        "generator": GENERATOR_VERSION, "model_context_limit": str(config.model_context_limit),
        "context_limit_source": "caller_asserted", "cache_types": "uncontrolled_schema_placeholders",
        "warmups": str(config.warmups), "repeats": str(config.repeats),
        "stream": str(config.stream).lower(), "spread": "max_minus_min", "median_integer_rounding": "half_up",
    }

    def result(status: ResultStatus, reason: str | None = None) -> Result:
        settings = ExperimentSettings(context_tokens=input_tokens + config.output_tokens,
                                      output_tokens=config.output_tokens, concurrency=1,
                                      key_cache_type=CacheType.F16, value_cache_type=CacheType.F16,
                                      mtp_enabled=mtp_mode == "on", engine_options={**options,
                                          "measured_attempts": str(attempted), "failure_count": str(failures),
                                          "warmup_attempts": str(warmup_attempts),
                                          "warmup_failure_count": str(warmup_failures),
                                          "calibration_requests": str(calibration_requests),
                                          "error_counts": json.dumps(errors, sort_keys=True)})
        metrics = {name: _aggregate(values, METRICS[name]) for name, values in samples.items()}
        if status not in (ResultStatus.FAILED, ResultStatus.UNSUPPORTED):
            metrics.update({name + "_samples": Metric(unit="count", value=len(values), uncertainty=None)
                            for name, values in samples.items()})
            metrics["failure_count"] = Metric(unit="count", value=failures, uncertainty=None)
        return Result(schema_version=1, id=f"{run_id}-{input_tokens}-{mtp_mode}", run_id=run_id,
                      case_group_id=f"speed-{input_tokens}-{mtp_mode}", settings=settings, status=status,
                      sample_count=successes, metrics=metrics, fit=None, reason_code=reason)

    input_capacity = config.model_context_limit - config.output_tokens
    if input_tokens > input_capacity:
        return result(ResultStatus.UNSUPPORTED, "context_limit_exceeded_with_output_reserve")
    request = GenerationRequest(model=model, messages=(Message("user", "synthetic preflight"),),
                                stream=config.stream, max_tokens=config.output_tokens, temperature=0,
                                mtp_enabled=None if mtp_mode == "uncontrolled" else mtp_mode == "on", sampling=config.sampling)
    try:
        preflight = adapter.preflight(request)
    except Exception:
        return result(ResultStatus.FAILED, "preflight_error")
    if not preflight.ok:
        reason = preflight.error.value
        if preflight.unsupported_features:
            reason += "_" + "_".join(feature.value for feature in preflight.unsupported_features)
        return result(ResultStatus.UNSUPPORTED if preflight.error == ErrorCode.UNSUPPORTED_FEATURE else ResultStatus.FAILED, reason)

    def generate(text: str, *, measured: bool, calibrating: bool = False) -> tuple[GenerationResponse, int]:
        # Non-streaming calibration can get usage from servers that omit it in SSE.
        prompt_request = replace(request, messages=(Message("user", text),), stream=request.stream and not calibrating)
        start = clock() if measured else 0
        try:
            response = adapter.generate(prompt_request)
        except Exception:
            response = GenerationResponse(error=ErrorCode.SERVER_ERROR)
        return response, clock() - start if measured else 0

    def response_error(response: GenerationResponse, observed: int | None, *, exact: bool = False) -> str | None:
        error = response.error.value if response.error is not None else None
        if response.ok:
            if observed is not None and observed > input_capacity:
                error = "observed_input_exceeds_context_reserve"
            elif exact and response.counts.input_tokens not in (input_tokens, None):
                error = "input_length_mismatch"
            if response.counts.output_tokens is not None and response.counts.output_tokens != config.output_tokens:
                error = "output_length_mismatch"
        return error

    stride = config.warmups + config.repeats
    cell_index = config.contexts.index(input_tokens) * len(config.mtp_modes) + config.mtp_modes.index(mtp_mode)
    sample_base = cell_index * stride
    first = synthetic_prompt(input_tokens, config.seed, tokenizer, sample_index=sample_base, run_id=run_id)
    needs_calibration = first.reason in ("tokenizer_unavailable", "tokenizer_failed", "tokenizer_invalid")
    words = input_tokens
    calibrated_input_tokens = min_rejected_processed_tokens = None
    length_unreached = False
    if needs_calibration:
        # Extra calibration prompts use indices beyond the regular matrix.
        extra_base = len(config.contexts) * len(config.mtp_modes) * stride + cell_index * MAX_CALIBRATION_REQUESTS
        observations: list[tuple[int, int]] = []
        for index in range(MAX_CALIBRATION_REQUESTS):
            sample_index = (sample_base if index < config.warmups else extra_base) + index
            text = " ".join(_prompt_words(words, config.seed, sample_index, run_id))
            response, _ = generate(text, measured=False, calibrating=True)
            warmup_attempts += 1
            calibration_requests += 1
            observed = _server_input_tokens(response) if response.ok else None
            warmup_failures += response_error(response, observed) is not None
            if observed is None:
                continue
            if observed > input_capacity:
                options["calibration_input_tokens"] = str(observed)
                return result(ResultStatus.UNSUPPORTED, "context_exceeds_limit_with_template")
            observations.append((words, observed))
            if _within_input_tolerance(observed, input_tokens):
                break
            words = _rescale_prompt(observations, input_tokens)
        length_unreached = True
        if observations:
            words, calibrated_input_tokens = min(observations, key=lambda pair: abs(pair[1] - input_tokens))
            options["calibration_input_tokens"] = str(calibrated_input_tokens)
            length_unreached = not _within_input_tolerance(calibrated_input_tokens, input_tokens)
        if not length_unreached:
            options["input_length_verification"] = "server_count_calibrated"

    output_verified = True
    tokenizer_verified = True
    for index in range(min(calibration_requests, config.warmups), stride):
        warmup = index < config.warmups
        sample_index = sample_base + index
        exact = False
        if needs_calibration:
            text = " ".join(_prompt_words(words, config.seed, sample_index, run_id))
        else:
            prompt = first if index == 0 else synthetic_prompt(input_tokens, config.seed, tokenizer, sample_index=sample_index,
                                                               run_id=run_id)
            text, exact = prompt.text, prompt.verified
            tokenizer_verified = tokenizer_verified and exact
            options["input_length_verification"] = "tokenizer" if tokenizer_verified else "unverified"
        response, elapsed = generate(text, measured=not warmup)
        observed = _server_input_tokens(response) if response.ok else None
        error = response_error(response, observed, exact=exact)
        if warmup:
            warmup_attempts += 1
            warmup_failures += error is not None
            continue
        attempted += 1
        # Usage can include the entire prompt even when the prefill phase served
        # most of it from cache. Check the processed count independently.
        processed = response.timings.prefill_tokens if response.ok else None
        reference = input_tokens if exact else calibrated_input_tokens
        reported_length = response.counts.input_tokens if response.ok else None
        if reported_length is None and processed is not None and (reference is None or processed >= reference):
            reported_length = processed
        if processed is not None and reference is not None and processed * 100 < reference * 98:
            error = PREFIX_CACHE_REUSE
            if min_rejected_processed_tokens is None or processed < min_rejected_processed_tokens:
                min_rejected_processed_tokens = processed
                options["min_rejected_processed_tokens"] = str(processed)
        elif needs_calibration and reported_length is not None and not _within_input_tolerance(reported_length, input_tokens):
            length_unreached = True
            options["input_length_verification"] = "unverified"
        if error is not None:
            failures += 1
            errors[error] = errors.get(error, 0) + 1
        else:
            successes += 1
            output_verified = output_verified and response.counts.output_tokens == config.output_tokens
            options["output_length_verification"] = "verified_usage" if output_verified else "unverified_usage_missing"
            timing = response.timings
            e2e = timing.end_to_end_ns if timing.end_to_end_ns is not None else elapsed
            values = {"end_to_end_ns": e2e, "time_to_first_output_ns": timing.time_to_first_output_ns,
                      "stream_duration_ns": timing.stream_duration_ns, "input_tokens": observed,
                      "prefill_ns": timing.prefill_ns, "decode_ns": timing.decode_ns,
                      "prefill_tokens": timing.prefill_tokens, "decode_tokens": timing.decode_tokens,
                      "output_tokens": response.counts.output_tokens,
                      "prefill_tokens_per_second": None, "decode_tokens_per_second": None,
                      "end_to_end_output_tokens_per_second": None}
            for name, count, duration in (("prefill_tokens_per_second", timing.prefill_tokens, timing.prefill_ns),
                                           ("decode_tokens_per_second", timing.decode_tokens, timing.decode_ns),
                                           ("end_to_end_output_tokens_per_second", response.counts.output_tokens, e2e)):
                values[name] = _token_rate(count, duration)
            for name, value in values.items():
                if value is not None:
                    samples[name].append(value)
        if progress is not None:
            progress(result(ResultStatus.PARTIAL, "measurement_in_progress"))
    if PREFIX_CACHE_REUSE in errors:
        return result(ResultStatus.PARTIAL, PREFIX_CACHE_REUSE)
    if length_unreached:
        return result(ResultStatus.PARTIAL, "input_length_unreached")
    status = ResultStatus.FAILED if not successes else ResultStatus.PARTIAL if failures or warmup_failures else ResultStatus.COMPLETE
    reason = "measurement_failures" if failures else "warmup_failures" if warmup_failures else None
    return result(status, reason)
