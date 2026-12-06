"""Engine-neutral, in-memory generation contract.

Generated text and tool arguments are transient evaluation data, not public run
artifacts. They are excluded from repr and metrics(). Adapters must not log raw
requests/responses, credentials, endpoint URLs or exception messages.
"""

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from enum import StrEnum
import math
import re
from typing import Self

from modellab.sampling import Sampling

class Support(StrEnum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    UNKNOWN = "unknown"


class Feature(StrEnum):
    STREAMING = "streaming"
    USAGE_COUNTS = "usage_counts"
    SERVER_PHASE_TIMINGS = "server_phase_timings"
    MTP_CONTROL = "mtp_control"
    CACHE_TYPE_CONTROL = "cache_type_control"
    TOOL_CALLS = "tool_calls"


class ErrorCode(StrEnum):
    INVALID_REQUEST = "invalid_request"
    UNSUPPORTED_FEATURE = "unsupported_feature"
    MODEL_NOT_FOUND = "model_not_found"
    CLOSED = "closed"
    TIMEOUT = "timeout"
    CONNECTION_ERROR = "connection_error"
    HTTP_ERROR = "http_error"
    SERVER_ERROR = "server_error"
    MALFORMED_JSON = "malformed_json"
    MALFORMED_RESPONSE = "malformed_response"
    STREAM_INTERRUPTED = "stream_interrupted"
    RESPONSE_TOO_LARGE = "response_too_large"
    MISSING_METRICS = "missing_metrics"


class FinishReason(StrEnum):
    STOP = "stop"
    LENGTH = "length"
    TOOL_CALLS = "tool_calls"
    CONTENT_FILTER = "content_filter"
    OTHER = "other"


@dataclass(frozen=True)
class Capabilities:
    streaming: Support = Support.UNKNOWN
    usage_counts: Support = Support.UNKNOWN
    server_phase_timings: Support = Support.UNKNOWN
    mtp_control: Support = Support.UNKNOWN
    cache_type_control: Support = Support.UNKNOWN
    tool_calls: Support = Support.UNKNOWN

    def __post_init__(self) -> None:
        if any(not isinstance(value, Support) for value in self.__dict__.values()):
            raise ValueError("capabilities must use Support declarations")


@dataclass(frozen=True)
class Message:
    role: str
    content: str = field(repr=False)
    tool_calls: tuple["ToolCall", ...] = field(default=(), repr=False)
    tool_call_id: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    parameters: dict[str, object] = field(repr=False)
    description: str = field(default="", repr=False)


@dataclass(frozen=True)
class GenerationRequest:
    model: str = field(repr=False)
    messages: tuple[Message, ...] = field(repr=False)
    stream: bool = False
    max_tokens: int = 128
    temperature: float = 0.0
    tools: tuple[ToolDefinition, ...] = field(default=(), repr=False)
    tool_choice: str | None = None  # auto, none or required; no tool execution.
    require_usage: bool = False
    require_phase_timings: bool = False
    mtp_enabled: bool | None = None  # None means no requested engine control.
    speculative_tokens: int | None = None
    key_cache_type: str | None = None
    value_cache_type: str | None = None
    sampling: Sampling | None = field(default=None, repr=False)

    def validate(self) -> None:
        """Reject invalid input with static messages, never echo prompt data."""
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model is required")
        if not isinstance(self.messages, tuple) or not self.messages:
            raise ValueError("messages are required")
        self._validate_messages()
        for value in (self.stream, self.require_usage, self.require_phase_timings):
            if type(value) is not bool:
                raise ValueError("request flags must be booleans")
        if type(self.max_tokens) is not int or not 1 <= self.max_tokens <= 2**31 - 1:
            raise ValueError("max_tokens must be a positive integer")
        if type(self.temperature) not in (int, float) or not 0 <= self.temperature <= 2 or not math.isfinite(self.temperature):
            raise ValueError("temperature must be finite and between zero and two")
        if self.sampling is not None:
            self.sampling.validate()
        if not isinstance(self.tools, tuple):
            raise ValueError("tools must be a tuple")
        names: set[str] = set()
        for tool in self.tools:
            if (not isinstance(tool, ToolDefinition) or not isinstance(tool.name, str)
                    or re.fullmatch(r"[A-Za-z0-9_-]{1,64}", tool.name) is None
                    or not isinstance(tool.parameters, dict) or tool.parameters.get("type") != "object"
                    or not isinstance(tool.description, str) or tool.name in names):
                raise ValueError("invalid or duplicate function definition")
            names.add(tool.name)
        if self.tool_choice not in (None, "auto", "none", "required") or (self.tool_choice is not None and not self.tools):
            raise ValueError("tool_choice requires tools and a supported choice")
        if self.mtp_enabled is not None and type(self.mtp_enabled) is not bool:
            raise ValueError("mtp_enabled must be a boolean or null")
        if self.speculative_tokens is not None and (type(self.speculative_tokens) is not int or self.speculative_tokens < 0):
            raise ValueError("speculative_tokens must be nonnegative")
        for value in (self.key_cache_type, self.value_cache_type):
            if value is not None and value not in ("f16", "q8_0", "q4_0"):
                raise ValueError("invalid cache type")

    def _validate_messages(self) -> None:
        pending: set[str] = set()
        seen: set[str] = set()
        for message in self.messages:
            if (not isinstance(message, Message) or message.role not in ("system", "user", "assistant", "tool")
                    or not isinstance(message.content, str) or not isinstance(message.tool_calls, tuple)):
                raise ValueError("unsupported message structure")
            if message.role == "tool":
                if message.tool_calls or not isinstance(message.tool_call_id, str) or message.tool_call_id not in pending:
                    raise ValueError("tool result must match an outstanding call")
                pending.remove(message.tool_call_id)
                continue
            if pending or message.tool_call_id is not None or (message.tool_calls and message.role != "assistant"):
                raise ValueError("invalid tool call history")
            for call in message.tool_calls:
                if (not isinstance(call, ToolCall) or not isinstance(call.id, str)
                        or re.fullmatch(r"[A-Za-z0-9_-]{1,128}", call.id) is None or call.id in seen
                        or not isinstance(call.name, str) or re.fullmatch(r"[A-Za-z0-9_-]{1,64}", call.name) is None
                        or not isinstance(call.arguments, dict)):
                    raise ValueError("invalid historical tool call")
                seen.add(call.id)
                pending.add(call.id)
        if pending:
            raise ValueError("tool call history is missing a result")

    def unsupported_features(self, capabilities: Capabilities) -> tuple[Feature, ...]:
        requested = {
            Feature.STREAMING: self.stream,
            Feature.USAGE_COUNTS: self.require_usage,
            Feature.SERVER_PHASE_TIMINGS: self.require_phase_timings,
            Feature.MTP_CONTROL: self.mtp_enabled is not None or self.speculative_tokens is not None,
            Feature.CACHE_TYPE_CONTROL: self.key_cache_type is not None or self.value_cache_type is not None,
            Feature.TOOL_CALLS: bool(self.tools),
        }
        return tuple(feature for feature, required in requested.items()
                     if required and getattr(capabilities, feature.value) != Support.SUPPORTED)


@dataclass(frozen=True)
class TokenCounts:
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True)
class Timings:
    end_to_end_ns: int | None = None
    time_to_first_output_ns: int | None = None  # First text/tool delta, not role/usage.
    stream_duration_ns: int | None = None  # First to last output event; NOT decode time.
    prefill_ns: int | None = None  # Only server-side timings.
    decode_ns: int | None = None
    prefill_tokens: int | None = None  # Server prompt_n; distinct from usage counts.
    decode_tokens: int | None = None


@dataclass(frozen=True)
class ToolCall:
    id: str = field(repr=False)
    name: str = field(repr=False)
    arguments: dict[str, object] = field(repr=False)


@dataclass(frozen=True)
class GenerationResponse:
    text: str = field(default="", repr=False)
    tool_calls: tuple[ToolCall, ...] = field(default=(), repr=False)
    counts: TokenCounts = field(default_factory=TokenCounts)
    timings: Timings = field(default_factory=Timings)
    finish_reason: FinishReason | None = None
    error: ErrorCode | None = None
    http_status: int | None = None
    unsupported_features: tuple[Feature, ...] = ()

    @property
    def ok(self) -> bool:
        return self.error is None

    def metrics(self) -> dict[str, object]:
        """Allowlisted numeric/enum metadata, excluding text, tool data and IDs.

        These remain per-request metrics. Private-run aggregation is a later
        runner responsibility; this method does not persist anything.
        """
        return {"counts": asdict(self.counts), "timings": asdict(self.timings),
                "finish_reason": self.finish_reason, "error": self.error,
                "http_status": self.http_status, "unsupported_features": self.unsupported_features,
                "tool_call_count": len(self.tool_calls)}


@dataclass(frozen=True)
class PreflightResult:
    capabilities: Capabilities
    model_available: bool | None = None
    error: ErrorCode | None = None
    http_status: int | None = None
    unsupported_features: tuple[Feature, ...] = ()

    @property
    def ok(self) -> bool:
        return self.error is None


class EngineAdapter(ABC):
    @property
    @abstractmethod
    def capabilities(self) -> Capabilities:
        """Declared support; unknown capabilities must not satisfy requirements."""

    @abstractmethod
    def preflight(self, request: GenerationRequest) -> PreflightResult:
        """Check request capabilities and model availability without generation."""

    @abstractmethod
    def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Generate one completion; SSE may be consumed into a normalized response."""

    @abstractmethod
    def close(self) -> None:
        """Release resources and reject future requests; idempotent."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
