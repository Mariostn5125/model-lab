"""urllib adapter for one OpenAI-compatible chat-completions endpoint.

Example runtime base URL: http://example.com (a trailing /v1 is also accepted).
Arguments override MODELLAB_OPENAI_BASE_URL / MODELLAB_OPENAI_API_KEY only.
Global OpenAI environment variables are ignored. An empty key explicitly disables
environment credentials. No keys, URLs, response bodies or exception text are
logged or persisted. Generated text/tool data are returned only in memory.

Streaming and function tools are protocol capabilities, configurable downwards
for a particular server. Usage and server phase timings are unknown by default;
preflight checks /v1/models, not generation behavior. Required unknown features
fail preflight. There is no generic MTP/cache control mapping, retry, redirect,
proxy fallback, or substitution of a non-streaming request for a streaming one.
timeout_seconds is a socket-operation timeout, not a whole-generation deadline.
The adapter consumes SSE into one response; it does not yield live callbacks.
"""

from dataclasses import dataclass, field, fields, replace
from decimal import Decimal, ROUND_HALF_UP
from email.message import Message as Headers
from http.client import HTTPException
import json
import math
import os
import re
from time import perf_counter_ns
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from modellab.errors import UserError
from modellab.engines.base import (
    Capabilities, EngineAdapter, ErrorCode, Feature, FinishReason, GenerationRequest,
    GenerationResponse, PreflightResult, Support, Timings, TokenCounts, ToolCall,
)


MAX_INTEGER = 2**63 - 1
DEFAULT_CAPABILITIES = Capabilities(
    streaming=Support.SUPPORTED, tool_calls=Support.SUPPORTED,
    mtp_control=Support.UNSUPPORTED, cache_type_control=Support.UNSUPPORTED,
)


@dataclass(frozen=True)
class EndpointCapabilities(Capabilities):
    """Endpoint-specific extension, independent of KV cache storage control."""

    disable_prompt_cache: Support = Support.UNSUPPORTED


class _Fault(Exception):
    def __init__(self, code: ErrorCode) -> None:
        self.code = code
        super().__init__(code.value)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req: Request, fp: object, code: int, msg: str,
                         headers: Headers, newurl: str) -> None:
        return None


class _ReadableResponse(Protocol):
    headers: Headers

    def read(self, size: int) -> bytes: ...

    def readline(self, size: int) -> bytes: ...


def _object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def _constant(value: str) -> object:
    raise ValueError("non-finite JSON number")


def _json(raw: str | bytes) -> object:
    try:
        return json.loads(raw, object_pairs_hook=_object, parse_constant=_constant)
    except (ValueError, UnicodeError, RecursionError) as error:
        raise _Fault(ErrorCode.MALFORMED_JSON) from error


def _count(value: object) -> int | None:
    if value is None:
        return None
    if type(value) is not int or not 0 <= value <= MAX_INTEGER:
        raise _Fault(ErrorCode.MALFORMED_RESPONSE)
    return value


def _milliseconds(value: object) -> int | None:
    if value is None:
        return None
    if type(value) not in (int, float):
        raise _Fault(ErrorCode.MALFORMED_RESPONSE)
    number = Decimal(str(value))
    if not number.is_finite() or number < 0 or number > Decimal(MAX_INTEGER) / 1_000_000:
        raise _Fault(ErrorCode.MALFORMED_RESPONSE)
    return int((number * 1_000_000).to_integral_value(rounding=ROUND_HALF_UP))


def _string(value: object, *, maximum: int | None = None) -> str:
    if not isinstance(value, str) or (maximum is not None and (not value or len(value) > maximum)):
        raise _Fault(ErrorCode.MALFORMED_RESPONSE)
    return value


def _finite_json(value: object) -> None:
    if isinstance(value, dict):
        for item in value.values():
            _finite_json(item)
    elif isinstance(value, list):
        for item in value:
            _finite_json(item)
    elif isinstance(value, float) and not math.isfinite(value):
        raise _Fault(ErrorCode.MALFORMED_JSON)


def _tool(identifier: object, name: object, arguments: object) -> ToolCall:
    identifier = _string(identifier, maximum=256)
    name = _string(name, maximum=64)
    if re.fullmatch(r"[A-Za-z0-9_-]+", name) is None:
        raise _Fault(ErrorCode.MALFORMED_RESPONSE)
    parsed = _json(_string(arguments))
    if not isinstance(parsed, dict):
        raise _Fault(ErrorCode.MALFORMED_RESPONSE)
    try:
        _finite_json(parsed)
    except RecursionError as error:
        raise _Fault(ErrorCode.MALFORMED_JSON) from error
    return ToolCall(identifier, name, parsed)


@dataclass
class _ToolParts:
    identifier: str | None = None
    names: list[str] = field(default_factory=list)
    arguments: list[str] = field(default_factory=list)


class _Completion:
    """Transient parsing state; discarded entirely on any failure."""

    def __init__(self) -> None:
        self.text: list[str] = []
        self.calls: dict[int, _ToolParts] = {}
        self.counts = TokenCounts()
        self.timings = Timings()
        self.finish: FinishReason | None = None
        self.first_output: int | None = None
        self.last_output: int | None = None

    def metadata(self, body: dict[str, object]) -> None:
        usage = body.get("usage")
        if usage is not None:
            if not isinstance(usage, dict):
                raise _Fault(ErrorCode.MALFORMED_RESPONSE)
            self.counts = TokenCounts(
                _count(usage.get("prompt_tokens", self.counts.input_tokens)),
                _count(usage.get("completion_tokens", self.counts.output_tokens)),
                _count(usage.get("total_tokens", self.counts.total_tokens)),
            )
        timing = body.get("timings")
        if timing is not None:
            if not isinstance(timing, dict):
                raise _Fault(ErrorCode.MALFORMED_RESPONSE)
            updates = {}
            for source, target in (("prompt_ms", "prefill_ns"), ("predicted_ms", "decode_ns")):
                if source in timing:
                    updates[target] = _milliseconds(timing[source])
            for source, target in (("prompt_n", "prefill_tokens"), ("predicted_n", "decode_tokens")):
                if source in timing:
                    updates[target] = _count(timing[source])
            self.timings = replace(self.timings, **updates)

    def chunk(self, data: object, *, streaming: bool) -> None:
        if not isinstance(data, dict):
            raise _Fault(ErrorCode.MALFORMED_RESPONSE)
        if "error" in data:
            raise _Fault(ErrorCode.SERVER_ERROR)
        self.metadata(data)
        choices = data.get("choices")
        if choices is None and streaming and ("usage" in data or "timings" in data):
            choices = []
        if not isinstance(choices, list) or len(choices) > 1:
            raise _Fault(ErrorCode.MALFORMED_RESPONSE)
        if not choices:
            if streaming and ("usage" in data or "timings" in data):
                return
            raise _Fault(ErrorCode.MALFORMED_RESPONSE)
        choice = choices[0]
        if not isinstance(choice, dict) or type(choice.get("index", 0)) is not int or choice.get("index", 0) != 0:
            raise _Fault(ErrorCode.MALFORMED_RESPONSE)
        message = choice.get("delta" if streaming else "message")
        if not isinstance(message, dict) or "function_call" in message or message.get("role", "assistant") != "assistant":
            raise _Fault(ErrorCode.MALFORMED_RESPONSE)
        content = message.get("content")
        if content is not None:
            content = _string(content)
        tools = message.get("tool_calls")
        if tools is None:
            tools = []
        if not isinstance(tools, list) or len(tools) > 64:
            raise _Fault(ErrorCode.MALFORMED_RESPONSE)
        if self.finish is not None and (content or tools):
            raise _Fault(ErrorCode.MALFORMED_RESPONSE)
        emitted = bool(content)
        if content:
            self.text.append(content)
        seen: set[int] = set()
        for position, item in enumerate(tools):
            if not isinstance(item, dict) or item.get("type", "function") != "function":
                raise _Fault(ErrorCode.MALFORMED_RESPONSE)
            index = item.get("index") if streaming else position
            if type(index) is not int or not 0 <= index < 64 or index in seen:
                raise _Fault(ErrorCode.MALFORMED_RESPONSE)
            seen.add(index)
            part = self.calls.setdefault(index, _ToolParts())
            if "id" in item:
                identifier = _string(item["id"], maximum=256)
                if part.identifier is not None and identifier != part.identifier:
                    raise _Fault(ErrorCode.MALFORMED_RESPONSE)
                part.identifier = identifier
                emitted = True
            function = item.get("function", {})
            if not isinstance(function, dict):
                raise _Fault(ErrorCode.MALFORMED_RESPONSE)
            for key, fragments in (("name", part.names), ("arguments", part.arguments)):
                if key in function:
                    fragment = _string(function[key])
                    fragments.append(fragment)
                    emitted = emitted or bool(fragment)
        if emitted and streaming:
            now = perf_counter_ns()
            if self.first_output is None:
                self.first_output = now
            self.last_output = now
        reason = choice.get("finish_reason")
        if reason is not None:
            reason = _string(reason, maximum=256)
            try:
                finish = FinishReason(reason)
            except ValueError:
                finish = FinishReason.OTHER  # Never retain arbitrary server text.
            if self.finish is not None and self.finish != finish:
                raise _Fault(ErrorCode.MALFORMED_RESPONSE)
            self.finish = finish

    def response(self, request: GenerationRequest, start: int, status: int) -> GenerationResponse:
        if self.finish is None:
            raise _Fault(ErrorCode.STREAM_INTERRUPTED if request.stream else ErrorCode.MALFORMED_RESPONSE)
        if sorted(self.calls) != list(range(len(self.calls))):
            raise _Fault(ErrorCode.MALFORMED_RESPONSE)
        calls = tuple(_tool(part.identifier, "".join(part.names), "".join(part.arguments))
                      for _, part in sorted(self.calls.items()))
        if self.finish == FinishReason.TOOL_CALLS and not calls:
            raise _Fault(ErrorCode.MALFORMED_RESPONSE)
        counts = self.counts
        if (counts.input_tokens is not None and counts.output_tokens is not None and counts.total_tokens is not None
                and counts.input_tokens + counts.output_tokens != counts.total_tokens):
            raise _Fault(ErrorCode.MALFORMED_RESPONSE)
        phase = self.timings
        if request.require_usage and (counts.input_tokens is None or counts.output_tokens is None):
            raise _Fault(ErrorCode.MISSING_METRICS)
        if request.require_phase_timings and any(value is None for value in (
                phase.prefill_ns, phase.decode_ns, phase.prefill_tokens, phase.decode_tokens)):
            raise _Fault(ErrorCode.MISSING_METRICS)
        timings = replace(phase, end_to_end_ns=perf_counter_ns() - start,
                          time_to_first_output_ns=None if self.first_output is None else self.first_output - start,
                          stream_duration_ns=None if self.first_output is None else self.last_output - self.first_output)
        return GenerationResponse("".join(self.text), calls, counts, timings, self.finish, http_status=status)


class OpenAIAdapter(EngineAdapter):
    def __init__(self, base_url: str | None = None, api_key: str | None = None, *,
                 capabilities: Capabilities = DEFAULT_CAPABILITIES, timeout_seconds: float = 30.0,
                 max_response_bytes: int = 8 * 1024 * 1024, max_event_bytes: int = 1024 * 1024,
                 max_request_bytes: int = 1024 * 1024, engine_style: str = "openai", engine_label: str | None = None) -> None:
        base_url = base_url if base_url is not None else os.environ.get("MODELLAB_OPENAI_BASE_URL")
        api_key = api_key if api_key is not None else os.environ.get("MODELLAB_OPENAI_API_KEY", "")
        try:
            if not isinstance(base_url, str) or any(ord(char) <= 32 or ord(char) == 127 for char in base_url):
                raise ValueError
            parts = urlsplit(base_url)
            if (parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None
                    or parts.password is not None or parts.query or parts.fragment):
                raise ValueError
            parts.port  # Validate the optional port without exposing it in errors.
            path = parts.path.rstrip("/")
            if not path.endswith("/v1"):
                path += "/v1"
            self._base_url = urlunsplit((parts.scheme, parts.netloc, path, "", ""))
            base_url.encode("ascii")  # urllib requires an ASCII/percent-encoded URL.
        except (ValueError, TypeError, UnicodeError):
            raise UserError("a valid HTTP(S) base URL without credentials, query or fragment is required") from None
        if not isinstance(api_key, str) or any(ord(char) < 32 or ord(char) > 126 for char in api_key):
            raise UserError("invalid runtime API key format")
        if type(timeout_seconds) not in (int, float) or not 0 < timeout_seconds <= 86400:
            raise UserError("timeout_seconds must be finite and positive, at most one day")
        for value in (max_response_bytes, max_event_bytes, max_request_bytes):
            if type(value) is not int or not 1 <= value <= 64 * 1024 * 1024:
                raise UserError("byte limits must be positive integers at most 64 MiB")
        if not isinstance(capabilities, Capabilities):
            raise UserError("capabilities must be a Capabilities record")
        if capabilities.mtp_control != Support.UNSUPPORTED or capabilities.cache_type_control != Support.UNSUPPORTED:
            raise UserError("the generic endpoint adapter cannot declare MTP or cache control support")
        if engine_style not in ("openai", "llamacpp"):
            raise UserError("unsupported endpoint engine style")
        if (engine_style != "llamacpp"
                and getattr(capabilities, "disable_prompt_cache", Support.UNSUPPORTED) == Support.SUPPORTED):
            raise UserError("disabling prompt cache requires the llamacpp engine style")
        self._api_key = api_key
        self._capabilities = EndpointCapabilities(
            **{item.name: getattr(capabilities, item.name) for item in fields(Capabilities)},
            disable_prompt_cache=Support.SUPPORTED if engine_style == "llamacpp" else Support.UNSUPPORTED,
        )
        self.engine_style = engine_style
        self.engine_label = engine_label
        self._timeout = timeout_seconds
        self._max_response = max_response_bytes
        self._max_event = max_event_bytes
        self._max_request = max_request_bytes
        self._opener = build_opener(ProxyHandler({}), _NoRedirect())
        self._closed = False

    @property
    def capabilities(self) -> EndpointCapabilities:
        return self._capabilities

    def close(self) -> None:
        # Responses use context managers; there is no persistent connection pool.
        self._closed = True
        self._api_key = ""

    def _check(self, request: GenerationRequest) -> tuple[ErrorCode | None, tuple[Feature, ...]]:
        if self._closed:
            return ErrorCode.CLOSED, ()
        try:
            request.validate()
        except (ValueError, TypeError, RecursionError):
            return ErrorCode.INVALID_REQUEST, ()
        unsupported = request.unsupported_features(self.capabilities)
        return (ErrorCode.UNSUPPORTED_FEATURE if unsupported else None), unsupported

    def _request(self, route: str, data: bytes | None = None, *, stream: bool = False) -> Request:
        headers = {"Accept": "text/event-stream" if stream else "application/json", "Accept-Encoding": "identity"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        if self._api_key:
            headers["Authorization"] = "Bearer " + self._api_key
        return Request(self._base_url + route, data=data, headers=headers)

    def _read_json(self, response: _ReadableResponse) -> object:
        raw = response.read(self._max_response + 1)
        if len(raw) > self._max_response:
            raise _Fault(ErrorCode.RESPONSE_TOO_LARGE)
        return _json(raw)

    def _stream(self, response: _ReadableResponse, completion: _Completion) -> None:
        if response.headers.get_content_type() != "text/event-stream":
            raise _Fault(ErrorCode.MALFORMED_RESPONSE)
        data: list[str] = []
        total = event_bytes = 0
        event_type = ""
        while True:
            raw = response.readline(min(self._max_event, self._max_response - total) + 1)
            if not raw:
                raise _Fault(ErrorCode.STREAM_INTERRUPTED)
            total += len(raw)
            event_bytes += len(raw)
            if total > self._max_response or event_bytes > self._max_event:
                raise _Fault(ErrorCode.RESPONSE_TOO_LARGE)
            try:
                line = raw.decode("utf-8").rstrip("\r\n")
            except UnicodeError as error:
                raise _Fault(ErrorCode.MALFORMED_JSON) from error
            if total == len(raw):
                line = line.removeprefix("\ufeff")
            if not line:
                if event_type == "error":
                    raise _Fault(ErrorCode.SERVER_ERROR)
                if data:
                    payload = "\n".join(data)
                    if payload == "[DONE]":
                        return
                    completion.chunk(_json(payload), streaming=True)
                data = []
                event_type = ""
                event_bytes = 0
            elif not line.startswith(":"):
                name, separator, value = line.partition(":")
                if separator and value.startswith(" "):
                    value = value[1:]
                if name == "data":
                    data.append(value)
                elif name == "event":
                    event_type = value

    def preflight(self, request: GenerationRequest) -> PreflightResult:
        error, unsupported = self._check(request)
        if error is not None:
            return PreflightResult(self.capabilities, error=error, unsupported_features=unsupported)
        try:
            with self._opener.open(self._request("/models"), timeout=self._timeout) as response:
                status = response.status
                body = self._read_json(response)
            if not isinstance(body, dict):
                raise _Fault(ErrorCode.MALFORMED_RESPONSE)
            if "error" in body:
                raise _Fault(ErrorCode.SERVER_ERROR)
            models = body.get("data")
            if not isinstance(models, list):
                raise _Fault(ErrorCode.MALFORMED_RESPONSE)
            available = False
            for model in models:
                if not isinstance(model, dict) or not isinstance(model.get("id"), str):
                    raise _Fault(ErrorCode.MALFORMED_RESPONSE)
                available = available or model["id"] == request.model
            return PreflightResult(self.capabilities, available, None if available else ErrorCode.MODEL_NOT_FOUND, status)
        except HTTPError as error:
            status = error.code
            error.close()  # Do not read, retain or echo an HTTP error body.
            return PreflightResult(self.capabilities, error=ErrorCode.HTTP_ERROR, http_status=status)
        except _Fault as error:
            return PreflightResult(self.capabilities, error=error.code)
        except TimeoutError:
            return PreflightResult(self.capabilities, error=ErrorCode.TIMEOUT)
        except URLError as error:
            code = ErrorCode.TIMEOUT if isinstance(error.reason, TimeoutError) else ErrorCode.CONNECTION_ERROR
            return PreflightResult(self.capabilities, error=code)
        except (OSError, HTTPException):
            return PreflightResult(self.capabilities, error=ErrorCode.CONNECTION_ERROR)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        error, unsupported = self._check(request)
        if error is not None:
            return GenerationResponse(error=error, unsupported_features=unsupported)
        messages = []
        body: dict[str, object] = {
            "model": request.model, "messages": messages,
            "stream": request.stream, "max_tokens": request.max_tokens, "temperature": request.temperature, "n": 1,
        }
        if self.capabilities.disable_prompt_cache == Support.SUPPORTED:
            body["cache_prompt"] = False
        if request.stream and self.capabilities.usage_counts == Support.SUPPORTED:
            body["stream_options"] = {"include_usage": True}
        if request.tools:
            body["tools"] = [{"type": "function", "function": {"name": tool.name, "description": tool.description,
                              "parameters": tool.parameters}} for tool in request.tools]
        if request.tool_choice is not None:
            body["tool_choice"] = request.tool_choice
        if request.sampling is not None:
            body.update(request.sampling.payload())
        try:
            for message in request.messages:
                entry: dict[str, object] = {"role": message.role, "content": message.content}
                if message.tool_calls:
                    entry["content"] = message.content or None
                    entry["tool_calls"] = [
                        {"id": call.id, "type": "function", "function": {"name": call.name,
                         "arguments": json.dumps(call.arguments, allow_nan=False, separators=(",", ":"))}}
                        for call in message.tool_calls
                    ]
                if message.tool_call_id is not None:
                    entry["tool_call_id"] = message.tool_call_id
                messages.append(entry)
            data = json.dumps(body, allow_nan=False, separators=(",", ":")).encode("utf-8")
            if len(data) > self._max_request:
                return GenerationResponse(error=ErrorCode.INVALID_REQUEST)
        except (ValueError, TypeError, RecursionError, UnicodeError):
            return GenerationResponse(error=ErrorCode.INVALID_REQUEST)
        start = perf_counter_ns()
        status = None
        try:
            with self._opener.open(self._request("/chat/completions", data, stream=request.stream), timeout=self._timeout) as response:
                status = response.status
                completion = _Completion()
                if request.stream:
                    self._stream(response, completion)
                else:
                    completion.chunk(self._read_json(response), streaming=False)
            return completion.response(request, start, status)
        except HTTPError as failure:
            error, status = ErrorCode.HTTP_ERROR, failure.code
            failure.close()
        except _Fault as failure:
            error = failure.code
        except TimeoutError:
            error = ErrorCode.TIMEOUT
        except URLError as failure:
            error = ErrorCode.TIMEOUT if isinstance(failure.reason, TimeoutError) else ErrorCode.CONNECTION_ERROR
        except (OSError, HTTPException):
            error = ErrorCode.CONNECTION_ERROR
        # Discard partial text, tool fragments, raw bodies and exception details.
        return GenerationResponse(error=error, http_status=status,
                                  timings=Timings(end_to_end_ns=perf_counter_ns() - start))
