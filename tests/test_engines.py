"""Synthetic HTTP fixtures only; loopback is explicitly authorized for this gate."""

from dataclasses import replace
from email.message import Message as Headers
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from threading import Thread
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit

from modellab.engines import (
    Capabilities, EngineAdapter, ErrorCode, Feature, FinishReason,
    GenerationRequest, Message, OpenAIAdapter, Support, ToolDefinition,
)
from modellab.engines.openai import DEFAULT_CAPABILITIES, EndpointCapabilities


REQUEST = GenerationRequest("synthetic-model", (Message("user", "synthetic prompt"),))
USAGE = {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
PHASES = {"prompt_n": 5, "prompt_ms": 1.25, "predicted_n": 3, "predicted_ms": 2.5}
CANARY = "synthetic-private-canary"
TOOL = ToolDefinition("synthetic_tool", {"type": "object", "properties": {"count": {"type": "integer"}}})


def completion(**extra: object) -> dict[str, object]:
    return {"choices": [{"index": 0, "message": {"role": "assistant", "content": "synthetic answer"},
                         "finish_reason": "stop"}], "usage": USAGE, **extra}


def delta(content: str | None = None, *, finish: str | None = None,
          **fields: object) -> dict[str, object]:
    return {"choices": [{"index": 0, "delta": {"content": content, **fields}, "finish_reason": finish}]}


def sse(*events: object, done: bool = True) -> bytes:
    # Comments, CRLF and multi-line data exercise SSE framing, not JSON-lines.
    result = b": synthetic heartbeat\r\n\r\n"
    for event in events:
        encoded = json.dumps(event, indent=1).splitlines()
        result += b"".join(b"data: " + line.encode() + b"\r\n" for line in encoded) + b"\r\n"
    return result + (b"data: [DONE]\r\n\r\n" if done else b"")


class EndpointCases:
    """The same behavior checks run with urllib and with an in-memory transport."""

    def fixtures(self) -> None:
        self.payload = json.dumps(completion()).encode()
        self.models_payload = json.dumps({"data": [{"id": "synthetic-model"}]}).encode()
        self.status = 200
        self.content_type = "application/json"
        self.delay = 0.0
        self.headers: dict[str, str] = {}
        self.requests: list[tuple[str, dict[str, str], object]] = []

    def adapter(self, **kwargs: object) -> OpenAIAdapter:
        client = OpenAIAdapter(self.base_url, api_key="", **kwargs)
        self.addCleanup(client.close)
        return client

    def set_json(self, body: object) -> None:
        self.payload = json.dumps(body).encode()

    def set_stream(self, *events: object, done: bool = True) -> None:
        self.content_type = "text/event-stream; charset=utf-8"
        self.payload = sse(*events, done=done)

    def assert_sanitized_failure(self, response: object, code: ErrorCode) -> None:
        self.assertFalse(response.ok)
        self.assertEqual(response.error, code)
        self.assertEqual(response.text, "")
        self.assertEqual(response.tool_calls, ())
        self.assertIsNone(response.counts.input_tokens)
        self.assertIsNone(response.timings.prefill_ns)
        diagnostic = repr(response) + json.dumps(response.metrics())
        for secret in (CANARY, self.base_url, "http://example.com", "synthetic prompt"):
            self.assertNotIn(secret, diagnostic)

    def test_preflight_models_and_missing_model(self) -> None:
        client = self.adapter()
        response = client.preflight(REQUEST)
        self.assertTrue(response.ok)
        self.assertTrue(response.model_available)
        self.assertEqual(response.http_status, 200)
        self.assertEqual(response.capabilities.usage_counts, Support.UNKNOWN)
        self.assertEqual(response.capabilities.server_phase_timings, Support.UNKNOWN)
        self.assertEqual(self.requests[0][0], "/v1/models")
        missing = client.preflight(replace(REQUEST, model=CANARY))
        self.assertFalse(missing.model_available)
        self.assertEqual(missing.error, ErrorCode.MODEL_NOT_FOUND)
        self.assertNotIn(CANARY, repr(missing))

    def test_non_streaming_request_and_usage(self) -> None:
        response = self.adapter().generate(REQUEST)
        self.assertTrue(response.ok)
        self.assertEqual(response.text, "synthetic answer")
        self.assertEqual(response.finish_reason, FinishReason.STOP)
        self.assertEqual((response.counts.input_tokens, response.counts.output_tokens, response.counts.total_tokens), (5, 3, 8))
        self.assertGreater(response.timings.end_to_end_ns, 0)
        self.assertIsNone(response.timings.time_to_first_output_ns)
        self.assertIsNone(response.timings.stream_duration_ns)
        self.assertIsNone(response.timings.prefill_ns)
        self.assertIsNone(response.timings.decode_ns)
        path, headers, body = self.requests[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertNotIn("Authorization", headers)
        self.assertEqual(body, {"model": "synthetic-model", "messages": [{"role": "user", "content": "synthetic prompt"}],
                                "stream": False, "max_tokens": 128, "temperature": 0.0, "n": 1})
        self.assertNotIn(response.text, json.dumps(response.metrics()) + repr(response))

    def test_server_timings_use_ns_and_distinct_token_counts(self) -> None:
        self.set_json(completion(timings={**PHASES, "prompt_n": 4, "predicted_n": 2}))
        response = self.adapter().generate(REQUEST)
        self.assertTrue(response.ok)
        self.assertEqual(response.timings.prefill_ns, 1_250_000)
        self.assertEqual(response.timings.decode_ns, 2_500_000)
        self.assertEqual((response.timings.prefill_tokens, response.timings.decode_tokens), (4, 2))
        self.assertEqual((response.counts.input_tokens, response.counts.output_tokens), (5, 3))

    def test_missing_and_partial_usage_stay_null(self) -> None:
        for usage in (None, {}, {"prompt_tokens": 5}):
            with self.subTest(usage=usage):
                body = completion()
                if usage is None:
                    del body["usage"]
                else:
                    body["usage"] = usage
                self.set_json(body)
                response = self.adapter().generate(REQUEST)
                self.assertTrue(response.ok)
                self.assertIsNone(response.counts.output_tokens)
                self.assertIsNone(response.counts.total_tokens)
                self.assertIsNone(response.timings.prefill_ns)
                self.assertIsNone(response.timings.decode_ns)

    def test_zero_counts_partial_timings_and_unknown_finish_reason(self) -> None:
        body = completion(usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                          timings={"prompt_n": 0, "prompt_ms": 0})
        body["choices"][0]["message"]["content"] = ""
        body["choices"][0]["finish_reason"] = CANARY
        self.set_json(body)
        response = self.adapter().generate(REQUEST)
        self.assertTrue(response.ok)
        self.assertEqual(response.counts.total_tokens, 0)
        self.assertEqual(response.timings.prefill_ns, 0)
        self.assertEqual(response.timings.prefill_tokens, 0)
        self.assertIsNone(response.timings.decode_ns)
        self.assertIsNone(response.timings.decode_tokens)
        self.assertEqual(response.finish_reason, FinishReason.OTHER)
        self.assertNotIn(CANARY, json.dumps(response.metrics()))

    def test_streaming_usage_timings_and_client_clock(self) -> None:
        self.set_stream(delta(role="assistant"), delta("synthetic "), delta("answer"),
                        delta(finish="stop"), {"choices": [], "usage": USAGE, "timings": PHASES})
        caps = replace(DEFAULT_CAPABILITIES, usage_counts=Support.SUPPORTED, server_phase_timings=Support.SUPPORTED)
        request = replace(REQUEST, stream=True, require_usage=True, require_phase_timings=True)
        client = self.adapter(capabilities=caps)
        with patch("modellab.engines.openai.perf_counter_ns", side_effect=[100, 200, 350, 500]):
            response = client.generate(request)
        self.assertTrue(response.ok)
        self.assertEqual(response.text, "synthetic answer")
        self.assertEqual(response.timings.end_to_end_ns, 400)
        self.assertEqual(response.timings.time_to_first_output_ns, 100)
        self.assertEqual(response.timings.stream_duration_ns, 150)
        self.assertEqual(response.timings.prefill_ns, 1_250_000)
        self.assertEqual(response.timings.decode_ns, 2_500_000)
        self.assertEqual(response.counts.total_tokens, 8)
        self.assertTrue(self.requests[0][2]["stream"])
        self.assertEqual(self.requests[0][2]["stream_options"], {"include_usage": True})

    def test_streaming_without_usage_or_phase_support(self) -> None:
        self.set_stream(delta("synthetic"), delta(finish="length"))
        caps = replace(DEFAULT_CAPABILITIES, usage_counts=Support.UNSUPPORTED, server_phase_timings=Support.UNSUPPORTED)
        response = self.adapter(capabilities=caps).generate(replace(REQUEST, stream=True))
        self.assertTrue(response.ok)
        self.assertEqual(response.finish_reason, FinishReason.LENGTH)
        self.assertIsNone(response.counts.output_tokens)
        self.assertIsNone(response.timings.prefill_ns)
        self.assertIsNone(response.timings.decode_ns)
        self.assertIsNotNone(response.timings.time_to_first_output_ns)
        self.assertEqual(response.timings.stream_duration_ns, 0)
        self.assertNotIn("stream_options", self.requests[0][2])

    def test_non_streaming_tool_calls_are_parsed_and_not_in_metrics(self) -> None:
        body = completion()
        body["choices"] = [{"message": {"content": None, "tool_calls": [
            {"id": "synthetic-call", "type": "function", "function": {"name": TOOL.name, "arguments": json.dumps({"count": 2, "note": CANARY})}}
        ]}, "finish_reason": "tool_calls"}]
        self.set_json(body)
        response = self.adapter().generate(replace(REQUEST, tools=(TOOL,), tool_choice="required"))
        self.assertTrue(response.ok)
        self.assertEqual(response.finish_reason, FinishReason.TOOL_CALLS)
        self.assertEqual(response.tool_calls[0].name, TOOL.name)
        self.assertEqual(response.tool_calls[0].id, "synthetic-call")
        self.assertEqual(response.tool_calls[0].arguments, {"count": 2, "note": CANARY})
        self.assertNotIn(CANARY, json.dumps(response.metrics()) + repr(response))
        self.assertEqual(response.metrics()["tool_call_count"], 1)
        self.assertEqual(self.requests[0][2]["tools"][0]["function"]["parameters"], TOOL.parameters)
        self.assertEqual(self.requests[0][2]["tool_choice"], "required")

    def test_streamed_tool_fragments_and_multiple_calls(self) -> None:
        self.set_stream(
            delta(tool_calls=[{"index": 0, "id": "synthetic-a", "type": "function",
                               "function": {"name": "synthetic_", "arguments": '{"count":'}},
                              {"index": 1, "id": "synthetic-b", "type": "function",
                               "function": {"name": "synthetic_tool", "arguments": "{}"}}]),
            delta(tool_calls=[{"index": 0, "function": {"name": "tool", "arguments": "2}"}}]),
            delta(finish="tool_calls"), {"choices": [], "usage": USAGE})
        response = self.adapter().generate(replace(REQUEST, stream=True, tools=(TOOL,)))
        self.assertTrue(response.ok)
        self.assertEqual([call.id for call in response.tool_calls], ["synthetic-a", "synthetic-b"])
        self.assertEqual(response.tool_calls[0].name, "synthetic_tool")
        self.assertEqual(response.tool_calls[0].arguments, {"count": 2})
        self.assertEqual(response.tool_calls[1].arguments, {})
        self.assertIsNotNone(response.timings.time_to_first_output_ns)

    def test_unsupported_controls_and_unknown_required_metrics_do_not_send(self) -> None:
        cases = [(dict(mtp_enabled=True), Feature.MTP_CONTROL), (dict(mtp_enabled=False), Feature.MTP_CONTROL),
                 (dict(speculative_tokens=0), Feature.MTP_CONTROL), (dict(key_cache_type="q8_0"), Feature.CACHE_TYPE_CONTROL),
                 (dict(value_cache_type="f16"), Feature.CACHE_TYPE_CONTROL), (dict(require_usage=True), Feature.USAGE_COUNTS),
                 (dict(require_phase_timings=True), Feature.SERVER_PHASE_TIMINGS)]
        client = self.adapter()
        for settings, feature in cases:
            with self.subTest(settings=settings):
                request = replace(REQUEST, **settings)
                for response in (client.preflight(request), client.generate(request)):
                    self.assertEqual(response.error, ErrorCode.UNSUPPORTED_FEATURE)
                    self.assertEqual(response.unsupported_features, (feature,))
        self.assertEqual(self.requests, [])

    def test_declared_unsupported_streaming_tools_and_timings(self) -> None:
        caps = replace(DEFAULT_CAPABILITIES, streaming=Support.UNSUPPORTED, tool_calls=Support.UNSUPPORTED,
                       server_phase_timings=Support.UNSUPPORTED)
        client = self.adapter(capabilities=caps)
        for settings, feature in ((dict(stream=True), Feature.STREAMING), (dict(tools=(TOOL,)), Feature.TOOL_CALLS),
                                  (dict(require_phase_timings=True), Feature.SERVER_PHASE_TIMINGS)):
            response = client.generate(replace(REQUEST, **settings))
            self.assertEqual(response.error, ErrorCode.UNSUPPORTED_FEATURE)
            self.assertEqual(response.unsupported_features, (feature,))
        self.assertEqual(self.requests, [])

    def test_declared_metrics_missing_at_runtime_fail(self) -> None:
        caps = replace(DEFAULT_CAPABILITIES, usage_counts=Support.SUPPORTED, server_phase_timings=Support.SUPPORTED)
        client = self.adapter(capabilities=caps)
        self.set_json(completion(usage=None))
        for request in (replace(REQUEST, require_usage=True), replace(REQUEST, require_phase_timings=True)):
            self.assert_sanitized_failure(client.generate(request), ErrorCode.MISSING_METRICS)

    def test_timeout_preflight_and_generation(self) -> None:
        self.delay = 0.15
        client = self.adapter(timeout_seconds=0.02)
        self.assert_sanitized_failure(client.generate(REQUEST), ErrorCode.TIMEOUT)
        self.assertEqual(client.preflight(REQUEST).error, ErrorCode.TIMEOUT)

    def test_connection_error(self) -> None:
        with self.refused_client() as client:
            self.assert_sanitized_failure(client.generate(REQUEST), ErrorCode.CONNECTION_ERROR)
            self.assertEqual(client.preflight(REQUEST).error, ErrorCode.CONNECTION_ERROR)

    def test_http_errors_have_status_without_raw_body(self) -> None:
        self.payload = self.models_payload = f"{CANARY} http://example.com".encode()
        client = self.adapter()
        for status in (401, 429, 500):
            with self.subTest(status=status):
                self.status = status
                response = client.generate(REQUEST)
                self.assert_sanitized_failure(response, ErrorCode.HTTP_ERROR)
                self.assertEqual(response.http_status, status)
                result = client.preflight(REQUEST)
                self.assertEqual(result.error, ErrorCode.HTTP_ERROR)
                self.assertEqual(result.http_status, status)
                self.assertNotIn(CANARY, repr(result))

    def test_redirects_are_not_followed(self) -> None:
        self.status = 302
        self.headers["Location"] = self.base_url + "/unexpected"
        response = self.adapter().generate(REQUEST)
        self.assert_sanitized_failure(response, ErrorCode.HTTP_ERROR)
        self.assertEqual(response.http_status, 302)
        self.assertEqual(len(self.requests), 1)

    def test_malformed_json_is_sanitized(self) -> None:
        client = self.adapter()
        for body in (b'{"broken":', b'\xff', b'{"usage":NaN}', b'{"choices":[],"choices":[]}', b'[' * 1100):
            with self.subTest(body=body[:20]):
                self.payload = self.models_payload = body
                self.assert_sanitized_failure(client.generate(REQUEST), ErrorCode.MALFORMED_JSON)
                self.assertEqual(client.preflight(REQUEST).error, ErrorCode.MALFORMED_JSON)

    def test_invalid_usage_and_timings_are_not_valid_measurements(self) -> None:
        client = self.adapter()
        for body in (completion(usage={"prompt_tokens": True}), completion(usage={"completion_tokens": -1}),
                     completion(usage={"total_tokens": 2**64}), completion(usage={**USAGE, "total_tokens": 99}),
                     completion(timings={"prompt_ms": -1}), completion(timings={"prompt_ms": "1"}),
                     completion(timings={"predicted_ms": 1e30}), completion(timings={"predicted_n": False}),
                     completion(usage=[]), completion(timings=[])):
            with self.subTest(body=body):
                self.set_json(body)
                self.assert_sanitized_failure(client.generate(REQUEST), ErrorCode.MALFORMED_RESPONSE)

    def test_bad_tool_arguments_and_legacy_calls_fail(self) -> None:
        client = self.adapter()
        for arguments, code in (("{broken", ErrorCode.MALFORMED_JSON), ("[]", ErrorCode.MALFORMED_RESPONSE),
                                ('{"count":1e999}', ErrorCode.MALFORMED_JSON)):
            self.set_json({"choices": [{"message": {"tool_calls": [{"id": "synthetic-call", "function": {
                "name": "synthetic_tool", "arguments": arguments}}]}, "finish_reason": "tool_calls"}]})
            self.assert_sanitized_failure(client.generate(REQUEST), code)
        self.set_json({"choices": [{"message": {"function_call": {}}, "finish_reason": "function_call"}]})
        self.assert_sanitized_failure(client.generate(REQUEST), ErrorCode.MALFORMED_RESPONSE)

    def test_response_schema_and_server_error_envelopes(self) -> None:
        client = self.adapter()
        for body in ([], {}, {"choices": []}, {"choices": [None]}, {"choices": [{"message": None}]},
                     {"choices": [{"message": {"content": []}, "finish_reason": "stop"}]}):
            self.set_json(body)
            self.assert_sanitized_failure(client.generate(REQUEST), ErrorCode.MALFORMED_RESPONSE)
        self.set_json({"error": {"message": CANARY}})
        self.assert_sanitized_failure(client.generate(REQUEST), ErrorCode.SERVER_ERROR)
        self.models_payload = self.payload
        self.assertEqual(client.preflight(REQUEST).error, ErrorCode.SERVER_ERROR)
        self.models_payload = b'{"data":[{}]}'
        self.assertEqual(client.preflight(REQUEST).error, ErrorCode.MALFORMED_RESPONSE)

    def test_interrupted_streams_discard_partial_output(self) -> None:
        client = self.adapter()
        request = replace(REQUEST, stream=True)
        for events, done in (((delta(CANARY), delta(finish="stop")), False), ((delta(CANARY),), True)):
            self.set_stream(*events, done=done)
            self.assert_sanitized_failure(client.generate(request), ErrorCode.STREAM_INTERRUPTED)

    def test_stream_errors_bad_json_and_wrong_content_type(self) -> None:
        client = self.adapter()
        request = replace(REQUEST, stream=True)
        self.set_stream(delta(CANARY))
        self.payload = sse(delta(CANARY), done=False) + b"data: {broken\n\n"
        self.assert_sanitized_failure(client.generate(request), ErrorCode.MALFORMED_JSON)
        self.payload = sse(delta(CANARY), done=False) + b"event: error\ndata: synthetic-private-canary\n\n"
        self.assert_sanitized_failure(client.generate(request), ErrorCode.SERVER_ERROR)
        self.content_type = "application/json"
        self.set_json(completion())
        self.assert_sanitized_failure(client.generate(request), ErrorCode.MALFORMED_RESPONSE)

    def test_response_and_stream_size_limits(self) -> None:
        self.assert_sanitized_failure(self.adapter(max_response_bytes=20).generate(REQUEST), ErrorCode.RESPONSE_TOO_LARGE)
        self.assertEqual(self.adapter(max_response_bytes=20).preflight(REQUEST).error, ErrorCode.RESPONSE_TOO_LARGE)
        self.set_stream(delta("synthetic output"), delta(finish="stop"))
        self.assert_sanitized_failure(self.adapter(max_event_bytes=40).generate(replace(REQUEST, stream=True)), ErrorCode.RESPONSE_TOO_LARGE)
        self.assert_sanitized_failure(self.adapter(max_response_bytes=100).generate(replace(REQUEST, stream=True)), ErrorCode.RESPONSE_TOO_LARGE)

    def test_invalid_requests_and_request_byte_limit_do_not_send(self) -> None:
        client = self.adapter()
        for settings in (dict(model=""), dict(messages=()), dict(stream=1), dict(max_tokens=0),
                         dict(temperature=float("nan")), dict(tools=(TOOL, TOOL)), dict(tool_choice="required"),
                         dict(key_cache_type="unknown"), dict(speculative_tokens=-1), dict(mtp_enabled=1),
                         dict(messages=(Message("unknown", CANARY),))):
            with self.subTest(settings=settings):
                request = replace(REQUEST, **settings)
                self.assertEqual(client.generate(request).error, ErrorCode.INVALID_REQUEST)
                self.assertEqual(client.preflight(request).error, ErrorCode.INVALID_REQUEST)
        self.assertEqual(self.adapter(max_request_bytes=10).generate(REQUEST).error, ErrorCode.INVALID_REQUEST)
        invalid_tool = ToolDefinition("synthetic_tool", {"type": "object", "default": float("nan")})
        self.assertEqual(client.generate(replace(REQUEST, tools=(invalid_tool,))).error, ErrorCode.INVALID_REQUEST)
        self.assertEqual(self.requests, [])

    def test_runtime_environment_credentials_and_v1_suffix(self) -> None:
        with patch.dict(os.environ, {"MODELLAB_OPENAI_BASE_URL": self.base_url + "/v1/",
                                     "MODELLAB_OPENAI_API_KEY": CANARY}):
            with OpenAIAdapter() as client:
                self.assertTrue(client.preflight(REQUEST).ok)
                response = client.generate(REQUEST)
                self.assertTrue(response.ok)
                self.assertNotIn(CANARY, repr(client) + repr(response) + json.dumps(response.metrics()))
            self.assertEqual(self.requests[0][0], "/v1/models")
            self.assertEqual(self.requests[1][0], "/v1/chat/completions")
            self.assertEqual(self.requests[1][1]["Authorization"], "Bearer " + CANARY)
            self.adapter().generate(REQUEST)  # Explicit empty key overrides environment.
            self.assertNotIn("Authorization", self.requests[2][1])

    def test_close_is_idempotent_and_context_manager_closes(self) -> None:
        with self.adapter() as client:
            self.assertIsInstance(client, EngineAdapter)
            self.assertTrue(client.preflight(REQUEST).ok)
        client.close()
        self.assertEqual(client.preflight(REQUEST).error, ErrorCode.CLOSED)
        self.assertEqual(client.generate(REQUEST).error, ErrorCode.CLOSED)
        self.assertEqual(len(self.requests), 1)


class EndpointTests(EndpointCases, unittest.TestCase):
    """Real urllib integration against the requested threaded loopback server."""

    def setUp(self) -> None:
        self.fixtures()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                pass  # Never write request data or errors to logs.

            def do_GET(self) -> None:
                self.respond(None)

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self.respond(body)

            def respond(self, body: object) -> None:
                owner.requests.append((self.path, dict(self.headers), body))
                payload = owner.models_payload if self.command == "GET" else owner.payload
                status, content_type, headers = owner.status, owner.content_type, dict(owner.headers)
                time.sleep(owner.delay)
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Content-Length", str(len(payload)))
                    for key, value in headers.items():
                        self.send_header(key, value)
                    self.end_headers()
                    self.wfile.write(payload)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

        try:
            self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        except PermissionError:
            self.skipTest("loopback sockets prohibited by execution environment; in-memory tests still run")
        self.thread = Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self.thread.start()
        self.base_url = f"http://{self.server.server_address[0]}:{self.server.server_address[1]}"
        self.addCleanup(self.stop_server)

    def stop_server(self) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)
        self.server.server_close()

    def refused_client(self) -> OpenAIAdapter:
        # A freshly closed loopback listener gives a local refused connection.
        unused = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
        port = unused.server_address[1]
        unused.server_close()
        return OpenAIAdapter(f"http://127.0.0.1:{port}", api_key="", timeout_seconds=0.1)


class MemoryResponse(BytesIO):
    def __init__(self, body: bytes, status: int, content_type: str) -> None:
        super().__init__(body)
        self.status = status
        self.headers = Headers()
        self.headers["Content-Type"] = content_type


class MemoryTransportTests(EndpointCases, unittest.TestCase):
    """Always-on parsing/contract tests; not a substitute for HTTP integration."""

    def setUp(self) -> None:
        self.fixtures()
        self.base_url = "http://example.com"
        self.transport_error: Exception | None = None
        self.responses: list[BytesIO] = []
        transport = patch("modellab.engines.openai.build_opener", return_value=self)
        transport.start()
        self.addCleanup(transport.stop)

    def open(self, request: object, timeout: float) -> MemoryResponse:
        if self.transport_error is not None:
            raise self.transport_error
        body = json.loads(request.data) if request.data is not None else None
        headers = dict(request.header_items())
        self.requests.append((urlsplit(request.full_url).path, headers, body))
        if self.delay > timeout:
            raise TimeoutError(CANARY)
        payload = self.models_payload if request.get_method() == "GET" else self.payload
        if self.status >= 300:
            raw = BytesIO(payload)
            self.responses.append(raw)
            raise HTTPError(request.full_url, self.status, CANARY, Headers(), raw)
        response = MemoryResponse(payload, self.status, self.content_type)
        self.responses.append(response)
        return response

    def refused_client(self) -> OpenAIAdapter:
        self.transport_error = URLError(CANARY)
        return self.adapter()

    def test_response_handles_close_on_success_and_failure(self) -> None:
        client = self.adapter()
        client.preflight(REQUEST)
        client.generate(REQUEST)
        self.payload = b"malformed"
        client.generate(REQUEST)
        self.status = 500
        client.generate(REQUEST)
        client.preflight(REQUEST)
        self.assertEqual(len(self.responses), 5)
        self.assertTrue(all(response.closed for response in self.responses))

    def test_wrapped_socket_timeout_and_stream_read_failure(self) -> None:
        client = self.adapter()
        self.transport_error = URLError(TimeoutError(CANARY))
        self.assertEqual(client.preflight(REQUEST).error, ErrorCode.TIMEOUT)
        self.assert_sanitized_failure(client.generate(REQUEST), ErrorCode.TIMEOUT)
        self.transport_error = None
        self.set_stream(delta(CANARY))
        with patch.object(MemoryResponse, "readline", side_effect=TimeoutError(CANARY)):
            self.assert_sanitized_failure(client.generate(replace(REQUEST, stream=True)), ErrorCode.TIMEOUT)
        self.assertTrue(self.responses[-1].closed)


class ContractTests(unittest.TestCase):
    def test_prompt_cache_capability_requires_explicit_engine_style(self) -> None:
        from modellab.benchmark import prompt_cache_policy
        with OpenAIAdapter("http://example.com", "", engine_style="llamacpp") as client:
            self.assertEqual(client.capabilities.disable_prompt_cache, Support.SUPPORTED)
            self.assertEqual(prompt_cache_policy(client), "disabled")
        with OpenAIAdapter("http://example.com", "") as client:
            self.assertEqual(client.capabilities.disable_prompt_cache, Support.UNSUPPORTED)
            self.assertEqual(prompt_cache_policy(client), "distinct_prompts")
            self.assertEqual(prompt_cache_policy(client, distinct_prompts=False), "uncontrolled")
        forced = EndpointCapabilities(**DEFAULT_CAPABILITIES.__dict__, disable_prompt_cache=Support.SUPPORTED)
        with self.assertRaises(ValueError):
            OpenAIAdapter("http://example.com", "", capabilities=forced)
        with self.assertRaises(ValueError):
            OpenAIAdapter("http://example.com", "", engine_style="unknown")

    def test_global_openai_environment_is_ignored(self) -> None:
        with patch.dict(os.environ, {"OPENAI_BASE_URL": "http://example.com/global", "OPENAI_API_KEY": CANARY}, clear=True):
            with self.assertRaises(ValueError):
                OpenAIAdapter()
            with OpenAIAdapter("http://example.com/explicit") as client:
                request = client._request("/models")
                self.assertEqual(request.full_url, "http://example.com/explicit/v1/models")
                self.assertIsNone(request.get_header("Authorization"))

    def test_namespaced_environment_and_explicit_arguments_win(self) -> None:
        with patch.dict(os.environ, {"OPENAI_BASE_URL": "http://example.com/global", "OPENAI_API_KEY": "synthetic-global",
                                     "MODELLAB_OPENAI_BASE_URL": "http://example.com/scoped",
                                     "MODELLAB_OPENAI_API_KEY": "synthetic-scoped"}, clear=True):
            with OpenAIAdapter() as client:
                request = client._request("/models")
                self.assertEqual(request.full_url, "http://example.com/scoped/v1/models")
                self.assertEqual(request.get_header("Authorization"), "Bearer synthetic-scoped")
            with OpenAIAdapter("http://example.com/explicit", "") as client:
                self.assertEqual(client._request("/models").full_url, "http://example.com/explicit/v1/models")
                self.assertIsNone(client._request("/models").get_header("Authorization"))

    def test_interface_is_abstract_and_declarations_are_explicit(self) -> None:
        with self.assertRaises(TypeError):
            EngineAdapter()
        self.assertEqual(Capabilities().streaming, Support.UNKNOWN)
        with self.assertRaisesRegex(ValueError, "Support"):
            Capabilities(streaming=True)
        with self.assertRaisesRegex(ValueError, "cannot declare"):
            OpenAIAdapter("http://example.com", api_key="", capabilities=replace(DEFAULT_CAPABILITIES, mtp_control=Support.SUPPORTED))

    def test_invalid_runtime_configuration_has_static_errors(self) -> None:
        for url in ("", "file:///synthetic", "http://example.com:bad", "http://example.com?synthetic-private-canary",
                    "http://example.com/#synthetic-private-canary", "http://example.com/\nsynthetic-private-canary",
                    "http://example.com/\N{SNOWMAN}"):
            with self.subTest(url=url), self.assertRaises(ValueError) as caught:
                OpenAIAdapter(url, api_key="")
            self.assertNotIn(CANARY, str(caught.exception))
            self.assertNotIn(url or "example.com", str(caught.exception))
        for settings in (dict(timeout_seconds=0), dict(timeout_seconds=float("nan")),
                         dict(max_response_bytes=-1), dict(max_event_bytes=True), dict(max_request_bytes=0)):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                OpenAIAdapter("http://example.com", api_key="", **settings)


if __name__ == "__main__":
    unittest.main()
