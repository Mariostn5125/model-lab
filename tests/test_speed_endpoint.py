"""Speed CLI/transport checks with synthetic in-memory and loopback endpoints."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import urlsplit

from modellab.benchmark import SpeedConfig, SpeedEndpoint, run_speed
from modellab.cli import main
from modellab.domain import Result, ResultStatus
from modellab.engines import Support
from modellab.engines.openai import DEFAULT_CAPABILITIES
from tests.test_benchmark import FakeClock, ROOT
from tests.test_engines import MemoryResponse, sse


class SpeedEndpointCases:
    def fixtures(self):
        self.directory = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.calls = []
        self.generations = 0
        self.fail_generation = None
        self.tokenizer_available = True
        self.template_available = True
        self.usage = True
        self.timings = True
        self.config = SpeedConfig(300000, contexts=(8,), mtp_modes=("uncontrolled",), output_tokens=4, warmups=1, repeats=2)

    def reply(self, route, body):
        self.calls.append((route, body))
        status, content_type = 200, "application/json"
        if route == "/v1/models":
            value = {"data": [{"id": "synthetic-model"}]}
        elif route == "/apply-template" and self.template_available:
            value = {"prompt": body["messages"][0]["content"] + " template"}
        elif route == "/tokenize" and self.tokenizer_available:
            value = {"tokens": [0] * len(body["content"].split())}
        elif route == "/v1/chat/completions":
            self.generations += 1
            if self.generations == self.fail_generation:
                return 500, content_type, b"synthetic-private-canary http://example.com"
            size = len(body["messages"][0]["content"].split()) + 1
            metadata = {}
            if self.usage:
                metadata["usage"] = {"prompt_tokens": size, "completion_tokens": 4, "total_tokens": size + 4}
            if self.timings:
                metadata["timings"] = {"prompt_n": size, "prompt_ms": 2000, "predicted_n": 4, "predicted_ms": 1000}
            if body["stream"]:
                chunks = [
                    {"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
                    {"choices": [{"index": 0, "delta": {"content": "synthetic output"}, "finish_reason": None}]},
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}], **metadata},
                ]
                return 200, "text/event-stream", sse(*chunks)
            value = {"choices": [{"index": 0, "message": {"role": "assistant", "content": "synthetic output"},
                                   "finish_reason": "length"}], **metadata}
        else:
            status, value = 404, {"error": "synthetic unavailable"}
        return status, content_type, json.dumps(value).encode()

    def client(self):
        client = SpeedEndpoint(self.base_url, "", seed=self.config.seed,
                               capabilities=replace(DEFAULT_CAPABILITIES, usage_counts=Support.SUPPORTED),
                               max_request_bytes=8 * 1024 * 1024)
        self.addCleanup(client.close)
        return client

    def execute(self, config=None):
        client = self.client()
        return run_speed(client, "synthetic-model", config or self.config, tokenizer=client.tokenize,
                         runs_directory=self.root, clock=FakeClock(), wall_clock=FakeClock())

    def test_endpoint_all_contexts_uncontrolled_and_default_mtp_unsupported(self):
        run = self.execute(replace(self.config, contexts=(8192, 65536, 262144), warmups=0, repeats=1))
        self.assertEqual(run.status, "complete")
        self.assertEqual([cell.metrics["input_tokens"].value for cell in run.results], [8192, 65536, 262144])
        self.assertTrue(all(cell.settings.engine_options["input_length_verification"] == "verified_chat" for cell in run.results))
        self.assertTrue(all(cell.metrics["decode_tokens_per_second"].value == 4 for cell in run.results))
        self.assertTrue(all(cell.metrics["time_to_first_output_ns"].value is not None for cell in run.results))
        self.assertTrue(any(route == "/tokenize" for route, _ in self.calls))
        generation_bodies = [body for route, body in self.calls if route == "/v1/chat/completions"]
        self.assertTrue(all(body["seed"] == 0 and body["max_tokens"] == 4 for body in generation_bodies))
        self.assertTrue(all(body["stream_options"] == {"include_usage": True} for body in generation_bodies))
        self.calls.clear()
        unsupported = self.execute(replace(self.config, contexts=(8192, 65536, 262144), mtp_modes=("off", "on")))
        self.assertEqual(len(unsupported.results), 6)
        self.assertTrue(all(cell.status == ResultStatus.UNSUPPORTED for cell in unsupported.results))
        self.assertEqual(self.calls, [])

    def test_cli_partial_result_on_http_failure_with_warmup_excluded(self):
        self.fail_generation = 3  # Warmup, successful measurement, failed measurement.
        output = StringIO()
        with redirect_stdout(output):
            code = main(["run", "speed", "--base-url", self.base_url, "--api-key", "", "--model", "synthetic-model",
                         "--model-context-limit", "12", "--contexts", "8", "--output-tokens", "4", "--repeats", "2",
                         "--mtp", "uncontrolled", "--non-streaming", "--runs-dir", str(self.root), "--seed", "42"])
        self.assertEqual(code, 3)
        directory = next(self.root.iterdir())
        records = [Result.from_dict(value) for value in json.loads((directory / "results.json").read_text())]
        self.assertEqual(records[0].status, ResultStatus.PARTIAL)
        self.assertEqual(records[0].sample_count, 1)
        self.assertEqual(records[0].settings.engine_options["failure_count"], "1")
        self.assertEqual(records[0].metrics["prefill_tokens_per_second"].value, 4)
        self.assertEqual(json.loads((directory / "manifest.json").read_text())["status"], "partial")
        self.assertTrue(all(body["seed"] == 42 for route, body in self.calls if route == "/v1/chat/completions"))
        for path in directory.iterdir():
            self.assertNotIn("synthetic-model", path.read_text())
            self.assertNotIn(self.base_url, path.read_text())
            self.assertNotIn("synthetic-private-canary", path.read_text())
        self.assertNotIn(self.base_url, output.getvalue())

    def test_unavailable_tokenizer_usage_and_phase_timings(self):
        self.tokenizer_available = self.template_available = self.usage = self.timings = False
        # A non-tokenizing endpoint still supports explicitly unverified measurements.
        run = self.execute()
        cell = run.results[0]
        self.assertEqual(cell.settings.engine_options["input_length_verification"], "tokenizer_unavailable")
        self.assertEqual(cell.settings.engine_options["output_length_verification"], "unverified_usage_missing")
        for name in ("prefill_tokens_per_second", "decode_tokens_per_second", "input_tokens", "output_tokens"):
            self.assertIsNone(cell.metrics[name].value)
        self.assertIsNotNone(cell.metrics["end_to_end_ns"].value)
        self.assertIsNotNone(cell.metrics["stream_duration_ns"].value)

    def test_content_only_tokenizer_is_not_full_input_verification(self):
        self.template_available = False
        run = self.execute()
        cell = run.results[0]
        self.assertEqual(cell.status, ResultStatus.COMPLETE)
        self.assertEqual(cell.settings.engine_options["input_length_verification"], "content_only")
        self.assertEqual(cell.metrics["input_tokens"].value, 9)

    def test_llamacpp_cache_disabled_and_warmups_have_distinct_verified_prompts(self):
        output = StringIO()
        with redirect_stdout(output):
            code = main(["run", "speed", "--base-url", self.base_url, "--api-key", "", "--model", "synthetic-model",
                         "--engine-style", "llamacpp", "--model-context-limit", "12", "--contexts", "8",
                         "--output-tokens", "4", "--warmups", "1", "--repeats", "2", "--mtp", "uncontrolled",
                         "--runs-dir", str(self.root / "runs")])
        self.assertEqual(code, 0)
        bodies = [body for route, body in self.calls if route == "/v1/chat/completions"]
        self.assertEqual(len(bodies), 3)
        self.assertTrue(all(body["cache_prompt"] is False for body in bodies))
        prompts = [body["messages"][0]["content"] for body in bodies]
        self.assertEqual(len({prompt.split()[0] for prompt in prompts}), 3)
        self.assertTrue(all(len(prompt.split()) + 1 == 8 for prompt in prompts))
        directory = next((self.root / "runs").iterdir())
        manifest = json.loads((directory / "manifest.json").read_text())
        self.assertEqual(manifest["prompt_cache"], "disabled")
        self.assertEqual(manifest["capabilities"]["disable_prompt_cache"], "supported")
        self.assertEqual(json.loads((directory / "results.json").read_text())[0]["settings"]["engine_options"]["prompt_cache"], "disabled")

    def test_generic_cache_policy_does_not_send_llamacpp_extension(self):
        run = self.execute()
        self.assertEqual(json.loads((run.directory / "manifest.json").read_text())["prompt_cache"], "distinct_prompts")
        self.assertTrue(all("cache_prompt" not in body for route, body in self.calls if route == "/v1/chat/completions"))


class MemorySpeedEndpointTests(SpeedEndpointCases, unittest.TestCase):
    def setUp(self):
        self.fixtures()
        self.base_url = "http://example.com"
        transport = patch("modellab.engines.openai.build_opener", return_value=self)
        transport.start()
        self.addCleanup(transport.stop)

    def open(self, request, timeout):
        body = json.loads(request.data) if request.data is not None else None
        status, content_type, payload = self.reply(urlsplit(request.full_url).path, body)
        if status != 200:
            raise HTTPError(request.full_url, status, "synthetic error", {}, MemoryResponse(payload, status, content_type))
        return MemoryResponse(payload, status, content_type)

    def test_invalid_cli_and_missing_endpoint_do_not_write_results(self):
        for extra in (["--repeats", "0"], ["--contexts", "0"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as caught:
                main(["run", "speed", "--model", "synthetic-model", "--model-context-limit", "12",
                      "--base-url", "http://example.com", "--runs-dir", str(self.root), *extra])
            self.assertEqual(caught.exception.code, 2)
        with patch.dict(os.environ, {"OPENAI_BASE_URL": "http://example.com", "OPENAI_API_KEY": "synthetic-global"}, clear=True):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as caught:
                main(["run", "speed", "--model", "synthetic-model", "--model-context-limit", "12",
                      "--runs-dir", str(self.root)])
            self.assertEqual(caught.exception.code, 2)
        self.assertEqual(list(self.root.iterdir()), [])


class HttpSpeedEndpointTests(SpeedEndpointCases, unittest.TestCase):
    def setUp(self):
        self.fixtures()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(self):
                self.respond(None)

            def do_POST(self):
                self.respond(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))

            def respond(self, body):
                status, content_type, payload = owner.reply(self.path, body)
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        try:
            self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        except PermissionError:
            self.skipTest("loopback sockets prohibited; in-memory speed transport tests still run")
        self.thread = Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop_server)
        self.base_url = f"http://{self.server.server_address[0]}:{self.server.server_address[1]}"

    def stop_server(self):
        self.server.shutdown()
        self.thread.join(timeout=2)
        self.server.server_close()


if __name__ == "__main__":
    unittest.main()
