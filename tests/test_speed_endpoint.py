"""Speed CLI/transport checks with synthetic in-memory and loopback endpoints."""

from contextlib import redirect_stderr, redirect_stdout
import csv
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from itertools import takewhile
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


class SharedPrefixCache:
    """The mock server caches any shared token prefix and ignores cache_prompt."""

    def __init__(self) -> None:
        self.prompts: list[list[str]] = []
        self.reused: list[int] = []

    def process(self, tokens: list[str], total: int) -> int:
        reused = max((sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(tokens, previous)))
                      for previous in self.prompts), default=0)
        self.prompts.append(tokens)
        self.reused.append(reused)
        return max(0, total - reused)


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
        self.stream_counts = True
        self.timings = True
        self.prompt_count = lambda words: words + 1
        self.processed_prompt_count = lambda text, size: size
        self.prefill_milliseconds = lambda: 2000
        self.engine_style = "openai"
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
            text = body["messages"][0]["content"]
            size = self.prompt_count(len(text.split()))
            metadata = {}
            if self.usage and (self.stream_counts or not body["stream"]):
                metadata["usage"] = {"prompt_tokens": size, "completion_tokens": 4, "total_tokens": size + 4}
            if self.timings and (self.stream_counts or not body["stream"]):
                metadata["timings"] = {"prompt_n": self.processed_prompt_count(text, size),
                                       "prompt_ms": self.prefill_milliseconds(),
                                       "predicted_n": 4, "predicted_ms": 1000}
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
        client = SpeedEndpoint(self.base_url, "", seed=self.config.seed, engine_style=self.engine_style,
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
        self.assertTrue(all(cell.settings.engine_options["input_length_verification"] == "tokenizer" for cell in run.results))
        self.assertTrue(all(cell.settings.engine_options["calibration_requests"] == "0" for cell in run.results))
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
        self.assertEqual(cell.status, ResultStatus.PARTIAL)
        self.assertEqual(cell.reason_code, "input_length_unreached")
        self.assertEqual(cell.settings.engine_options["input_length_verification"], "unverified")
        self.assertNotIn("calibration_input_tokens", cell.settings.engine_options)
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
        self.assertEqual(cell.settings.engine_options["input_length_verification"], "unverified")
        self.assertEqual(cell.settings.engine_options["calibration_requests"], "0")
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

    def test_rescaled_prompts_keep_unique_leading_nonces_on_a_caching_server(self):
        self.engine_style = "llamacpp"
        self.tokenizer_available = self.template_available = False
        self.prompt_count = lambda words: words * 7 // 8 + 2
        cache = SharedPrefixCache()
        self.processed_prompt_count = lambda text, size: cache.process(text.split(), size)
        run = self.execute(replace(self.config, contexts=(16384,), warmups=3))
        cell, = run.results
        self.assertEqual(cell.status, ResultStatus.COMPLETE)
        self.assertEqual(cell.settings.engine_options["calibration_requests"], "2")
        self.assertEqual(cell.settings.engine_options["warmup_attempts"], "3")
        self.assertEqual(cache.reused, [0] * 5)
        requests = [body for route, body in self.calls if route == "/v1/chat/completions"]
        self.assertTrue(all(body["cache_prompt"] is False for body in requests))
        texts = [body["messages"][0]["content"] for body in requests]
        self.assertTrue(all(len(text.split(" ", 1)[0]) == 8 for text in texts))
        self.assertEqual(len({text[:4] for text in texts}), 5)
        self.assertNotEqual(len(cache.prompts[0]), len(cache.prompts[1]))
        self.assertEqual(cell.metrics["prefill_tokens"].value, cell.metrics["input_tokens"].value)

    def test_cache_hit_is_rejected_even_when_usage_reports_the_full_prompt(self):
        self.engine_style = "llamacpp"
        self.tokenizer_available = self.template_available = False
        self.prompt_count = lambda words: words
        self.prefill_milliseconds = lambda: 1 if self.generations == 2 else 2000
        cache = SharedPrefixCache()

        def processed_count(text: str, size: int) -> int:
            tokens = text.split()
            if self.generations <= 2:
                # Simulate a server-level collision between calibration and one repeat.
                tokens[:512] = ["shared"] * 512
            return cache.process(tokens, size)

        self.processed_prompt_count = processed_count
        run = self.execute(replace(self.config, contexts=(1024,)))
        cell, = run.results
        options = cell.settings.engine_options
        self.assertEqual(cache.reused, [0, 512, 0])
        self.assertEqual(cell.status, ResultStatus.PARTIAL)
        self.assertEqual(cell.reason_code, "prefix_cache_reuse_detected")
        self.assertEqual(cell.sample_count, 1)
        self.assertEqual(json.loads(options["error_counts"]), {"prefix_cache_reuse_detected": 1})
        self.assertEqual(options["input_length_verification"], "server_count_calibrated")
        self.assertEqual(options["min_rejected_processed_tokens"], "512")
        self.assertEqual(cell.metrics["prefill_tokens"].value, 1024)
        self.assertEqual(cell.metrics["prefill_ns"].value, 2_000_000_000)
        self.assertEqual(cell.metrics["prefill_tokens_per_second"].value, 512)
        self.assertEqual(cell.metrics["end_to_end_ns_samples"].value, 1)
        with redirect_stdout(StringIO()):
            self.assertEqual(main(["report", "--runs-dir", str(self.root)]), 0)
        markdown = (run.directory / "report.md").read_text()
        self.assertIn("| 1024 | 1024 | 1024 | 512 | uncontrolled | partial | 1 |", markdown)
        self.assertIn("prefix_cache_reuse_detected", markdown)
        with (self.root / "results.csv").open(newline="", encoding="utf-8") as handle:
            row, = csv.DictReader(handle)
        self.assertEqual([row[key] for key in ("input_tokens_requested", "calibration_input_tokens", "prefill_tokens",
                                               "min_rejected_processed_tokens")], ["1024", "1024", "1024", "512"])

    def test_verified_input_accepts_exactly_98_percent_and_rejects_smaller_counts(self):
        self.usage = False
        self.processed_prompt_count = lambda text, size: 980 if self.generations == 1 else 979
        run = self.execute(replace(self.config, contexts=(1000,), warmups=0))
        cell, = run.results
        self.assertEqual(cell.settings.engine_options["input_length_verification"], "tokenizer")
        self.assertEqual(cell.sample_count, 1)
        self.assertEqual(cell.status, ResultStatus.PARTIAL)
        self.assertEqual(cell.reason_code, "prefix_cache_reuse_detected")
        self.assertEqual(cell.metrics["prefill_tokens"].value, 980)
        self.assertEqual(cell.settings.engine_options["min_rejected_processed_tokens"], "979")

    def test_cell_is_partial_when_every_measured_sample_is_rejected(self):
        self.processed_prompt_count = lambda text, size: 0
        run = self.execute(replace(self.config, contexts=(1000,), warmups=0))
        cell, = run.results
        self.assertEqual(cell.status, ResultStatus.PARTIAL)
        self.assertEqual(cell.reason_code, "prefix_cache_reuse_detected")
        self.assertEqual(cell.sample_count, 0)
        self.assertIsNone(cell.metrics["prefill_tokens"].value)
        self.assertEqual(cell.metrics["prefill_tokens_samples"].value, 0)
        self.assertEqual(cell.settings.engine_options["min_rejected_processed_tokens"], "0")

    def test_long_context_calibrates_in_three_warmups_without_polluting_measurements(self):
        self.tokenizer_available = self.template_available = False
        self.prompt_count = lambda words: words * 3 // 4 + 14400
        self.prefill_milliseconds = lambda: 1 if self.generations <= 3 else 2000
        target = 260000
        run = self.execute(replace(self.config, contexts=(target,), model_context_limit=262144))
        cell, = run.results
        self.assertEqual(cell.status, ResultStatus.COMPLETE)
        self.assertEqual(cell.settings.engine_options["input_length_verification"], "server_count_calibrated")
        self.assertEqual(cell.settings.engine_options["calibration_requests"], "3")
        self.assertEqual(cell.settings.engine_options["warmup_attempts"], "3")
        self.assertEqual(cell.settings.engine_options["measured_attempts"], "2")
        self.assertEqual(cell.sample_count, 2)
        bodies = [body for route, body in self.calls if route == "/v1/chat/completions"]
        self.assertEqual([body["stream"] for body in bodies], [False, False, False, True, True])
        prompts = [body["messages"][0]["content"] for body in bodies]
        counts = [self.prompt_count(len(prompt.split())) for prompt in prompts]
        self.assertEqual(len({prompt.split(" ", 1)[0] for prompt in prompts}), 5)
        self.assertEqual(counts[0], 209400)
        self.assertGreater(abs(counts[1] - target) * 200, target)
        self.assertTrue(all(abs(count - target) * 200 <= target for count in counts[2:]))
        self.assertTrue(all(count + self.config.output_tokens <= 262144 for count in counts))
        self.assertEqual(cell.settings.engine_options["calibration_input_tokens"], str(counts[2]))
        self.assertEqual(cell.metrics["input_tokens"].value, counts[3])
        self.assertEqual(cell.metrics["input_tokens_samples"].value, 2)
        self.assertEqual(cell.metrics["prefill_ns"].value, 2_000_000_000)
        self.assertEqual(cell.metrics["prefill_tokens_per_second"].value, counts[3] / 2)
        self.assertEqual(cell.metrics["prefill_tokens_per_second"].uncertainty, 0)
        rows = [Result.from_dict(row) for row in json.loads((run.directory / "results.json").read_text())]
        self.assertEqual(rows, [cell])

    def test_non_streaming_probe_can_calibrate_when_sse_omits_counts(self):
        self.tokenizer_available = self.template_available = self.stream_counts = False
        run = self.execute(replace(self.config, contexts=(1000,)))
        cell, = run.results
        options = cell.settings.engine_options
        self.assertEqual(cell.status, ResultStatus.COMPLETE)
        self.assertEqual(options["input_length_verification"], "server_count_calibrated")
        self.assertEqual(options["calibration_input_tokens"], "1001")
        self.assertIsNone(cell.metrics["input_tokens"].value)
        self.assertEqual(cell.metrics["input_tokens_samples"].value, 0)
        self.assertEqual(cell.sample_count, 2)

    def test_missing_usage_calibrates_from_prompt_timing_and_counts_toward_warmups(self):
        self.tokenizer_available = self.template_available = self.usage = False
        self.prompt_count = lambda words: words + 30
        run = self.execute(replace(self.config, contexts=(1000,), warmups=4))
        cell, = run.results
        options = cell.settings.engine_options
        self.assertEqual(cell.status, ResultStatus.COMPLETE)
        self.assertEqual(options["input_length_verification"], "server_count_calibrated")
        self.assertEqual(options["calibration_requests"], "2")
        self.assertEqual(options["warmup_attempts"], "4")
        self.assertEqual(options["output_length_verification"], "unverified_usage_missing")
        self.assertEqual(self.generations, 6)
        self.assertEqual(cell.metrics["input_tokens"].value, 1001)
        self.assertEqual(cell.metrics["input_tokens_samples"].value, 2)

    def test_unreachable_target_keeps_achieved_input_count_and_partial_status(self):
        self.tokenizer_available = self.template_available = False
        self.prompt_count = lambda words: min(words, 800)
        run = self.execute(replace(self.config, contexts=(1000,), warmups=0))
        cell, = run.results
        options = cell.settings.engine_options
        self.assertEqual(run.status, "partial")
        self.assertEqual(cell.status, ResultStatus.PARTIAL)
        self.assertEqual(cell.reason_code, "input_length_unreached")
        self.assertEqual(options["input_length_verification"], "unverified")
        self.assertEqual(options["calibration_requests"], "3")
        self.assertEqual(options["calibration_input_tokens"], "800")
        self.assertEqual(options["warmup_attempts"], "3")
        self.assertEqual(options["measured_attempts"], "2")
        self.assertEqual(cell.metrics["input_tokens"].value, 800)
        self.assertEqual(cell.metrics["input_tokens_samples"].value, 2)
        self.assertEqual(self.generations, 5)

    def test_template_overflow_during_calibration_prevents_measured_requests(self):
        self.tokenizer_available = self.template_available = False
        output = StringIO()
        with redirect_stdout(output):
            code = main(["run", "speed", "--base-url", self.base_url, "--api-key", "", "--model", "synthetic-model",
                         "--model-context-limit", "1004", "--contexts", "1000", "--output-tokens", "4", "--warmups", "0",
                         "--mtp", "uncontrolled", "--runs-dir", str(self.root)])
        self.assertEqual(code, 3)
        directory, = self.root.iterdir()
        cell, = [Result.from_dict(row) for row in json.loads((directory / "results.json").read_text())]
        self.assertEqual(cell.status, ResultStatus.UNSUPPORTED)
        self.assertEqual(cell.reason_code, "context_exceeds_limit_with_template")
        self.assertEqual(self.generations, 1)
        options = cell.settings.engine_options
        self.assertEqual(options["calibration_input_tokens"], "1001")
        self.assertEqual(options["warmup_attempts"], "1")
        self.assertEqual(options["measured_attempts"], "0")
        self.assertEqual(cell.sample_count, 0)
        self.assertTrue(all(metric.value is None for metric in cell.metrics.values()))
        self.assertIn("calibration input tokens=1001", output.getvalue())

    def test_measured_input_drift_downgrades_successful_calibration(self):
        self.tokenizer_available = self.template_available = False
        self.prompt_count = lambda words: words if self.generations == 1 else words - 6
        run = self.execute(replace(self.config, contexts=(1000,), repeats=1))
        cell, = run.results
        options = cell.settings.engine_options
        self.assertEqual(cell.reason_code, "input_length_unreached")
        self.assertEqual(options["calibration_input_tokens"], "1000")
        self.assertEqual(options["input_length_verification"], "unverified")
        self.assertEqual(cell.metrics["input_tokens"].value, 994)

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
