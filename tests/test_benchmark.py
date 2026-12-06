"""Synthetic speed matrix and aggregate-only persistence checks."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from modellab.benchmark import SpeedConfig, TokenMeasurement, run_speed, run_speed_cell, synthetic_prompt
from modellab.domain import Result, ResultStatus
from modellab.engines import (
    Capabilities, EngineAdapter, ErrorCode, FinishReason, GenerationResponse,
    PreflightResult, Support, Timings, TokenCounts,
)
from modellab.runner import _atomic_json

ROOT = Path(__file__).resolve().parents[1]
CANARY = "synthetic-private-canary"


class FakeClock:
    def __init__(self) -> None:
        self.now = 0

    def __call__(self) -> int:
        self.now += 1_000_000_000
        return self.now


class FakeAdapter(EngineAdapter):
    capabilities = Capabilities(streaming=Support.SUPPORTED, usage_counts=Support.SUPPORTED,
                                server_phase_timings=Support.SUPPORTED, mtp_control=Support.SUPPORTED)

    def __init__(self) -> None:
        self.requests = []
        self.responses = []
        self.preflights = []

    def preflight(self, request):
        self.preflights.append(request)
        unsupported = request.unsupported_features(self.capabilities)
        return PreflightResult(self.capabilities, True, ErrorCode.UNSUPPORTED_FEATURE if unsupported else None,
                               unsupported_features=unsupported)

    def generate(self, request):
        self.requests.append(request)
        if self.responses:
            response = self.responses.pop(0)
            if isinstance(response, BaseException):
                raise response
            return response
        return sample(len(request.messages[0].content.split()), request.max_tokens)

    def close(self):
        pass


def sample(input_tokens=8, output_tokens=4, *, prefill_ns=2_000_000_000, decode_ns=1_000_000_000):
    return GenerationResponse(text=CANARY, counts=TokenCounts(input_tokens, output_tokens, input_tokens + output_tokens),
                              timings=Timings(prefill_ns=prefill_ns, decode_ns=decode_ns,
                                              prefill_tokens=input_tokens, decode_tokens=output_tokens),
                              finish_reason=FinishReason.LENGTH)


def tokens(text):
    return len(text.split())


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.adapter = FakeAdapter()
        self.config = SpeedConfig(300000, contexts=(8,), output_tokens=4, warmups=1, repeats=2)
        self.directory = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def cell(self, config=None, **kwargs):
        return run_speed_cell(self.adapter, CANARY, config or self.config, run_id="synthetic-run", input_tokens=8,
                              mtp_mode="off", tokenizer=tokens, clock=FakeClock(), **kwargs)

    def run_matrix(self, config=None, **kwargs):
        return run_speed(self.adapter, CANARY, config or self.config, runs_directory=self.root,
                         tokenizer=tokens, clock=FakeClock(), wall_clock=FakeClock(), **kwargs)

    def test_all_three_contexts_and_both_mtp_states(self):
        config = SpeedConfig(300000, output_tokens=4, warmups=1, repeats=2, seed=17)
        run = self.run_matrix(config)
        self.assertEqual(run.status, "complete")
        self.assertEqual(len(run.results), 6)
        self.assertEqual(len(self.adapter.requests), 18)
        for cell in run.results:
            input_length = int(cell.settings.engine_options["input_tokens_requested"])
            self.assertIn(input_length, (8192, 65536, 262144))
            self.assertEqual(cell.settings.context_tokens, input_length + 4)
            self.assertEqual(cell.sample_count, 2)
            self.assertEqual(cell.metrics["input_tokens"].value, input_length)
            self.assertEqual(cell.metrics["prefill_tokens_per_second"].value, input_length / 2)
            self.assertEqual(cell.metrics["decode_tokens_per_second"].value, 4)
        self.assertEqual([request.mtp_enabled for request in self.adapter.preflights], [False, True] * 3)
        self.assertTrue(all(request.max_tokens == 4 for request in self.adapter.requests))
        prompts = [request.messages[0].content for request in self.adapter.requests]
        self.assertEqual(len(set(prompts)), 18)
        self.assertEqual(len({prompt.split()[0] for prompt in prompts}), 18)
        self.assertEqual(json.loads((run.directory / "manifest.json").read_text())["prompt_cache"], "distinct_prompts")

    def test_warmups_excluded_median_spread_counts_and_fake_clock(self):
        self.adapter.responses = [sample(prefill_ns=1), sample(prefill_ns=2_000_000_000), sample(prefill_ns=4_000_000_000)]
        cell = self.cell()
        self.assertEqual(cell.sample_count, 2)
        self.assertEqual(cell.metrics["prefill_tokens_per_second"].value, 3)
        self.assertEqual(cell.metrics["prefill_tokens_per_second"].uncertainty, 2)
        self.assertEqual(cell.metrics["prefill_tokens_per_second_samples"].value, 2)
        self.assertEqual(cell.metrics["end_to_end_ns"].value, 1_000_000_000)
        self.assertEqual(cell.metrics["end_to_end_output_tokens_per_second"].value, 4)
        self.assertEqual(cell.settings.engine_options["failure_count"], "0")

    def test_missing_phase_and_usage_never_inferred_from_text(self):
        self.adapter.responses = [GenerationResponse(text="synthetic words", timings=Timings(time_to_first_output_ns=5))] * 3
        cell = self.cell()
        self.assertEqual(cell.status, ResultStatus.COMPLETE)
        for name in ("prefill_tokens_per_second", "decode_tokens_per_second", "input_tokens", "output_tokens",
                     "end_to_end_output_tokens_per_second"):
            self.assertIsNone(cell.metrics[name].value)
            self.assertEqual(cell.metrics[name + "_samples"].value, 0)
        self.assertEqual(cell.metrics["time_to_first_output_ns"].value, 5)
        self.assertEqual(cell.settings.engine_options["output_length_verification"], "unverified_usage_missing")

    def test_mixed_metric_availability_has_its_own_sample_count(self):
        self.adapter.responses = [sample(), sample(), replace(sample(), timings=Timings())]
        cell = self.cell()
        self.assertEqual(cell.sample_count, 2)
        self.assertEqual(cell.metrics["prefill_tokens_per_second_samples"].value, 1)
        self.assertEqual(cell.metrics["end_to_end_ns_samples"].value, 2)

    def test_nanosecond_median_rounds_half_up_and_preserves_integer_units(self):
        self.adapter.responses = [replace(sample(), timings=Timings(end_to_end_ns=1)),
                                  replace(sample(), timings=Timings(end_to_end_ns=2))]
        cell = self.cell(replace(self.config, warmups=0))
        self.assertEqual(cell.metrics["end_to_end_ns"].value, 2)
        self.assertEqual(cell.metrics["end_to_end_ns"].uncertainty, 1)
        self.assertIsInstance(cell.metrics["end_to_end_ns"].value, int)

    def test_output_reserve_limit_exact_boundary_and_overflow(self):
        config = replace(self.config, model_context_limit=12, contexts=(8, 9), mtp_modes=("off",))
        run = self.run_matrix(config)
        self.assertEqual(run.results[0].status, ResultStatus.COMPLETE)
        self.assertEqual(run.results[1].status, ResultStatus.UNSUPPORTED)
        self.assertEqual(run.results[1].reason_code, "context_limit_exceeded_with_output_reserve")
        self.assertEqual(len(self.adapter.preflights), 1)
        self.assertEqual(len(self.adapter.requests), 3)
        self.assertEqual(run.status, "partial")

    def test_mtp_control_unsupported_including_off(self):
        self.adapter.capabilities = replace(self.adapter.capabilities, mtp_control=Support.UNSUPPORTED)
        run = self.run_matrix()
        self.assertEqual([cell.status for cell in run.results], [ResultStatus.UNSUPPORTED] * 2)
        self.assertEqual(self.adapter.requests, [])
        self.assertTrue(all(cell.reason_code == "unsupported_feature_mtp_control" for cell in run.results))
        self.assertTrue(all(metric.value is None for cell in run.results for metric in cell.metrics.values()))

    def test_uncontrolled_is_explicit_and_never_reported_as_off(self):
        self.adapter.capabilities = replace(self.adapter.capabilities, mtp_control=Support.UNSUPPORTED)
        run = self.run_matrix(replace(self.config, mtp_modes=("uncontrolled",)))
        self.assertEqual(run.status, "complete")
        self.assertIsNone(self.adapter.requests[0].mtp_enabled)
        self.assertEqual(run.results[0].settings.engine_options["mtp_mode"], "uncontrolled")
        self.assertEqual(run.results[0].settings.engine_options["prompt_cache"], "distinct_prompts")

    def test_every_sample_is_tokenized_separately_and_prefixes_are_deterministic(self):
        observed = []

        def verify(text):
            observed.append(text)
            return tokens(text)

        run_speed_cell(self.adapter, CANARY, self.config, run_id="synthetic-run", input_tokens=8,
                       mtp_mode="off", tokenizer=verify, clock=FakeClock())
        sent = [request.messages[0].content for request in self.adapter.requests]
        self.assertEqual(observed, sent)
        self.assertEqual(len(set(sent)), 3)
        self.assertEqual(len({value.split()[0] for value in sent}), 3)
        self.assertTrue(all(tokens(value) == 8 for value in sent))
        self.assertEqual(sent, [synthetic_prompt(8, self.config.seed, tokens, sample_index=i, run_id="synthetic-run").text
                                for i in range(3)])
        other = synthetic_prompt(8, self.config.seed, tokens, run_id="synthetic-other-run").text
        self.assertNotEqual(sent[0].split()[0], other.split()[0])

    def test_partial_failures_and_output_length_mismatch(self):
        self.adapter.responses = [sample(), sample(), GenerationResponse(error=ErrorCode.TIMEOUT)]
        cell = self.cell()
        self.assertEqual(cell.status, ResultStatus.PARTIAL)
        self.assertEqual(cell.sample_count, 1)
        self.assertEqual(cell.settings.engine_options["failure_count"], "1")
        self.assertEqual(json.loads(cell.settings.engine_options["error_counts"]), {"timeout": 1})
        self.adapter.responses = [sample(), sample(output_tokens=3), sample(output_tokens=3)]
        cell = self.cell()
        self.assertEqual(cell.status, ResultStatus.FAILED)
        self.assertEqual(cell.settings.engine_options["failure_count"], "2")
        self.assertTrue(all(metric.value is None for metric in cell.metrics.values()))

    def test_warmup_failures_do_not_count_as_measurement_failures(self):
        self.adapter.responses = [GenerationResponse(error=ErrorCode.HTTP_ERROR), sample(), sample()]
        cell = self.cell()
        self.assertEqual(cell.sample_count, 2)
        self.assertEqual(cell.settings.engine_options["failure_count"], "0")
        self.assertEqual(cell.settings.engine_options["warmup_failure_count"], "1")
        self.assertEqual(cell.status, ResultStatus.PARTIAL)

    def test_input_count_mismatch_and_zero_phase_time(self):
        self.adapter.responses = [sample(), sample(input_tokens=9), sample(prefill_ns=0)]
        cell = self.cell()
        self.assertEqual(cell.sample_count, 1)
        self.assertEqual(cell.settings.engine_options["failure_count"], "1")
        self.assertIsNone(cell.metrics["prefill_tokens_per_second"].value)
        self.assertEqual(cell.metrics["decode_tokens_per_second"].value, 4)

    def test_tokenizer_search_and_missing_geometry(self):
        prompt = synthetic_prompt(8, 10, lambda text: tokens(text) + 2)
        self.assertTrue(prompt.verified)
        self.assertEqual(tokens(prompt.text) + 2, 8)
        self.assertEqual(prompt, synthetic_prompt(8, 10, lambda text: tokens(text) + 2))
        for tokenizer, reason in ((None, "tokenizer_unavailable"), (lambda text: None, "tokenizer_unavailable"),
                                  (lambda text: TokenMeasurement(tokens(text), "content"), "content_only"),
                                  (lambda text: 100, "exact_length_not_found"), (lambda text: True, "tokenizer_invalid")):
            candidate = synthetic_prompt(8, 10, tokenizer)
            self.assertFalse(candidate.verified)
            self.assertEqual(candidate.reason, reason)

    def test_manifest_results_round_trip_and_privacy_allowlist(self):
        run = self.run_matrix()
        manifest = json.loads((run.directory / "manifest.json").read_text())
        rows = json.loads((run.directory / "results.json").read_text())
        self.assertEqual([Result.from_dict(row) for row in rows], list(run.results))
        self.assertEqual(manifest["status"], "complete")
        self.assertEqual(manifest["created_at_ns"], 1_000_000_000)
        self.assertEqual(manifest["ended_at_ns"], 2_000_000_000)
        self.assertEqual(manifest["settings"]["seed"], 0)
        self.assertEqual(sorted(path.name for path in run.directory.iterdir()), ["manifest.json", "results.json"])
        for path in run.directory.iterdir():
            text = path.read_text()
            self.assertNotIn(CANARY, text)
            self.assertNotIn("http://", text)
            self.assertNotIn(self.adapter.requests[0].messages[0].content, text)

    def test_interrupt_retains_successful_repeat_and_partial_manifest(self):
        self.adapter.responses = [sample(), sample(), KeyboardInterrupt()]
        run = self.run_matrix()
        self.assertEqual(run.status, "partial")
        self.assertEqual(run.results[0].sample_count, 1)
        self.assertEqual(run.results[0].status, ResultStatus.PARTIAL)
        self.assertEqual(json.loads((run.directory / "manifest.json").read_text())["reason_code"], "interrupted")
        self.assertEqual(len(json.loads((run.directory / "results.json").read_text())), 1)

    def test_adapter_exception_is_sanitized_and_later_cells_continue(self):
        self.adapter.responses = [sample(), RuntimeError(CANARY), sample()]
        run = self.run_matrix()
        self.assertEqual(run.status, "partial")
        self.assertEqual(len(run.results), 2)
        self.assertEqual(run.results[0].status, ResultStatus.PARTIAL)
        self.assertEqual(run.results[1].status, ResultStatus.COMPLETE)
        self.assertNotIn(CANARY, (run.directory / "results.json").read_text())

    def test_atomic_replace_failure_preserves_previous_json(self):
        path = self.root / "results.json"
        _atomic_json(path, {"status": "old"})
        with patch("modellab.runner.os.replace", side_effect=OSError("synthetic failure")):
            with self.assertRaises(OSError):
                _atomic_json(path, {"status": "new"})
        self.assertEqual(json.loads(path.read_text()), {"status": "old"})
        self.assertEqual(list(self.root.iterdir()), [path])

    def test_invalid_configuration_rejected_before_io(self):
        for settings in (dict(contexts=()), dict(contexts=(8, 8)), dict(contexts=(True,)), dict(mtp_modes=("unknown",)),
                         dict(output_tokens=0), dict(repeats=0), dict(warmups=-1), dict(seed=-1), dict(stream=1)):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                replace(self.config, **settings)

    def test_checkpoint_error_leaves_previous_aggregate_and_partial_status(self):
        from modellab import runner
        original = runner._atomic_json
        result_writes = 0

        def fail_second_checkpoint(path, value):
            nonlocal result_writes
            if path.name == "results.json":
                result_writes += 1
                if result_writes == 3:
                    raise OSError(CANARY)
            original(path, value)

        with patch("modellab.runner._atomic_json", side_effect=fail_second_checkpoint):
            run = self.run_matrix()
        stored = json.loads((run.directory / "results.json").read_text())
        self.assertEqual(stored[0]["sample_count"], 1)
        self.assertEqual(run.results[0].sample_count, 1)
        self.assertEqual(stored[0]["status"], "partial")
        manifest = json.loads((run.directory / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "partial")
        self.assertEqual(manifest["reason_code"], "runner_error")
        self.assertNotIn(CANARY, json.dumps(manifest))


if __name__ == "__main__":
    unittest.main()
