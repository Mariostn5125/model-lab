"""Sampler sweeps with synthetic fixtures and the existing mock HTTP transports."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from modellab import privacy, tune
from modellab.benchmark import CaseSpeed
from modellab.suites import rp
from tests import test_speed_endpoint as endpoint
from tests.test_rp_library import MODEL, REPLY, ROLEPLAY, ROOT, WorkspaceCases


class GridTests(unittest.TestCase):
    def test_grid_formats_and_cap_apply_before_sampling(self):
        parameters = ("temperature=0,0.2,0.4,0.6,0.8", "top_p=0.1,0.2,0.3,0.4,0.5")
        with self.assertRaisesRegex(tune.TuneError, "above --max-combos"):
            tune.read_grid(None, parameters)
        grid = tune.read_grid(None, parameters, max_combos=25)
        self.assertEqual(grid.size, 25)
        self.assertEqual(list(grid.combinations([0, 24])),
                         [(1, {"temperature": 0, "top_p": 0.1}), (25, {"temperature": 0.8, "top_p": 0.5})])
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            path = Path(folder) / "grid.json"
            path.write_text('{"presence_penalty":[-2,2],"frequency_penalty":[0],"engine_options":{"typical_p":[0.8]}}')
            expected = tune.read_grid(None, ["presence_penalty=-2,2", "frequency_penalty=0", "engine_options.typical_p=0.8"])
            self.assertEqual(tune.read_grid(path, []), expected)
            path.write_text('{"temperature":[0],"temperature":[1]}')
            with self.assertRaises(tune.TuneError):
                tune.read_grid(path, [])
            path.write_text('{"temperature":[NaN]}')
            with self.assertRaises(tune.TuneError):
                tune.read_grid(path, [])
            with self.assertRaises(tune.TuneError):
                tune.read_grid(path, ["temperature=0"])

    def test_engine_level_and_invalid_settings_are_refused(self):
        for parameter in ("context=4096", "kv_type=f16", "batch=32", "mtp=on", "engine_options.model=synthetic",
                          "engine_options.headers=synthetic", "engine_options.temperature=0.3", "top_k=1.5",
                          "max_tokens=0", "presence_penalty=-3", "frequency_penalty=3", "temperature=0,0.0",
                          "top_p=true", "min_p=", "dry_allowed_length=1.5", "reasoning_effort=synthetic"):
            with self.subTest(parameter=parameter), self.assertRaises(tune.TuneError):
                tune.read_grid(None, [parameter])
        grid = tune.read_grid(None, ["reasoning_effort=low,high", "repeat_penalty=0.9,1.1"])
        self.assertEqual(grid.size, 4)

    def test_random_search_is_repeatable_and_without_replacement(self):
        grid = tune.read_grid(None, ["temperature=0,0.25,0.5,0.75,1", "top_k=1,2,3,4"])
        first = tune.choose_indices(grid, "random", 5, 37)
        self.assertEqual(first, tune.choose_indices(grid, "random", 5, 37))
        self.assertNotEqual(first, tune.choose_indices(grid, "random", 5, 9))
        self.assertEqual(len(set(first)), 5)
        self.assertTrue(all(0 <= index < 20 for index in first))
        for mode, samples in (("random", 0), ("random", 21), ("random", None), ("grid", 2)):
            with self.assertRaises(tune.TuneError):
                tune.choose_indices(grid, mode, samples, 0)

    def test_weights_constrain_and_normalize(self):
        self.assertEqual(tune.read_weights("quality=7,speed=3"), tune.Weights(0.7, 0.3))
        self.assertEqual(tune.read_weights("quality=0,speed=1"), tune.Weights(0, 1))
        for value in ("quality=0,speed=0", "quality=-1,speed=1", "quality=1", "quality=1,speed=NaN",
                      "quality=1,speed=Infinity", "quality=1,speed=2,speed=2", "quality=1,other=2"):
            with self.subTest(value=value), self.assertRaises(tune.TuneError):
                tune.read_weights(value)


def observation(quality: float, decode: float | None = None, latency_ns: float | None = None,
                *, complete: bool = True, samples: int = 1) -> tune.Observation:
    return tune.Observation(complete, quality, None, quality,
                            CaseSpeed(decode, latency_ns, samples if decode is not None else 0,
                                      samples if latency_ns is not None else 0))


class RankTests(unittest.TestCase):
    def test_rank_combined_then_quality_then_speed(self):
        quality = tune.Trial(2, {}, (observation(0.8, 20),))
        speed = tune.Trial(1, {}, (observation(0.4, 60),))
        fastest = tune.Trial(3, {}, (observation(0, 100),))
        rows = tune.rank_trials([speed, fastest, quality], tune.Weights(0.5, 0.5))
        self.assertEqual([(row.combo, row.rank, row.combined) for row in rows], [(2, 1, 0.5), (1, 2, 0.5), (3, 3, 0.5)])
        rows = tune.rank_trials([replace(quality, repeats=(observation(0.4, 20),)), speed], tune.Weights(1, 0))
        self.assertEqual([row.combo for row in rows], [1, 2])
        rows = tune.rank_trials([speed, fastest, quality], tune.Weights(0, 1))
        self.assertEqual([row.combo for row in rows], [3, 1, 2])

    def test_repeated_score_spread_weighted_case_means_and_missing_phases(self):
        first = tune.Trial(1, {}, (observation(0.2, 20, 2_000_000), observation(0.6, 40, 2_000_000, samples=2)))
        other = tune.Trial(2, {}, (observation(0.1, latency_ns=4_000_000),))
        incomplete = tune.Trial(3, {}, (observation(1, 1000, 1_000_000, complete=False),))
        rows = tune.rank_trials([first, other, incomplete], tune.Weights(0.5, 0.5))
        winner = rows[0]
        self.assertEqual(winner.combo, 1)
        self.assertAlmostEqual(winner.combined, 0.7)
        self.assertAlmostEqual(winner.combined_spread, 0.2)
        self.assertAlmostEqual(winner.mean_decode_tps, 100 / 3)
        self.assertEqual(winner.mean_latency_ms, 2)
        self.assertEqual(rows[1].speed, 0.5)
        self.assertIsNone(rows[2].rank)
        missing = tune.Trial(4, {}, (observation(0.5),))
        self.assertIsNone(tune.rank_trials([missing], tune.Weights(0.5, 0.5))[0].rank)


class TuneTransport(WorkspaceCases):
    def reply(self, route, body):
        if route == "/v1/models":
            return endpoint_response({"data": [{"id": MODEL["served_model_id"]}]})
        self.requests.append(body)
        if self.interrupt_at == len(self.requests):
            raise KeyboardInterrupt
        is_judge = body["messages"][0]["content"] == rp.JUDGE_PROMPT
        if is_judge:
            response = json.dumps({**dict.fromkeys(privacy.RP_JUDGE_CRITERIA, 4),
                                   "reason": "synthetic-tune-judge-reason"})
        else:
            response = REPLY
        # The candidate should measure 20 tok/s. Timing including judges would
        # produce an entirely different mean.
        phase_ms = 10 if is_judge else 500
        return endpoint_response({"choices": [{"message": {"content": response}, "finish_reason": "stop"}],
                                  "timings": {"predicted_n": 10, "predicted_ms": phase_ms}})

    def get_summary(self, path: Path | None = None):
        entry, = (path or self.library_path / "history" / MODEL["id"]).glob("*.json")
        return json.loads(entry.read_text())

    def tune(self, *args, status=0):
        return self.cli("tune", "--model-id", MODEL["id"], *args, status=status)


def endpoint_response(payload):
    return 200, "application/json", json.dumps(payload).encode()


class MemoryTuneTests(TuneTransport, unittest.TestCase):
    def setUp(self):
        self.fixtures()
        self.base_url = "http://example.com"
        self.interrupt_at = None
        self.enterContext(patch("modellab.engines.openai.build_opener", return_value=self))
        self.store.add({**MODEL, "engine": "llamacpp"})

    open = endpoint.MemorySpeedEndpointTests.open

    def test_sweep_repeats_report_and_atomic_save_best_overwrite(self):
        args = ("--set", "tools:small", "--param", "temperature=0,0.5", "--param", "presence_penalty=-1",
                "--param", "frequency_penalty=0.25", "--param", "engine_options.typical_p=0.8",
                "--param", "max_tokens=256", "--repeats", "2", "--weights", "quality=1,speed=0",
                "--save-best", "winner")
        stdout = self.tune(*args)
        self.assertIn("Decode tok/s", stdout)
        self.assertIn("Saved preset winner", stdout)
        self.assertEqual(len(self.requests), 20)
        self.assertTrue(all(request["typical_p"] == 0.8 and request["presence_penalty"] == -1
                            and request["frequency_penalty"] == 0.25 and request["max_tokens"] == 256
                            for request in self.requests))
        summary = self.get_summary()
        self.assertEqual(summary["repeats"], 2)
        self.assertEqual(len(summary["combinations"]), 2)
        best = summary["combinations"][0]
        self.assertEqual(best["rank"], 1)
        self.assertEqual(best["mean_decode_tps"], 20)
        self.assertGreater(best["mean_latency_ms"], 0)
        self.assertEqual(best["combined_spread"], 0)
        root = self.checkout / "results" / summary["run_id"]
        self.assertEqual(json.loads((root / "summary.json").read_text()), summary)
        self.assertIn("Combined", (root / "report.md").read_text())
        self.assertFalse(list(root.rglob("transcripts")))
        self.assertEqual(len(list((root / "runs").iterdir())), 4)
        self.assertEqual(self.store.get(MODEL["id"]).presets["winner"]["presence_penalty"], -1)
        self.invalid("tune", "--model-id", MODEL["id"], *args)
        self.assertEqual(len(self.requests), 20)
        self.tune("--set", "tools:small", "--param", "temperature=0.3", "--save-best", "winner", "--overwrite")
        self.assertEqual(self.store.get(MODEL["id"]).presets["winner"]["temperature"], 0.3)

    def test_interruption_persists_only_completed_combinations(self):
        self.interrupt_at = 6
        self.tune("--set", "tools:small", "--param", "temperature=0,0.5", "--save-best", "winner", status=3)
        row = self.get_summary()
        self.assertEqual((row["status"], row["reason_code"], row["planned_combos"]), ("partial", "interrupted", 2))
        self.assertEqual([combination["combo"] for combination in row["combinations"]], [1])
        self.assertNotIn("winner", self.store.get(MODEL["id"]).presets)
        self.assertEqual(json.loads((self.checkout / "results" / row["run_id"] / "summary.json").read_text()), row)

    def test_private_guard_and_candidate_only_timing_with_judge(self):
        path = self.area / "private-case.json"
        case = {**ROLEPLAY["cases"][0], "id": "synthetic-private-tune-case"}
        path.write_text(json.dumps({**ROLEPLAY, "cases": [case]}))
        self.store.change_selection(MODEL["id"], "rp:small", path)
        self.store.add({**MODEL, "id": "tune-judge"})
        common = ("tune", "--model-id", MODEL["id"], "--set", "rp:small", "--param", "temperature=0.4")
        self.invalid(*common)
        self.invalid(*common, "--judge-model-id", "tune-judge")
        self.store.edit(MODEL["id"], {"base_url": "http://127.0.0.1"})
        self.invalid(*common, "--judge-model-id", "tune-judge")
        self.assertFalse(self.requests)
        self.assertFalse((self.checkout / "results").exists())
        self.store.edit("tune-judge", {"base_url": "http://127.0.0.1"})
        args = ("--set", "rp:small", "--param", "temperature=0.4", "--judge-model-id", "tune-judge")
        self.tune(*args, status=3)
        suppressed = self.get_summary()
        row, = suppressed["combinations"]
        self.assertEqual(suppressed["status"], "partial")
        self.assertTrue(all(row[key] is None for key in ("rank", "quality", "mean_decode_tps", "mean_latency_ms")))
        self.tune(*args, "--min-count", "1")
        records = [json.loads(path.read_text()) for path in (self.library_path / "history" / MODEL["id"]).glob("*.json")]
        result, = [record for record in records if record["status"] == "complete"]
        row, = result["combinations"]
        self.assertEqual(result["judge_mode"], "self_judged")
        self.assertEqual(row["mean_judge_score"], 4)
        self.assertEqual(row["mean_decode_tps"], 20)
        self.assertEqual(row["quality"], (row["base_pass_rate"] + 0.75) / 2)
        root = self.checkout / "results"
        self.assertFalse(list(root.rglob("transcripts")))
        self.assertEqual(list((self.library_path / "scratch").iterdir()), [])
        history = self.library_path / "history" / MODEL["id"]
        for output in [*root.rglob("*"), *history.glob("*.json")]:
            if output.is_file():
                raw = output.read_text()
                for canary in ("synthetic-private-tune-case", "synthetic-tune-judge-reason", REPLY,
                               str(path), MODEL["served_model_id"], "127.0.0.1"):
                    self.assertNotIn(canary, raw)


class LoopbackTuneTests(TuneTransport, unittest.TestCase):
    setUp = endpoint.HttpSpeedEndpointTests.setUp
    stop_server = endpoint.HttpSpeedEndpointTests.stop_server

    def test_single_setting_through_loopback(self):
        self.interrupt_at = None
        self.store.add({**MODEL, "base_url": self.base_url})
        self.tune("--set", "tools:small", "--param", "max_tokens=128")
        self.assertEqual(len(self.requests), 5)
        self.assertEqual(self.get_summary()["combinations"][0]["mean_decode_tps"], 20)
