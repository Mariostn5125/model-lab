"""CLI and shared-journal checks for coding and blind writing."""

from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

from modellab import privacy
from modellab.cli import main
from modellab.domain import Result, ResultStatus
from modellab.runner import report_attempts
from modellab.runner import _atomic_json
from modellab.sandbox import Bubblewrap, Execution, ExecutionStatus
from modellab.suites import writing
from tests.test_engines import MemoryResponse

ROOT = Path(__file__).resolve().parents[1]
MODEL = "synthetic-candidate-alias-canary"
JUDGE = "synthetic-judge-alias-canary"
BASELINE = "synthetic-baseline-alias-canary"
PUBLIC_URL = "http://example.com/synthetic-candidate"
LOCAL_URL = "http://127.0.0.1/synthetic-candidate"
JUDGE_URL = "http://127.0.0.1/synthetic-judge"
BASELINE_URL = "http://127.0.0.1/synthetic-baseline"
CANARY = "synthetic-case-prompt-canary"
RESPONSE = "synthetic-response-canary"


class TaskCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.area = Path(self.enterContext(TemporaryDirectory(dir=ROOT)))
        self.runs = self.area / "runs"
        self.scratch = self.area / "scratch"
        self.calls = []
        self.reply_count = Counter()
        self.scratch_observed = False
        self.mode = "writing"
        self.enterContext(patch("modellab.engines.openai.build_opener", return_value=self))

    def open(self, request, timeout):
        path = urlsplit(request.full_url).path
        body = json.loads(request.data) if request.data else None
        self.calls.append((path, body, request.get_header("Authorization")))
        if body is None:
            value = {"data": [{"id": name} for name in (MODEL, JUDGE, BASELINE)]}
        else:
            self.reply_count[body["model"]] += 1
            if self.scratch.exists():
                self.scratch_observed = bool(list(self.scratch.iterdir()))
            messages = body["messages"]
            if self.mode == "coding":
                response = f"def synthetic_solution(value):\n    return {RESPONSE!r}"
            elif messages[0]["content"] == writing.JUDGE_PROMPT:
                pair = json.loads(messages[1]["content"])
                self.assertEqual(set(pair), {"task", "A", "B"})
                response = '{"verdict":"tie"}'
            else:
                response = f"{RESPONSE} {self.reply_count[body['model']]}"
            value = {"choices": [{"message": {"content": response}, "finish_reason": "stop"}]}
        return MemoryResponse(json.dumps(value).encode(), 200, "application/json")

    def args(self, suite: str, *options: str, url: str = PUBLIC_URL) -> list[str]:
        return ["run", suite, "--model", MODEL, "--base-url", url, "--runs-dir", str(self.runs), *options]

    def run_cli(self, args: list[str], code: int) -> tuple[dict, Result, str]:
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(main(args), code)
        attempt = output.getvalue().split()[0].rstrip(":")
        manifest = json.loads((self.runs / attempt / "manifest.json").read_text())
        result, = json.loads((self.runs / attempt / "results.json").read_text())
        self.assertEqual(manifest["attempt_id"], attempt)
        self.assertEqual(result["run_id"], attempt)
        for file in (self.runs / attempt).iterdir():
            data = file.read_text()
            for value in (MODEL, JUDGE, BASELINE, PUBLIC_URL, LOCAL_URL, JUDGE_URL, BASELINE_URL, CANARY, RESPONSE,
                          "synthetic-case-id-canary", str(self.scratch)):
                self.assertNotIn(value, data)
        return manifest, Result.from_dict(result), output.getvalue()

    def private_case(self, suite: str) -> Path:
        # Model both sides of the checkout boundary without accessing external test data.
        checkout = self.area / "checkout"
        checkout.mkdir()
        self.runs = checkout / "runs"
        self.enterContext(patch.object(privacy, "WORKSPACE", checkout))
        case = self.area / "private-case.json"
        row = {"id": "synthetic-case-id-canary", "prompt": CANARY}
        if suite == "coding":
            row.update(function="synthetic_solution", tests=[{"args": [1], "expected": RESPONSE}])
        case.write_text(json.dumps({"schema_version": 1, "suite": suite, "cases": [row]}))
        return case

    def test_coding_unsupported_has_journal_and_no_model_requests(self) -> None:
        with patch.object(Bubblewrap, "probe", return_value=None):
            manifest, result, output = self.run_cli(self.args("coding"), 3)
        self.assertEqual(manifest["suite"], "coding-v1")
        self.assertEqual(manifest["settings"]["isolation_backend"], "bubblewrap")
        self.assertEqual(manifest["reason_code"], "isolation_unavailable")
        self.assertEqual(result.status, ResultStatus.UNSUPPORTED)
        self.assertTrue(all(metric.value is None for metric in result.metrics.values()))
        self.assertIn("isolation_unavailable", output)
        self.assertEqual(self.calls, [])

    def test_coding_private_executes_and_cleans_scratch(self) -> None:
        self.mode = "coding"
        case = self.private_case("coding")

        class Executor:
            def execute(inner, source, function, calls):
                self.assertIn(RESPONSE, source)
                self.assertEqual(function, "synthetic_solution")
                self.assertEqual(calls, ((1,),))
                return Execution(ExecutionStatus.COMPLETE, [RESPONSE])

        args = self.args("coding", "--private-cases", str(case), "--scratch-dir", str(self.scratch),
                         "--min-count", "1", url=LOCAL_URL)
        with patch.object(Bubblewrap, "probe", return_value=Executor()):
            manifest, result, _ = self.run_cli(args, 0)
        self.assertTrue(self.scratch_observed)
        self.assertEqual(list(self.scratch.iterdir()), [])
        self.assertEqual(manifest["source"], "private")
        self.assertEqual(manifest["capabilities"]["private_endpoint"], "loopback")
        self.assertEqual(result.metrics["passed_count"].value, 1)
        self.assertEqual(result.metrics["failed_count"].value, 0)

    def test_writing_defaults_self_judged_and_retries_use_the_same_lineage(self) -> None:
        args = self.args("writing")
        first, result, output = self.run_cli(args, 0)
        self.assertEqual(first["suite"], "writing-v1")
        self.assertEqual(first["settings"]["judge_mode"], "self_judged")
        self.assertEqual(first["settings"]["baseline_adapter"], "candidate_endpoint")
        self.assertEqual(result.settings.engine_options["judge_mode"], "self_judged")
        self.assertIn("self_judged", output)
        self.assertEqual(result.sample_count, 8)
        self.assertEqual(result.metrics["ties"].value, 16)
        self.assertEqual(self.reply_count, {MODEL: 32})
        second, _, _ = self.run_cli(args + ["--retry-of", first["id"]], 0)
        self.assertEqual(first["run_group_id"], second["run_group_id"])
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual(report_attempts([first, second]), (second["id"],))

        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as caught:
            main(args + ["--retry-of", first["id"], "--seed", "1"])
        self.assertEqual(caught.exception.code, 2)
        self.assertEqual(len(list(self.runs.iterdir())), 2)

    def test_writing_private_checks_every_endpoint_and_suppresses_small_groups(self) -> None:
        case = self.private_case("writing")
        args = self.args("writing", "--private-cases", str(case), "--scratch-dir", str(self.scratch), url=LOCAL_URL)
        for option in ("--judge-base-url", "--baseline-base-url"):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as caught:
                main(args + [option, PUBLIC_URL])
            self.assertEqual(caught.exception.code, 2)
        self.assertEqual(self.calls, [])
        self.assertFalse(self.runs.exists())

        with patch.dict("os.environ", MODELLAB_OPENAI_API_KEY="synthetic-environment-key"):
            manifest, result, _ = self.run_cli(args + ["--judge-base-url", JUDGE_URL, "--judge-model", JUDGE,
                                                       "--baseline-base-url", BASELINE_URL, "--baseline-model", BASELINE,
                                                       "--judge-sha256", "a" * 64, "--baseline-sha256", "b" * 64], 0)
        self.assertEqual(manifest["settings"]["judge_sha256"], "a" * 64)
        self.assertEqual(manifest["settings"]["baseline_sha256"], "b" * 64)
        self.assertEqual(result.reason_code, "group_suppressed")
        self.assertEqual(result.sample_count, 0)
        self.assertEqual(result.metrics, {})
        self.assertEqual(result.settings.engine_options["judge_mode"], "separate_judge")
        self.assertEqual(self.reply_count, {MODEL: 1, BASELINE: 1, JUDGE: 2})
        self.assertTrue(all(auth is None for _, _, auth in self.calls))
        self.assertTrue(self.scratch_observed)
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_writing_cancellation_keeps_partial_journal_and_cleans_scratch(self) -> None:
        case = self.private_case("writing")
        args = self.args("writing", "--private-cases", str(case), "--scratch-dir", str(self.scratch), url=LOCAL_URL)

        def stop_after_start(path, value):
            if path.name == "manifest.json" and value["status"] == "running":
                raise KeyboardInterrupt
            _atomic_json(path, value)

        with patch("modellab.runner._atomic_json", side_effect=stop_after_start):
            with redirect_stdout(StringIO()) as output:
                self.assertEqual(main(args), 3)
        attempt = output.getvalue().split()[0].rstrip(":")
        manifest = json.loads((self.runs / attempt / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "partial")
        self.assertEqual(manifest["reason_code"], "interrupted")
        self.assertEqual(list(self.scratch.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
