"""Golden reports, retry selection, and the aggregate-only input boundary."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from modellab import privacy, report
from modellab.cli import main

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "reports"
RECORDS = json.loads((FIXTURES / "aggregates.json").read_text())
OLD, RETRY, UNSUPPORTED, WRITING, SUPPRESSED = (record["manifest"]["id"] for record in RECORDS)
CANARY = "synthetic-report-canary"


class ReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.area = Path(self.enterContext(TemporaryDirectory(dir=ROOT)))
        self.runs = self.area / "runs"
        self.runs.mkdir()
        self.populate(RECORDS)

    def populate(self, records: list[dict]) -> None:
        # Reverse manifest insertion order so expected ordering does not depend on directory order.
        for record in reversed(records):
            directory = self.runs / record["manifest"]["id"]
            directory.mkdir(exist_ok=True)
            for filename in ("manifest", "results"):
                (directory / (filename + ".json")).write_text(json.dumps(record[filename]), encoding="utf-8")

    def cli(self, *args: str) -> str:
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(main(["report", "--runs-dir", str(self.runs), *args]), 0)
        return output.getvalue()

    def test_goldens_are_byte_stable_and_only_public_files_are_read(self) -> None:
        (self.runs / "private-replay.json").write_text(CANARY, encoding="utf-8")
        (self.runs / OLD / "samples.json").write_text(CANARY, encoding="utf-8")
        (self.runs / OLD / "report.md").write_text(CANARY, encoding="utf-8")
        unrelated = self.runs / "scratch"
        unrelated.mkdir()
        (unrelated / "manifest.json").write_text(CANARY, encoding="utf-8")
        unfinished = self.runs / ("run-" + "0" * 32)
        unfinished.mkdir()
        (unfinished / "results.json").write_text(CANARY, encoding="utf-8")
        source = {path: path.read_bytes() for path in self.runs.glob("run-*/*.json")}
        with patch("modellab.report._read_json", wraps=report._read_json) as read:
            self.assertEqual(self.cli(), "Wrote Markdown reports (5) and CSV rows (5).\n")
        self.assertEqual({call.args[0] for call in read.call_args_list},
                         {self.runs / record["manifest"]["id"] / name for record in RECORDS
                          for name in ("manifest.json", "results.json")} | {unfinished / "manifest.json"})
        table = self.runs / "results.csv"
        self.assertEqual(table.read_bytes(), (FIXTURES / "expected" / "results.csv").read_bytes())
        for record in RECORDS:
            attempt = record["manifest"]["id"]
            raw = (self.runs / attempt / "report.md").read_bytes()
            self.assertEqual(raw, (FIXTURES / "expected" / (attempt + ".md")).read_bytes())
            self.assertNotIn(CANARY.encode(), raw)
        self.assertNotIn(CANARY.encode(), table.read_bytes())
        self.assertTrue(all(path.read_bytes() == original for path, original in source.items()))

        snapshot = {path: path.read_bytes() for path in (*self.runs.glob("run-*/report.md"), table)}
        self.cli()
        self.assertTrue(all(path.read_bytes() == data for path, data in snapshot.items()))
        self.assertFalse(any(self.runs.rglob(".pending-*")))

    def test_report_and_csv_nulls_retries_and_builds_remain_distinct(self) -> None:
        self.cli()
        with (self.runs / "results.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([row["attempt_id"] for row in rows], [OLD, OLD, UNSUPPORTED, WRITING, SUPPRESSED])
        self.assertEqual([row["input_tokens_requested"] for row in rows[:2]], ["8192", "65536"])
        self.assertEqual(rows[1]["prefill_tokens_per_second"], "")
        self.assertEqual(rows[1]["prefill_tokens_per_second_spread"], "")
        self.assertEqual(rows[1]["prefill_tokens_per_second_samples"], "0")
        self.assertEqual(rows[1]["decode_tokens_per_second_samples"], "3")
        self.assertEqual(rows[0]["engine_fork_id"], "'-synthetic@abcdef1")
        self.assertNotEqual(rows[0]["model_sha256"], rows[2]["model_sha256"])
        self.assertNotEqual(rows[0]["engine_binary_sha256"], rows[2]["engine_binary_sha256"])
        self.assertEqual([row["key_cache_type"] for row in (rows[0], rows[2])], ["q8_0", "q4_0"])
        self.assertEqual(rows[2]["status"], "unsupported")
        self.assertTrue(all(rows[2][name] == "" for name in ("sample_count", "measured_attempts", "failure_count",
                                                            "prefill_tokens_per_second", "decode_tokens_per_second")))
        self.assertEqual(rows[3]["judge_mode"], "self_judged")
        self.assertEqual(rows[3]["order_bias"], "-0.5")
        self.assertEqual(rows[3]["abstentions"], "0")
        self.assertEqual(rows[-1]["reason"], "group_suppressed")
        self.assertEqual(rows[-1]["sample_count"], "")
        self.assertEqual(rows[-1]["pass_rate"], "")
        markdown = (self.runs / OLD / "report.md").read_text()
        self.assertIn("Server prefill timing or token count unavailable", markdown)
        self.assertIn("| GPU 0 | 200000000 | 10000000 | 190000000 |", markdown)
        self.assertIn("| incomplete | uncalibrated |", markdown)
        self.assertIn("The candidate model judged its own writing",
                      (self.runs / WRITING / "report.md").read_text())

    def test_fit_report_shows_storage_bytes_as_an_engine_assumption(self) -> None:
        record = deepcopy(RECORDS[0])
        fit = record["manifest"]["fit"]
        fit["assumptions"].append("engine_mmap_storage_assumed")
        fit["devices"]["storage"] = {"components_bytes": {"weights_bytes": 16450}, "budget_bytes": None,
                                     "persistent_bytes": None, "decision": None}
        self.populate([record])
        self.cli("--run", OLD)
        markdown = (self.runs / OLD / "report.md").read_text()
        self.assertIn("engine_mmap_storage_assumed", markdown)
        self.assertIn("| Remaining bytes | Stored bytes | Decision |", markdown)
        self.assertIn("| Storage | n/a | n/a | n/a | n/a | n/a | n/a | 16450 | n/a |", markdown)

    def test_run_option_limits_markdown_and_keeps_cross_run_csv(self) -> None:
        out = self.area / "rendered"
        table = self.area / "table.csv"
        self.assertEqual(self.cli("--run", RETRY, "--out", str(out), "--csv", str(table)),
                         "Wrote Markdown reports (1) and CSV rows (5).\n")
        self.assertEqual([path.name for path in out.iterdir()], [RETRY])
        self.assertEqual((out / RETRY / "report.md").read_bytes(), (FIXTURES / "expected" / (RETRY + ".md")).read_bytes())
        self.assertEqual(table.read_bytes(), (FIXTURES / "expected" / "results.csv").read_bytes())
        self.assertFalse((out / "results.csv").exists())
        self.assertFalse((self.runs / RETRY / "report.md").exists())

    def test_falls_back_to_latest_partial_and_renders_suite_metrics(self) -> None:
        directory = self.runs / OLD
        (directory / "results.json").unlink()
        reasoning = deepcopy(RECORDS[-1])
        reasoning["manifest"].update(status="partial", reason_code="incomplete_suite")
        cell = reasoning["results"][0]
        cell.update(reason_code="incomplete_suite", status="partial", sample_count=5)
        for name, value, unit in (("pass_rate", 0.6, "fraction"), ("invalid_outputs", 1, "count"),
                                  ("failure_count", 1, "count"), ("evaluated_count", 5, "count")):
            cell["metrics"][name] = {"value": value, "uncertainty": None, "unit": unit}
        self.populate([reasoning])
        self.cli()
        with (self.runs / "results.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(rows[0]["attempt_id"], RETRY)
        self.assertEqual(rows[0]["run_group_id"], OLD)
        self.assertEqual(rows[-1]["pass_rate"], "0.6")
        self.assertEqual(rows[-1]["invalid_outputs"], "1")
        self.assertEqual(rows[-1]["failure_count"], "1")
        self.assertIn("| Pass rate | 0.6 | fraction |", (self.runs / SUPPRESSED / "report.md").read_text())

    def test_markdown_table_renders_numbers_and_escapes_numeric_looking_text(self) -> None:
        writing = deepcopy(RECORDS[3])
        metrics = writing["results"][0]["metrics"]
        metrics["win_rate"]["value"] = 0.95
        metrics["order_bias"]["value"] = -0.75
        metrics["wins"]["value"] = 9_007_199_254_740_993
        self.populate([writing])
        self.cli("--run", WRITING)
        markdown = (self.runs / WRITING / "report.md").read_text()
        for line in ("| Win rate | 0.95 | fraction |", "| Order bias | -0.75 | fraction |",
                     "| Wins | 9007199254740993 | count |", "| Python version | 3&#46;12&#46;3 |"):
            self.assertIn(line, markdown)

    def test_recorded_suppression_applies_to_private_and_unclassified_sources(self) -> None:
        records = []
        sources = ("synthetic_builtin", "synthetic_file", "synthetic_generated", "private", None)
        for suffix, source in enumerate(sources, 6):
            record = deepcopy(RECORDS[-1])
            attempt = "run-" + f"{suffix:032x}"
            record["manifest"].update(id=attempt, attempt_id=attempt, run_group_id=attempt, suite="tools-v2", source=source)
            cell, = record["results"]
            cell.update(id=attempt + "-aggregate", run_id=attempt, case_group_id="tools-aggregate", sample_count=2)
            cell["metrics"] = {
                "pass_rate": {"unit": "fraction", "value": 0.5, "uncertainty": None},
                "tools_parallel_evaluated_count": {"unit": "count", "value": 2, "uncertainty": None},
                "tools_parallel_passed_count": {"unit": "count", "value": 1, "uncertainty": None},
                "tools_parallel_invalid_outputs": {"unit": "count", "value": 0, "uncertainty": None},
                "tools_parallel_pass_rate": {"unit": "fraction", "value": 0.5, "uncertainty": None},
            }
            records.append(record)
        self.populate(records)
        self.cli()
        with (self.runs / "results.csv").open(newline="", encoding="utf-8") as handle:
            rows = {row["attempt_id"]: row for row in csv.DictReader(handle)}
        for source, record in zip(sources, records, strict=True):
            with self.subTest(source=source):
                attempt = record["manifest"]["id"]
                markdown = (self.runs / attempt / "report.md").read_text()
                row = rows[attempt]
                if source in ("private", None):
                    self.assertIn("The privacy threshold suppressed this group.", markdown)
                    self.assertNotIn("### Tool categories", markdown)
                    self.assertEqual(row["reason"], "group_suppressed")
                    self.assertEqual([row[key] for key in ("sample_count", "pass_rate", *privacy.TOOL_CATEGORY_UNITS)],
                                     [""] * (2 + len(privacy.TOOL_CATEGORY_UNITS)))
                else:
                    self.assertIn("| Parallel | 2 | 1 | 0 | 0.5 |", markdown)
                    self.assertNotIn("suppressed this group", markdown)
                    self.assertEqual([row[key] for key in ("reason", "sample_count", "pass_rate", "tools_parallel_pass_rate")],
                                     ["", "2", "0.5", "0.5"])

    def test_unknown_text_in_known_fields_and_suppressed_data_do_not_leak(self) -> None:
        records = deepcopy(RECORDS)
        manifest = records[-1]["manifest"]
        manifest.update(profile_id=CANARY, prompt_cache=CANARY)
        manifest["engine"].update(family=CANARY, version=CANARY)
        cell = records[-1]["results"][0]
        cell.update(sample_count=99, fit={"assumptions": [CANARY]})
        cell["settings"]["engine_options"].update(failure_count="99", error_counts='{"timeout": 99}')
        cell["metrics"]["case_count"] = {"unit": "count", "value": 99, "uncertainty": None}
        records[1]["results"][0]["reason_code"] = CANARY
        self.populate(records)
        self.cli()
        suppressed = (self.runs / SUPPRESSED / "report.md").read_text()
        self.assertIn("The privacy threshold suppressed this group.", suppressed)
        self.assertNotIn("| 99 |", suppressed)
        self.assertNotIn(CANARY, suppressed)
        self.assertNotIn(CANARY, (self.runs / RETRY / "report.md").read_text())
        self.assertNotIn(CANARY, (self.runs / "results.csv").read_text())

    def test_distinct_judges_and_failure_diagnostics(self) -> None:
        separate = deepcopy(RECORDS[3])
        attempt = "run-" + "6" * 32
        separate["manifest"].update(id=attempt, attempt_id=attempt, run_group_id=attempt)
        separate["manifest"]["settings"]["judge_mode"] = "separate_judge"
        separate["results"][0].update(run_id=attempt, id=attempt + "-aggregate")
        separate["results"][0]["settings"]["engine_options"]["judge_mode"] = "separate_judge"
        partial = deepcopy(RECORDS[1])
        partial["results"][0]["settings"]["engine_options"].update(
            failure_count="2", warmup_failure_count="1", error_counts=json.dumps({"timeout": 2, CANARY: 1}),
        )
        self.populate([separate, partial])
        self.cli()
        with (self.runs / "results.csv").open(newline="", encoding="utf-8") as handle:
            writing_rows = {row["attempt_id"]: row for row in csv.DictReader(handle) if row["suite"] == "writing-v1"}
        self.assertEqual({key: row["judge_mode"] for key, row in writing_rows.items()},
                         {WRITING: "self_judged", attempt: "separate_judge"})
        markdown = (self.runs / RETRY / "report.md").read_text()
        self.assertIn("| partial | measurement_in_progress | 2 | 1 | timeout &#40;2&#41; |", markdown)
        self.assertNotIn(CANARY, markdown)

    def test_refuses_linked_inputs_and_conflicting_outputs(self) -> None:
        csv = self.runs / OLD / "manifest.json"
        original = csv.read_bytes()
        with redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit) as caught:
            self.cli("--csv", str(csv))
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("conflicts", error.getvalue())
        self.assertEqual(csv.read_bytes(), original)
        self.assertFalse((self.runs / OLD / "report.md").exists())

        # Emulate an external private scratch area without leaving the checkout.
        with patch.object(privacy, "WORKSPACE", self.runs):
            outside = self.area / "private-scratch.json"
            outside.write_text(CANARY, encoding="utf-8")
            alias = self.runs / ("run-" + "a" * 32)
            alias.symlink_to(self.area, target_is_directory=True)
            self.cli()
            self.assertFalse((self.area / "report.md").exists())
            result = self.runs / OLD / "results.json"
            result.unlink()
            result.symlink_to(outside)
            with redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit) as caught:
                self.cli()
            self.assertEqual(caught.exception.code, 2)
            self.assertIn("Unable to read stored aggregates", error.getvalue())
            self.assertNotIn(str(outside), error.getvalue())
            self.assertNotIn(CANARY, error.getvalue())

    def test_rejects_bad_attempt_ids_and_mismatched_results(self) -> None:
        with redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit) as caught:
            self.cli("--run", "../" + CANARY)
        self.assertEqual(caught.exception.code, 2)
        self.assertNotIn(CANARY, error.getvalue())
        bad = deepcopy(RECORDS[-1])
        bad["results"][0]["run_id"] = OLD
        self.populate([bad])
        with redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit) as caught:
            self.cli()
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("Invalid aggregate record", error.getvalue())
        self.assertFalse((self.runs / "results.csv").exists())

    def test_failed_replace_preserves_previous_report(self) -> None:
        target = self.runs / OLD / "report.md"
        target.write_text("Old synthetic report.\n", encoding="utf-8")
        with patch("modellab.report.os.replace", side_effect=OSError("synthetic write failure")):
            with self.assertRaisesRegex(report.ReportError, "Unable to write"):
                report.write_reports(self.runs)
        self.assertEqual(target.read_text(), "Old synthetic report.\n")
        self.assertFalse(any(self.runs.rglob(".pending-*")))


if __name__ == "__main__":
    unittest.main()
