"""Mutation tests for the CLI and the private/report filesystem boundaries."""

from contextlib import ExitStack, chdir, redirect_stderr, redirect_stdout
from copy import deepcopy
import csv
from io import StringIO
import json
from pathlib import Path
from random import Random
import shutil
import tempfile
from unittest.mock import patch
from urllib.parse import urlsplit

from modellab import privacy, report
from modellab.cli import main
from modellab.engines import OpenAIAdapter
from modellab.suites import run_suite
from modellab.suites.schema import CaseError
from tests.fuzz.support import CANARY, FuzzTest, iterations
from tests.test_engines import MemoryResponse, completion
from tests.test_metadata_gguf import dense_file
from tests.test_report import RECORDS

ROOT = Path(__file__).resolve().parents[2]
LOCAL_URL = "http://127.0.0.1"


def run_cli(argv):
    stdout, stderr = StringIO(), StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        try:
            code = main(argv)
        except SystemExit as error:
            code = error.code
    return code, stdout.getvalue(), stderr.getvalue()


class BoundaryFuzz(FuzzTest):
    def setUp(self):
        self.area = Path(self.enterContext(tempfile.TemporaryDirectory(dir=ROOT)))
        self.workspace = self.area / "checkout"
        self.workspace.mkdir()
        self.enterContext(patch.object(privacy, "WORKSPACE", self.workspace))

    def test_seeded_argv_for_every_command_without_live_services(self):
        profile = self.workspace / "hardware.toml"
        profile.write_bytes((ROOT / "tests" / "fixtures" / "hardware.toml").read_bytes())
        gguf = self.workspace / "synthetic.gguf"
        gguf.write_bytes(dense_file().data)
        runs = self.workspace / "runs"
        for name in ("tools", "reasoning", "writing", "coding"):
            document = json.loads((ROOT / "suites" / "data" / f"{name}.json").read_text())
            document["cases"] = document["cases"][:1]
            path = self.workspace / "suites" / "data" / f"{name}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(document))
        shared = ["--model", "synthetic-model", "--base-url", LOCAL_URL, "--runs-dir", str(runs)]
        examples = {
            ("fit",): ["--profile", str(profile), "--gguf", str(gguf), "--context", "8", "--json"],
            ("scout",): ["--profile", str(profile), "--offline"],
            ("golden", "extract"): ["--header", str(gguf), "--file-bytes", str(gguf.stat().st_size), "--fixture-id",
                                    "synthetic-gguf", "--revision", "a" * 40, "--artifact-sha256", "b" * 64,
                                    "--out", str(self.workspace / "golden.json")],
            ("run", "speed"): [*shared, "--model-context-limit", "32", "--contexts", "8", "--mtp", "uncontrolled",
                               "--repeats", "1", "--warmups", "0", "--non-streaming"],
            **{("run", name): shared for name in ("tools", "reasoning", "writing", "coding")},
            ("report",): ["--runs-dir", str(runs), "--out", str(self.workspace / "reports")],
        }
        missing = str(self.workspace / "synthetic-missing")
        options = [token for args in examples.values() for token in args if token.startswith("--")]
        mutations = ["--", "--help", "--synthetic-unknown", "", "é", "nan", "-1", "0", "99999999999999999999", missing,
                     "--timeout", "--seed", "--engine", "openai", "llamacpp", *options]
        random = Random(48593)

        class HttpResponse(MemoryResponse):
            def getcode(self):
                return self.status

        def open_in_memory(request, **_kwargs):
            route = urlsplit(request.full_url).path
            if route.endswith("/v1/models"):
                return HttpResponse(b'{"data":[{"id":"synthetic-model"}]}', 200, "application/json")
            if route.endswith("/api/models"):
                return HttpResponse(b"[]", 200, "application/json")
            if route.endswith("/chat/completions"):
                return HttpResponse(json.dumps(completion()).encode(), 200, "application/json")
            raise OSError("synthetic transport unavailable")

        with ExitStack() as stack:
            stack.enter_context(chdir(self.workspace))
            stack.enter_context(patch.dict("os.environ", {"XDG_CACHE_HOME": str(self.area / "cache")}, clear=True))
            for module in ("modellab.engines.openai", "modellab.cache"):
                stack.enter_context(patch(module + ".build_opener")).return_value.open.side_effect = open_in_memory
            stack.enter_context(patch("modellab.runner._source_identity", return_value=(None, None)))
            stack.enter_context(patch("modellab.sandbox.Bubblewrap.probe", return_value=None))
            for command, args in examples.items():
                with self.case(command=command, sample="baseline"):
                    code, out, err = run_cli([*command, *args])
                    self.assertIn(code, (0, 1, 2, 3))
                    self.assertNotIn("Traceback", out + err)
                retained = set(runs.iterdir()) if runs.is_dir() else set()
                for index in range(iterations()):
                    mutated = list(args)
                    slot = random.randrange(len(mutated))
                    modified = random.choice(mutations)
                    choice = random.randrange(3)
                    if choice == 0:
                        del mutated[slot]
                    elif choice == 1:
                        mutated[slot] = modified
                    else:
                        mutated.insert(slot, modified)
                    with self.case(command=command, sample=index):
                        code, out, err = run_cli([*command, *mutated])
                        self.assertIn(code, (0, 1, 2, 3))
                        self.assertNotIn("Traceback", out + err)
                    if command[0] == "run" and runs.is_dir():
                        for generated in set(runs.iterdir()) - retained:
                            if privacy.ATTEMPT_ID.fullmatch(generated.name):
                                shutil.rmtree(generated)

    def test_fit_cli_reports_invalid_nested_toml_without_a_traceback(self):
        profile = self.workspace / "nested.toml"
        profile.write_text("extra = " + "[" * 1500 + "0" + "]" * 1500)
        with self.case(command="fit"):
            code, out, err = run_cli(["fit", "--profile", str(profile), "--context", "8",
                                      "--gguf", str(self.workspace / "synthetic.gguf")])
        self.assertEqual(code, 2)
        self.assertNotIn("Traceback", out + err)

    def test_path_resolution_with_loops_traversal_and_long_names(self):
        inside = self.workspace / "inside"
        outside = self.area / "outside"
        inside.mkdir()
        outside.mkdir()
        internal_file = inside / "internal.json"
        external_file = outside / "external.json"
        internal_file.write_text("{}")
        external_file.write_text("{}")
        (outside / "linked").symlink_to(inside, target_is_directory=True)
        (inside / "linked").symlink_to(outside, target_is_directory=True)
        (outside / "loop-a").symlink_to(outside / "loop-b")
        (outside / "loop-b").symlink_to(outside / "loop-a")
        self.assertEqual(privacy.case_path(outside / ".." / "outside" / "external.json", private=True), external_file)
        self.assertEqual(privacy.scratch_path(outside / ".." / "outside" / "scratch"), outside / "scratch")
        for index, path in enumerate((internal_file, outside / "linked" / "internal.json",
                                      inside / "linked" / "external.json", outside / "loop-a",
                                      outside / ("a" * 1024))):
            with self.case(path_index=index), self.assertRaises((ValueError, OSError)):
                privacy.case_path(path, private=True)
        for index, path in enumerate((inside, outside / "linked", outside / "loop-a")):
            with self.case(path_index=index), self.assertRaises(ValueError):
                privacy.scratch_path(path)
        # A non-existent long component may resolve lexically. Creation must
        # fail safely and create no replay file.
        with self.assertRaises((ValueError, OSError)):
            with privacy.scratch_replay(privacy.scratch_path(outside / ("a" * 1024))):
                self.fail("long path unexpectedly created a replay file")
        self.assertEqual(len(list(outside.iterdir())), 4)

    def test_private_case_does_not_open_a_hard_link_to_checkout_data(self):
        source = self.workspace / "synthetic.json"
        source.write_text(json.dumps({"schema_version": 1, "suite": "reasoning", "cases": [
            {"id": "synthetic-case", "prompt": CANARY, "answer": "ok", "normalization": "trim-v1"},
        ]}))
        link = self.area / "linked.json"
        link.hardlink_to(source)
        with patch("modellab.engines.openai.build_opener") as opener:
            with OpenAIAdapter(LOCAL_URL, api_key="") as adapter, self.assertRaises(CaseError):
                run_suite(adapter, "synthetic-model", "reasoning", private_cases=link,
                          scratch_dir=self.area / "scratch", private_base_url=LOCAL_URL)
        opener.return_value.open.assert_not_called()
        self.assertFalse((self.workspace / "runs").exists())

    def test_report_mutations_never_emit_canaries_and_formula_fields_are_escaped(self):
        random = Random(80828)
        runs = self.workspace / "runs"
        source = RECORDS[0]
        attempt = runs / source["manifest"]["id"]
        attempt.mkdir(parents=True)
        output = self.workspace / "reports"
        hostile = [prefix + CANARY + "|\n[synthetic](http://example.com)" for prefix in ("=", "+", "-", "@")]
        for index in range(iterations()):
            payload = deepcopy(source)
            manifest = payload["manifest"]
            injected = random.choice(hostile)
            manifest["engine"][random.choice(("version", "family", "revision", "unknown"))] = injected
            manifest["settings"][random.choice(("seed", "judge_mode", "unknown"))] = injected
            payload["results"][0]["metrics"]["synthetic_external"] = {"unit": "count", "value": injected}
            payload["results"][0]["reason_code"] = injected
            (attempt / "manifest.json").write_text(json.dumps(manifest))
            (attempt / "results.json").write_text(json.dumps(payload["results"]))
            with self.case(mutation=index):
                report.write_reports(runs, out_directory=output)
                markdown = (output / attempt.name / "report.md").read_text()
                table = (output / "results.csv").read_text()
                self.assertNotIn(CANARY, markdown + table)
                rows = list(csv.DictReader(StringIO(table)))
                self.assertEqual(len(rows), 2)
                self.assertTrue(all(None not in row for row in rows))
        for value in hostile:
            with self.case(prefix=value[0]):
                self.assertEqual(privacy.csv_cell(value), "'" + value)
                escaped = privacy.markdown_cell(value)
                self.assertNotIn("|", escaped)
                self.assertNotIn("\n", escaped)

    def test_duplicate_report_field_cannot_override_suppression(self):
        record = deepcopy(RECORDS[-1])
        runs = self.workspace / "runs"
        attempt = runs / record["manifest"]["id"]
        attempt.mkdir(parents=True)
        (attempt / "manifest.json").write_text(json.dumps(record["manifest"]))
        record["results"][0]["metrics"]["passed_count"] = {"unit": "count", "value": 1, "uncertainty": None}
        raw = json.dumps(record["results"]).replace('"reason_code": "group_suppressed"',
                                                   '"reason_code": "group_suppressed", "reason_code": null')
        (attempt / "results.json").write_text(raw)
        with self.assertRaises(report.ReportError):
            report.write_reports(runs)
        self.assertFalse((runs / "results.csv").exists())
