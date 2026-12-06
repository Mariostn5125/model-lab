"""Offline acceptance tests for private execution and public artifacts."""

from contextlib import redirect_stderr, redirect_stdout
import csv
from dataclasses import replace
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

from modellab import privacy
from modellab.cli import main
from modellab.domain import Metric, Result
from modellab.engines.openai import OpenAIAdapter
from modellab.runner import _source_identity, report_attempts
from modellab.suites import run_suite
from tests.test_speed_endpoint import MemoryResponse

ROOT = Path(__file__).resolve().parents[1]
PROMPT = "synthetic-prompt-canary"
RESPONSE = "synthetic-response-canary"
ERROR = "synthetic-error-canary"
ALIAS = "synthetic-alias-canary"
URL = "http://127.0.0.1/synthetic-endpoint-canary"
PATH = "synthetic-symlink-canary"
MODEL_DIGEST = "1" * 64
QUANT_DIGEST = "2" * 64


class PrivateRunTests(unittest.TestCase):
    def setUp(self) -> None:
        # Keep all test I/O inside the actual checkout. The synthetic checkout
        # and its sibling directories exercise the real boundary checks.
        temporary = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(temporary.cleanup)
        area = Path(temporary.name)
        self.workspace = area / "checkout"
        self.workspace.mkdir()
        self.scratch = area / "scratch"
        self.scratch.mkdir()
        self.case_file = area / "cases.json"
        self.cases_link = area / (PATH + "-cases")
        self.cases_link.symlink_to(self.case_file)
        self.scratch_link = area / (PATH + "-scratch")
        self.scratch_link.symlink_to(self.scratch, target_is_directory=True)
        self.enterContext(patch.object(privacy, "WORKSPACE", self.workspace))
        self.enterContext(patch("modellab.engines.openai.build_opener", return_value=self))
        self.generated = 0
        self.url = URL
        self.requests = 0
        self.cancel_at: int | None = None
        self.fail_at: int | None = None
        self.replay: dict[str, object] | None = None
        self.write_cases(7)

    def write_cases(self, count: int) -> None:
        self.case_file.write_text(json.dumps({
            "schema_version": 1, "suite": "reasoning",
            "cases": [{"id": f"synthetic-case-{index}", "prompt": f"{PROMPT} {index}",
                       "answer": RESPONSE, "normalization": "trim-v1"} for index in range(count)],
        }), encoding="utf-8")

    def open(self, request, timeout: float) -> MemoryResponse:
        self.requests += 1
        self.assertTrue(request.full_url.startswith(self.url + "/v1/"))
        self.assertIsNone(request.get_header("Authorization"))
        if request.data is None:
            value = {"data": [{"id": ALIAS}]}
        else:
            body = json.loads(request.data)
            self.assertIn(PROMPT, body["messages"][0]["content"])
            self.assertEqual(body["model"], ALIAS)
            self.generated += 1
            replay, = self.scratch.iterdir()
            self.assertEqual(replay.stat().st_mode & 0o777, 0o600)
            self.replay = json.loads(replay.read_text())
            if self.generated == self.cancel_at:
                raise KeyboardInterrupt(ERROR)
            if self.generated == self.fail_at:
                raise RuntimeError(ERROR)
            value = {"choices": [{"message": {"content": RESPONSE}, "finish_reason": "stop"}]}
        return MemoryResponse(json.dumps(value).encode(), 200, "application/json")

    def args(self, output_root: Path, *, cases: Path | None = None, scratch: Path | None = None) -> list[str]:
        return ["run", "reasoning", "--model", ALIAS, "--base-url", self.url,
                "--private-cases", str(cases or self.cases_link),
                "--scratch-dir", str(scratch or self.scratch_link), "--runs-dir", str(output_root),
                "--model-sha256", MODEL_DIGEST, "--quantization-sha256", QUANT_DIGEST]

    def run_cli(self, args: list[str], code: int) -> str:
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(args), code)
        self.assertNotIn(ERROR, output.getvalue())
        self.assertEqual(list(self.scratch.iterdir()), [])
        return output.getvalue().split()[0].rstrip(":")

    def assert_public_files_clean(self) -> None:
        dataset_digest = sha256(self.case_file.read_bytes()).hexdigest()
        canaries = (PROMPT, RESPONSE, ERROR, ALIAS, self.url, urlsplit(self.url).hostname, "synthetic-endpoint-canary", PATH,
                    str(self.case_file), str(self.scratch), dataset_digest, "synthetic-case-")
        for root in (self.workspace / "runs", self.workspace / "results"):
            for path in root.rglob("*"):
                if path.is_file():
                    stored = path.read_text()
                    for canary in canaries:
                        self.assertNotIn(canary, stored, path.name)
                    self.assertIn(path.name, ("manifest.json", "results.json"))

    def test_explicit_private_lan_is_scoped_and_public_only_records_class(self) -> None:
        self.url = "http://10.0.0.42/synthetic-endpoint-canary"  # privacy-gate: allow (synthetic private range for tests)
        root = self.workspace / "results"
        args = self.args(root)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as caught:
            main(args)
        self.assertEqual(caught.exception.code, 2)
        self.assertFalse(root.exists())
        self.assertEqual(self.requests, 0)
        options = ["--private-endpoint-network", "fd00::/8", "--private-endpoint-network", "10.0.0.0/8"]  # privacy-gate: allow (synthetic private range for tests)
        attempt = self.run_cli(args + options, 0)
        raw = (root / attempt / "manifest.json").read_text()
        self.assertEqual(json.loads(raw)["capabilities"]["private_endpoint"], "private_network")
        for cidr in options[1::2]:
            self.assertNotIn(cidr, raw)
        with self.assertRaises(ValueError):
            privacy.local_endpoint(self.url)
        self.assert_public_files_clean()

    def test_lan_rejects_non_private_cidrs_and_unlisted_or_nonliteral_endpoints(self) -> None:
        root = self.workspace / "runs"
        for cidr in ("192.0.2.0/24", "10.0.0.0/7", "::/0", "fe80::/10", "10.0.0.0", "10.0.0.0/255.0.0.0", "10.0.0.1/8"):  # privacy-gate: allow (synthetic private range for tests)
            with self.subTest(cidr=cidr), redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit) as caught:
                main(self.args(root) + ["--private-endpoint-network", cidr])
            self.assertEqual(caught.exception.code, 2)
            self.assertNotIn(cidr, errors.getvalue())
        for self.url in ("http://192.0.2.1", "http://example.com", "http://10.2.0.42"):  # privacy-gate: allow (synthetic private range for tests)
            with self.subTest(url=self.url), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as caught:
                main(self.args(root) + ["--private-endpoint-network", "10.1.0.0/16"])  # privacy-gate: allow (synthetic private range for tests)
            self.assertEqual(caught.exception.code, 2)
        self.assertFalse(root.exists())
        self.assertEqual(self.requests, 0)
        ipv6_url, ipv6_host, ipv6_network = "http://[fd00::2]", "fd00::2", "fc00::/7"  # privacy-gate: allow (synthetic private range for tests)
        with privacy.private_endpoint_policy(ipv6_url, [ipv6_network], managed=False):
            self.assertEqual(privacy.local_endpoint(ipv6_url)[1], ipv6_host)

    def test_completed_and_failed_private_runs_keep_only_public_aggregates(self) -> None:
        root = self.workspace / "runs"
        with patch.dict("os.environ", MODELLAB_OPENAI_API_KEY="synthetic-key-canary"):
            attempt = self.run_cli(self.args(root), 0)
        self.assertIsNotNone(self.replay)
        self.assertEqual(self.replay["attempt_id"], attempt)
        self.assertEqual(self.replay["dataset_sha256"], sha256(self.case_file.read_bytes()).hexdigest())
        self.assertEqual(Path(self.replay["cases_path"]), self.case_file)
        manifest = json.loads((root / attempt / "manifest.json").read_text())
        self.assertEqual(manifest["attempt_id"], manifest["run_group_id"])
        self.assertEqual(manifest["engine"]["family"], "openai_compatible")
        self.assertEqual(manifest["capabilities"]["private_endpoint"], "loopback")
        self.assertIsNone(manifest["engine"]["version"])
        self.assertIsNone(manifest["engine"]["binary_sha256"])
        self.assertIsNone(manifest["profile_id"])
        self.assertRegex(manifest["python_version"], r"^\d+\.\d+\.\d+$")
        self.assertRegex(manifest["package_git_revision"], r"^[0-9a-f]{40,64}$")
        self.assertRegex(manifest["dirty_source_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(manifest["model_sha256"], MODEL_DIGEST)
        self.assertEqual(manifest["quantization_sha256"], QUANT_DIGEST)
        self.assertEqual(manifest["settings"]["warmups"], 0)
        self.assertEqual(manifest["settings"]["repeats"], 1)
        self.assertEqual(manifest["suite"], "reasoning-v1")
        self.assertEqual(manifest["status"], "complete")
        row, = json.loads((root / attempt / "results.json").read_text())
        self.assertEqual(row["sample_count"], 7)
        self.assertEqual(row["metrics"]["pass_rate"]["value"], 1)

        self.fail_at = self.generated + 1
        attempt = self.run_cli(self.args(self.workspace / "results"), 3)
        row, = json.loads((self.workspace / "results" / attempt / "results.json").read_text())
        self.assertEqual(row["sample_count"], 6)
        self.assertEqual(row["metrics"]["failure_count"]["value"], 1)
        self.assert_public_files_clean()

    def test_private_tool_categories_obey_threshold_without_exposing_small_groups(self) -> None:
        root = self.workspace / "runs"
        args = self.args(root)
        args[1] = "tools"
        tool = {"name": "synthetic_tool", "description": ERROR, "parameters": {"type": "object"}}
        cases = [{"id": f"synthetic-case-{index}", "prompt": f"{PROMPT} {index}", "tools": [tool],
                  "expected_calls": [], "category": "irrelevance" if index < 5 else "missing_info"}
                 for index in range(10)]
        for count, publish in ((6, False), (10, True)):
            self.case_file.write_text(json.dumps({"schema_version": 2, "suite": "tools", "cases": cases[:count]}),
                                      encoding="utf-8")
            attempt = self.run_cli(args, 0)
            row, = json.loads((root / attempt / "results.json").read_text())
            self.assertEqual(row["sample_count"], count)
            self.assertEqual(row["metrics"]["pass_rate"]["value"], 1)
            category_metrics = row["metrics"].keys() & privacy.TOOL_CATEGORY_UNITS.keys()
            if publish:
                self.assertEqual(len(category_metrics), 8)
                self.assertEqual(row["metrics"]["tools_irrelevance_passed_count"]["value"], 5)
                self.assertEqual(row["metrics"]["tools_missing_info_passed_count"]["value"], 5)
            else:
                self.assertFalse(category_metrics)
            self.assert_public_files_clean()

    def test_cancelled_runs_clean_scratch_and_report_once_per_lineage(self) -> None:
        root = self.workspace / "runs"
        args = self.args(root)
        self.scratch.rmdir()
        self.cancel_at = 6
        first = self.run_cli(args, 3)
        row, = json.loads((root / first / "results.json").read_text())
        self.assertEqual(row["sample_count"], 5)
        self.assertEqual(row["metrics"]["unattempted_count"]["value"], 2)
        second = self.run_cli(args + ["--retry-of", first], 0)
        self.cancel_at = self.generated + 2
        third = self.run_cli(args + ["--retry-of", second], 3)
        self.assertEqual(len({first, second, third}), 3)
        manifests = [json.loads((root / attempt / "manifest.json").read_text()) for attempt in (first, second, third)]
        self.assertEqual([manifest["run_group_id"] for manifest in manifests], [first] * 3)
        self.assertEqual([manifest["retry_of"] for manifest in manifests], [None, first, second])
        self.assertEqual([manifest["reason_code"] for manifest in manifests], ["interrupted", None, "interrupted"])
        self.assertEqual(report_attempts([*reversed(manifests), manifests[0]]), (second,))
        self.assertEqual(report_attempts([manifests[0]]), (first,))
        incompatible = args.copy()
        incompatible[incompatible.index(MODEL_DIGEST)] = "3" * 64
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as caught:
            main(incompatible + ["--retry-of", first])
        self.assertEqual(caught.exception.code, 2)
        self.assertEqual(len(list(root.iterdir())), 3)
        self.assertEqual(list(self.scratch.iterdir()), [])
        row, = json.loads((root / third / "results.json").read_text())
        self.assertEqual(row["status"], "partial")
        self.assertEqual(row["reason_code"], "group_suppressed")
        self.assertEqual(row["sample_count"], 0)
        self.assertEqual(row["metrics"], {})
        self.assert_public_files_clean()

    def test_manifest_records_public_profile_budgets_without_labels_or_paths(self) -> None:
        root = self.workspace / "results"
        profile = self.workspace / (PATH + "-profile.toml")
        builtin = ROOT / "profiles" / "rtx4080super-16g.toml"
        profile.write_text(builtin.read_text().replace("rtx4080super-16g", "synthetic-private-profile-name"))
        attempt = self.run_cli(self.args(root) + ["--profile", str(profile)], 0)
        raw = (root / attempt / "manifest.json").read_text()
        manifest = json.loads(raw)
        self.assertRegex(manifest["profile_id"], r"^profile-sha256-[a-f0-9]{64}$")
        self.assertGreater(manifest["hardware_budgets"]["host_ram_budget_bytes"], 0)
        self.assertGreater(manifest["hardware_budgets"]["gpus"][0]["usable_vram_bytes"], 0)
        self.assertNotIn("synthetic-private-profile-name", raw)
        self.assert_public_files_clean()

    def test_counts_below_default_threshold_are_suppressed(self) -> None:
        self.write_cases(4)
        root = self.workspace / "runs"
        attempt = self.run_cli(self.args(root), 0)
        saved, = json.loads((root / attempt / "results.json").read_text())
        self.assertEqual(saved["reason_code"], "group_suppressed")
        self.assertEqual(saved["metrics"], {})
        self.assertEqual(saved["sample_count"], 0)
        attempt = self.run_cli(self.args(root) + ["--min-count", "4"], 0)
        saved, = json.loads((root / attempt / "results.json").read_text())
        self.assertEqual(saved["sample_count"], 4)
        self.assert_public_files_clean()

    def test_rejects_in_repo_paths_symlink_escapes_and_unconfigured_endpoint(self) -> None:
        root = self.workspace / "runs"
        internal = self.workspace / "internal.json"
        internal.write_bytes(self.case_file.read_bytes())
        escaped_cases = self.workspace / (PATH + "-escape")
        escaped_cases.symlink_to(self.case_file)
        inward_cases = self.case_file.parent / (PATH + "-inward")
        inward_cases.symlink_to(internal)
        inward_scratch = self.scratch.parent / (PATH + "-inward-scratch")
        inward_scratch.symlink_to(self.workspace, target_is_directory=True)
        outward_output = self.workspace / "results"
        outward_output.symlink_to(self.scratch, target_is_directory=True)
        remote = self.args(root)
        remote[remote.index(URL)] = "http://example.com/synthetic-endpoint-canary"
        implicit = self.args(root)
        del implicit[implicit.index("--base-url"):implicit.index(URL) + 1]
        synthetic = self.args(root)
        synthetic[synthetic.index("--private-cases")] = "--cases"
        del synthetic[synthetic.index("--scratch-dir"):synthetic.index("--scratch-dir") + 2]
        with patch.dict("os.environ", MODELLAB_OPENAI_BASE_URL=URL):
            for args in (self.args(root, cases=internal), self.args(root, cases=escaped_cases),
                         self.args(root, cases=inward_cases), self.args(root, scratch=inward_scratch),
                         self.args(root, scratch=self.workspace), self.args(outward_output), remote, implicit, synthetic):
                with self.subTest(args=args), redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit) as caught:
                    main(args)
                self.assertEqual(caught.exception.code, 2)
                self.assertNotIn(PATH, stderr.getvalue())
                self.assertNotIn(URL, stderr.getvalue())
        self.assertEqual(self.requests, 0)
        self.assertFalse(root.exists())
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_checkpoint_error_is_partial_and_cleans_scratch(self) -> None:
        from modellab import runner

        root = self.workspace / "runs"
        original = runner._atomic_json

        def fail_final_checkpoint(path: Path, value: object) -> None:
            if path.name == "results.json" and value:
                raise OSError(ERROR)
            original(path, value)

        with patch.object(runner, "_atomic_json", side_effect=fail_final_checkpoint):
            attempt = self.run_cli(self.args(root), 3)
        manifest = json.loads((root / attempt / "manifest.json").read_text())
        self.assertEqual(manifest["reason_code"], "runner_error")
        self.assertEqual(json.loads((root / attempt / "results.json").read_text()), [])
        self.assert_public_files_clean()

    def test_public_projection_drops_unknown_result_fields_and_values(self) -> None:
        root = self.workspace / "runs"
        attempt = self.run_cli(self.args(root), 0)
        raw, = json.loads((root / attempt / "results.json").read_text())
        result = Result.from_dict(raw)
        poisoned = replace(result, id=ALIAS, run_id=URL, case_group_id=PATH, reason_code=ERROR,
                           settings=replace(result.settings, engine_options={ERROR: RESPONSE, "mtp_mode": URL}),
                           metrics={**result.metrics, PROMPT: Metric(unit="count", value=1, uncertainty=None)})
        saved = privacy.public_result(poisoned, attempt, "reasoning").to_json()
        for canary in (ALIAS, URL, PATH, ERROR, RESPONSE, PROMPT):
            self.assertNotIn(canary, saved)

    def test_direct_suite_rejects_endpoint_different_from_explicit_loopback(self) -> None:
        with OpenAIAdapter("http://example.com") as adapter, self.assertRaises(ValueError):
            run_suite(adapter, ALIAS, "reasoning", private_cases=self.case_file, scratch_dir=self.scratch,
                      private_base_url=URL)


class PublicOutputTests(unittest.TestCase):
    def test_dirty_source_digest_is_stable_and_changes_with_package_source(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            root = Path(folder)
            package = root / "modellab"
            package.mkdir()
            tracked = package / "core.py"
            untracked = package / "extra.py"
            tracked.write_text("value = 1\n")
            untracked.write_text("value = 2\n")

            with patch("modellab.runner._git", return_value=b"a" * 40 + b"\n"):
                head, digest = _source_identity(root)
                self.assertEqual(head, "a" * 40)
                self.assertEqual(_source_identity(root), (head, digest))
                untracked.write_text("value = 3\n")
                self.assertNotEqual(_source_identity(root), (head, digest))
                untracked.unlink()
                untracked.symlink_to(root.parent / "check.sh")
                self.assertEqual(_source_identity(root), (head, None))

    def test_report_values_escape_markdown_and_csv(self) -> None:
        text = "[cell](https://example.com)|<br>\n"
        self.assertEqual(privacy.markdown_cell(text),
                         "&#91;cell&#93;&#40;https&#58;&#47;&#47;example&#46;com&#41;&#124;&#60;br&#62;&#10;")
        output = StringIO(newline="")
        raw = ['comma,"quote"\nline', ' =1+1', '+1', '-1', '@SUM(1)', '\tcell', 4]
        csv.writer(output).writerow(map(privacy.csv_cell, raw))
        output.seek(0)
        self.assertEqual(next(csv.reader(output)), [raw[0], *("'" + item for item in raw[1:-1]), "4"])


if __name__ == "__main__":
    unittest.main()
