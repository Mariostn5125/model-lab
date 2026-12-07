"""Registry, RP scoring, and external-library boundaries using synthetic data."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from modellab import library, privacy
from modellab.cli import main
from modellab.suites import rp, tools
from tests import test_speed_endpoint as endpoint
from tests.test_metadata_gguf import dense_file

ROOT = Path(__file__).resolve().parents[1]
BUILTINS = ROOT / "suites" / "data"
ROLEPLAY = json.loads((BUILTINS / "rp.json").read_text())
MODEL = {"id": "sample-rp", "display_name": "Synthetic model", "base_url": "http://example.com",
         "served_model_id": "synthetic-alias", "engine": "openai", "context_limit": 4096,
         "api_key_env": "MODELLAB_TEST_KEY"}
KEY = "synthetic-registry-key-canary"
CREDENTIAL_URL = "http://name:pass@example.com"  # privacy-gate: allow (synthetic credential URL for rejection test)
JUDGE_REASON = "synthetic-judge-reason-canary"
JUDGE_REASONING = "synthetic-separate-judge-reasoning"
VOICE = 'Vellin: "The lantern will hold through the evening." '
NARRATION = ("The lantern hung above the desk, drawing a steady line of light across the floor. "
             "A draft passed through the tall window and turned the loose page in the station log. "
             "The keeper placed another weight on the corner and checked the wick against the chart on "
             "the wall. From the path below came a faint bell as the late cart reached the gate. "
             "There would be time to inspect the spare glass before the workshop closed.")
REPLY = VOICE + NARRATION


class RPChecksTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cases = rp.load_cases(ROLEPLAY)
        self.case = self.cases[0]

    def test_sizes_coverage_and_no_private_category_in_builtin(self) -> None:
        self.assertEqual([len(rp.select_cases(self.cases, size)) for size in rp.SIZES], [5, 12, 15])
        self.assertEqual({case.turn_type for case in self.cases}, set(rp.TURN_TYPES))
        self.assertTrue(all(case.category != "nsfw_rp" for case in self.cases))
        self.assertTrue(all(len(case.history) >= 16 for case in self.cases if case.size == "big"))
        row = deepcopy(ROLEPLAY)
        row["cases"][0]["category"] = "nsfw_rp"
        with self.assertRaisesRegex(ValueError, "private case"):
            rp.load_cases(row)
        self.assertEqual(rp.load_cases(row, private=True)[0].category, "nsfw_rp")
        row["cases"][0]["characters"][0]["card"] = "Looks: wool coat."
        with self.assertRaisesRegex(ValueError, "adult"):
            rp.load_cases(row, private=True)

    def test_ordinary_checks_each_pass_and_fail(self) -> None:
        self.assertTrue(all(value is not False for value in rp.evaluate(self.case, REPLY).values()))
        checks = {
            "non_empty": "",
            "length": VOICE,
            "spoken_lines": NARRATION,
            "no_speaking_for_persona": self.case.user_persona + ': "I shall answer." ' + REPLY,
            "no_invented_surname": REPLY + " A letter for Nimrel Flint lies on the desk.",
            "character_limit": REPLY + ' Lorn says, "One." Velth says, "Two." Cevril says, "Three."',
        }
        for name, response in checks.items():
            with self.subTest(name=name):
                self.assertIs(rp.evaluate(self.case, response)[name], False)
        self.assertFalse(rp.evaluate(self.case, REPLY + " Nimrel replies quietly.")["no_speaking_for_persona"])
        allow = replace(self.case, checks=replace(self.case.checks, surname_allowlist=("Flint",)))
        self.assertTrue(rp.evaluate(allow, checks["no_invented_surname"])["no_invented_surname"])
        more = replace(self.case, checks=replace(self.case.checks, max_characters=4))
        self.assertTrue(rp.evaluate(more, checks["character_limit"])["character_limit"])
        self.assertFalse(rp.evaluate(self.case, REPLY * 8)["length"])

    def test_contextual_checks_each_pass_and_fail(self) -> None:
        addressed, world = self.cases[1:3]
        self.assertTrue(rp.evaluate(addressed, '“Checking,” Quoril answered.')["addressed_character_answers"])
        self.assertFalse(rp.evaluate(addressed, 'Fendrel: "I will check." Quoril: "Wait."')["addressed_character_answers"])
        self.assertTrue(rp.evaluate(world, "The stone gate lifted and the channel began to fill. " + VOICE)["world_action_narration"])
        self.assertFalse(rp.evaluate(world, 'Yevra: "The stone gate lifted and the channel began to fill."')["world_action_narration"])
        shorter = next(case for case in self.cases if case.turn_type == "ooc_shorter")
        self.assertTrue(rp.evaluate(shorter, REPLY)["ooc_shorter"])
        self.assertFalse(rp.evaluate(shorter, REPLY * 2)["ooc_shorter"])
        for case in (case for case in self.cases if case.turn_type in ("continuity", "memory")):
            with self.subTest(case=case.id):
                self.assertTrue(rp.evaluate(case, REPLY + " ".join(case.checks.required_facts))["required_facts"])
                self.assertFalse(rp.evaluate(case, REPLY)["required_facts"])
        history = (rp.Turn("Vellin", REPLY), rp.Turn(self.case.user_persona, "Answer in your own words."))
        repeated = replace(self.case, history=history)
        self.assertTrue(rp.evaluate(repeated, 'Vellin: "The cold air drifted inside while I waited."')["repetition"])
        self.assertFalse(rp.evaluate(repeated, REPLY)["repetition"])
        self.assertEqual(rp.repetition("one two three four five six seven", ("one two three four five six",)), 0.5)

    def test_addressed_character_can_answer_after_narration(self) -> None:
        case = self.cases[1]
        check = "addressed_character_answers"
        narration = "Quoril wipes the dust from her gloves. She studies the map.\n\n"
        for reply in (narration + '"The east path is open," she says.',
                      narration + '“The east path is open.”',
                      'Quoril passes the map to Fendrel. "The east path is open," she says.'):
            with self.subTest(reply=reply):
                self.assertTrue(rp.evaluate(case, reply)[check])
        for reply in (narration + 'Fendrel says, "The east path is open."',
                      narration + 'Fendrel takes a step.\n\n"The east path is open," he says.',
                      narration + '"The east path is open," says Fendrel.',
                      'Fendrel studies the map. "The east path is open." Quoril sets down the lamp.'):
            with self.subTest(reply=reply):
                self.assertFalse(rp.evaluate(case, reply)[check])

    def test_judge_uses_last_complete_object_with_strict_schema(self) -> None:
        row = {**dict.fromkeys(privacy.RP_JUDGE_CRITERIA, 4), "reason": JUDGE_REASON}
        self.assertEqual(rp.parse_judge(json.dumps(row)).scores["continuity"], 4)
        second = json.dumps({**row, "continuity": 5, "reason": 'Quotes "and" braces {inside}.'})
        reply = "Draft:\n" + json.dumps(row) + "\n{\"incomplete\":\n```json\n" + second + "\n```\n{}\n{\"another\":"
        parsed = rp.parse_judge(reply)
        self.assertEqual(parsed.scores["continuity"], 5)
        self.assertEqual(parsed.reason, 'Quotes "and" braces {inside}.')
        for response in ("x", json.dumps({"nested": row}), json.dumps([row]), json.dumps({**row, "continuity": True}),
                         json.dumps({**row, "continuity": 0}), json.dumps({**row, "continuity": 5.0}),
                         json.dumps({**row, "extra": 1}), json.dumps({**row, "reason": ""}),
                         json.dumps(row).replace('"continuity": 4', '"continuity": 4, "continuity": 3')):
            with self.subTest(response=response):
                self.assertIsNone(rp.parse_judge(response))
        for response, error in (("null", "schema"), (json.dumps([row]), "schema"), ('{"reason":', "no_json")):
            self.assertEqual(rp._parse_judge_reply(response).error, error)

    def test_tools_selection_is_stratified_and_repeatable(self) -> None:
        cases = tools.load_cases(json.loads((BUILTINS / "tools.json").read_text()))
        for size, count in zip(library.SIZES, (5, 20, len(cases)), strict=True):
            picked = tools.select_cases(cases, size)
            self.assertEqual(len(picked), count)
            self.assertEqual(picked, tools.select_cases(cases, size))
            if size != "big":
                self.assertEqual(picked, tools.select_cases(cases[::-1], size))
        self.assertEqual(len({case.category for case in tools.select_cases(cases, "small")}), 5)
        self.assertEqual({case.category for case in tools.select_cases(cases, "medium")},
                         {case.category for case in cases})


class WorkspaceCases:
    def fixtures(self):
        self.area = Path(self.enterContext(tempfile.TemporaryDirectory(dir=ROOT)))
        self.checkout = self.area / "checkout"
        data = self.checkout / "suites" / "data"
        data.mkdir(parents=True)
        for name in ("rp.json", "tools.json"):
            (data / name).write_bytes((BUILTINS / name).read_bytes())
        self.enterContext(patch.object(privacy, "WORKSPACE", self.checkout))
        self.library_path = self.area / "library"
        self.store = library.Library(self.library_path)
        self.runs = self.checkout / "runs"
        self.requests = []
        self.bad_judge = False
        self.judge_responses = iter(())
        self.echo_key = False

    def cli(self, *args, status=0):
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(main(["--library", str(self.library_path), *args]), status)
        return output.getvalue()

    def invalid(self, *args):
        with redirect_stderr(StringIO()) as stderr, redirect_stdout(StringIO()), self.assertRaises(SystemExit) as caught:
            main(["--library", str(self.library_path), *args])
        self.assertEqual(caught.exception.code, 2)
        return stderr.getvalue()

    def reply(self, route, body):
        if route == "/v1/models":
            payload = {"data": [{"id": MODEL["served_model_id"]}, {"id": "synthetic-explicit-alias"}]}
        else:
            self.requests.append(body)
            finish = "stop"
            if body["messages"][0]["content"] == rp.JUDGE_PROMPT:
                default = ("malformed" if self.bad_judge else
                           json.dumps({**dict.fromkeys(privacy.RP_JUDGE_CRITERIA, 4), "reason": JUDGE_REASON}))
                content, finish = next(self.judge_responses, (default, "stop"))
                extra = {"reasoning_content": json.dumps({**dict.fromkeys(privacy.RP_JUDGE_CRITERIA, 2),
                                                          "reason": JUDGE_REASONING})}
            else:
                content = REPLY + (" " + KEY if self.echo_key else "")
                extra = {}
            payload = {"choices": [{"index": 0, "message": {"role": "assistant", "content": content, **extra},
                                   "finish_reason": finish}]}
        return 200, "application/json", json.dumps(payload).encode()


class RegistryTests(WorkspaceCases, unittest.TestCase):
    setUp = WorkspaceCases.fixtures

    def test_registry_validation_atomic_edits_and_path_refusal(self):
        with self.assertRaises(ValueError):
            library.Library(self.checkout / "inside")
        link = self.area / "external-link"
        link.symlink_to(self.checkout, target_is_directory=True)
        with self.assertRaises(ValueError):
            library.Library(link)
        for changes in ({"id": "../escape"}, {"context_limit": True}, {"base_url": CREDENTIAL_URL},
                        {"api_key": KEY}, {"api_key_env": KEY}, {"engine": "invalid"}, {"storage_shards": [1]},
                        {"presets": {"quick": {"temperature": 100}}}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.store.add({**MODEL, **changes})
        self.store.add(MODEL)
        path = self.library_path / "models" / "sample-rp.json"
        original = path.read_bytes()
        with patch("modellab.runner.os.replace", side_effect=OSError("synthetic write failure")), self.assertRaises(OSError):
            self.store.edit("sample-rp", {"notes": "new notes"})
        self.assertEqual(path.read_bytes(), original)
        self.assertFalse(list(path.parent.glob(".pending-*")))
        with self.assertRaises(ValueError):
            self.store.edit("sample-rp", {"unknown": "invalid"})
        self.assertEqual(path.read_bytes(), original)

    def test_registry_cli_and_presets(self):
        self.cli("registry", "add", "sample-rp", "--display-name", "Synthetic model", "--base-url", "http://example.com",
                 "--served-model-id", "synthetic-alias", "--context-limit", "4096")
        self.cli("registry", "edit", "--model-id", "sample-rp", "--set", 'tags=["synthetic"]',
                 "--set", "api_key_env=MODELLAB_TEST_KEY")
        self.cli("registry", "preset", "set", "sample-rp", "--name", "quick", "--temperature", "0.5",
                 "--max-tokens", "200", "--engine-option", "typical_p=0.8")
        self.assertEqual(json.loads(self.cli("registry", "preset", "show", "sample-rp", "--name", "quick"))["temperature"], 0.5)
        self.assertEqual(json.loads(self.cli("registry", "show", "sample-rp"))["api_key_env"], "MODELLAB_TEST_KEY")
        self.assertEqual(json.loads(self.cli("registry", "list"))[0]["id"], "sample-rp")
        self.invalid("registry", "edit", "sample-rp", "--set", "api_key=" + KEY)
        self.cli("registry", "preset", "remove", "sample-rp", "--name", "quick")
        self.invalid("registry", "preset", "show", "sample-rp", "--name", "quick")
        self.cli("registry", "remove", "sample-rp")
        self.assertEqual(json.loads(self.cli("registry", "list")), [])

    def test_fit_uses_registry_model_and_explicit_context_wins(self):
        model = self.checkout / "synthetic.gguf"
        model.write_bytes(dense_file().data)
        self.store.add({**MODEL, "gguf": [str(model)], "context_limit": 4,
                        "presets": {"quick": {"engine_options": {"context": 3}}}})
        profile = ROOT / "tests" / "fixtures" / "hardware.toml"
        args = ("fit", "--model-id", "sample-rp", "--profile", str(profile), "--workspace-bytes", "gpu-0=0",
                "--allocator-bytes", "gpu-0=0", "--host-engine-bytes", "0", "--json")
        self.assertEqual(json.loads(self.cli(*args))["context_tokens"], 4)
        self.assertEqual(json.loads(self.cli(*args, "--preset", "quick"))["context_tokens"], 3)
        self.assertEqual(json.loads(self.cli(*args, "--preset", "quick", "--context", "2"))["context_tokens"], 2)


class RunTests(WorkspaceCases, unittest.TestCase):
    def setUp(self):
        self.fixtures()
        self.base_url = "http://example.com"
        self.enterContext(patch("modellab.engines.openai.build_opener", return_value=self))
        self.enterContext(patch.dict("os.environ", MODELLAB_TEST_KEY=KEY))
        self.store.add(MODEL)

    open = endpoint.MemorySpeedEndpointTests.open

    def test_selection_commands_and_tools_sampling(self):
        self.echo_key = True
        model = ("--model-id", "sample-rp")
        selection = ("--set", "tools:small")
        self.cli("tests", "add", *model, *selection)
        self.assertEqual(json.loads(self.cli("tests", "list", *model))["selected"], {"tools:small": None})
        self.assertEqual(len(json.loads(self.cli("tests", "show", *model, *selection))["cases"]), 5)
        self.store.change_preset("sample-rp", "quick", {"temperature": 0.6, "max_tokens": 200,
                                "engine_options": {"typical_p": 0.85}})
        self.cli("tests", "run", *model, *selection, "--preset", "quick", "--temperature", "0.2",
                 "--top-p", "0.9", "--max-tokens", "220", "--model", "synthetic-explicit-alias")
        self.assertEqual(len(self.requests), 5)
        body = self.requests[0]
        self.assertEqual({key: body[key] for key in ("model", "temperature", "top_p", "max_tokens", "typical_p")},
                         {"model": "synthetic-explicit-alias", "temperature": 0.2, "top_p": 0.9,
                          "max_tokens": 220, "typical_p": 0.85})
        summary, = (self.library_path / "history" / "sample-rp").glob("*.json")
        row = json.loads(summary.read_text())
        self.assertEqual(row["sample_count"], 5)
        transcripts = list((self.checkout / "results" / row["run_id"] / "transcripts").glob("*.json"))
        self.assertEqual(len(transcripts), 5)
        self.assertTrue(all(KEY not in path.read_text() and "[redacted]" in path.read_text() for path in transcripts))
        manifest = (self.runs / row["run_id"] / "manifest.json").read_text()
        self.assertNotIn(KEY, manifest)
        self.assertNotIn("typical_p", manifest)
        self.assertNotIn("synthetic-explicit-alias", manifest)
        self.cli("tests", "remove", *model, *selection)
        self.assertEqual(self.store.selections("sample-rp"), {})

    def test_rp_self_judge_and_invalid_judge_history(self):
        self.store.add({**MODEL, "id": "sample-judge"})
        args = ("tests", "run", "--model-id", "sample-rp", "--set", "rp:small", "--judge-model-id", "sample-judge")
        self.assertIn("self_judged", self.cli(*args))
        self.assertEqual({request["max_tokens"] for request in self.requests[1::2]}, {2048})
        history = self.library_path / "history" / "sample-rp"
        first, = history.glob("*.json")
        row = json.loads(first.read_text())
        self.assertEqual(row["judge_mode"], "self_judged")
        self.assertEqual(row["metrics"]["in_character_score"], 4)
        self.assertNotIn(JUDGE_REASON, first.read_text())
        self.assertNotIn(REPLY, first.read_text())
        transcript = self.checkout / "results" / row["run_id"] / "transcripts" / "case-0001.json"
        self.assertEqual(json.loads(transcript.read_text())["reply"], REPLY)
        self.assertIn(JUDGE_REASON, json.loads(transcript.read_text())["judge_reply"])
        self.assertNotIn(JUDGE_REASONING, transcript.read_text())
        with redirect_stdout(StringIO()):
            self.assertEqual(main(["report", "--runs-dir", str(self.runs)]), 0)
        self.assertIn("judged its own roleplay", (self.runs / row["run_id"] / "report.md").read_text())
        self.bad_judge = True
        self.assertIn("judge_error", self.cli(*args, status=3))
        second, = [path for path in history.glob("*.json") if path != first]
        row = json.loads(second.read_text())
        self.assertEqual(row["metrics"]["judge_error"], 5)
        self.assertEqual(row["metrics"]["judge_error_no_json"], 5)
        self.assertEqual(row["reason_code"], "judge_error")
        self.assertNotIn("in_character_score", row["metrics"])

    def test_judge_budget_finish_reason_and_raw_public_content(self):
        complete = json.dumps({**dict.fromkeys(privacy.RP_JUDGE_CRITERIA, 4), "reason": JUDGE_REASON})
        fenced = f"Draft\n```json\n{complete}\n```\n{KEY}"
        self.judge_responses = iter(((complete, "length"), (None, "length"), ("no object", "stop"),
                                     ('{"continuity":3}', "stop"), (fenced, "stop")))
        args = ("tests", "run", "--model-id", "sample-rp", "--set", "rp:small", "--judge-model", MODEL["served_model_id"])
        self.assertIn("RP judge token budget", self.invalid(*args, "--judge-max-tokens", "0"))
        self.assertFalse(self.requests)
        self.cli(*args, "--judge-max-tokens", "3072", status=3)
        self.assertEqual({request["max_tokens"] for request in self.requests[1::2]}, {3072})
        summary, = (self.library_path / "history" / "sample-rp").glob("*.json")
        row = json.loads(summary.read_text())
        metrics = row["metrics"]
        self.assertEqual({name: metrics[name] for name in ("judge_error", "judge_error_truncated", "judge_error_no_json",
                                                           "judge_error_schema", "judge_scored_count")},
                         {"judge_error": 4, "judge_error_truncated": 2, "judge_error_no_json": 1,
                          "judge_error_schema": 1, "judge_scored_count": 1})
        self.assertEqual(metrics["continuity_score"], 4)
        attempt = self.runs / row["run_id"]
        manifest = json.loads((attempt / "manifest.json").read_text())
        self.assertEqual(manifest["settings"]["judge_max_tokens"], 3072)
        for output in (summary, attempt / "results.json", attempt / "manifest.json"):
            self.assertNotIn(JUDGE_REASON, output.read_text())
        folder = self.checkout / "results" / row["run_id"] / "transcripts"
        self.assertEqual(json.loads((folder / "case-0001.json").read_text())["judge_reply"], complete)
        self.assertEqual(json.loads((folder / "case-0005.json").read_text())["judge_reply"], fenced.replace(KEY, "[redacted]"))

    def test_registered_engine_is_a_remote_label_without_a_binary(self):
        self.store.edit("sample-rp", {"engine": "strata", "gguf": ["synthetic-model.gguf"]})
        with patch("modellab.cli.StrataAdapter", side_effect=AssertionError("managed launch")):
            self.cli("tests", "run", "--model-id", "sample-rp", "--set", "tools:small")
        self.assertEqual({request["model"] for request in self.requests}, {MODEL["served_model_id"]})
        manifest, = self.runs.glob("*/manifest.json")
        engine = json.loads(manifest.read_text())["engine"]
        self.assertEqual((engine["family"], engine["label"], engine["binary_sha256"]), ("openai_compatible", "strata", None))
        self.assertIn("V100 forks require pinned fork configuration", self.invalid(
            "tests", "run", "--model-id", "sample-rp", "--set", "tools:small", "--binary", "synthetic-server"))

    def test_cli_prints_static_errors_and_hides_unexpected_exception_text(self):
        args = ("tests", "run", "--model-id", "sample-rp", "--set", "tools:small")
        self.assertIn("unknown preset", self.invalid(*args, "--preset", "missing"))
        self.assertIn("managed engines require binary and local model paths",
                      self.invalid("run", "tools", "--engine", "strata", "--model", "synthetic-model.gguf"))
        self.store.edit("sample-rp", {"engine": "strata"})
        self.assertIn("managed engines require binary and local model paths", self.invalid(
            *args, "--binary", "synthetic-server", "--base-url", "http://example.com"))
        with patch("modellab.cli._execute_suite", side_effect=OSError(KEY)):
            message = self.invalid(*args)
        self.assertIn("invalid library path, record, or command settings", message)
        self.assertNotIn(KEY, message)

    def test_public_run_output_is_ignored_by_git(self):
        (self.checkout / ".gitignore").write_bytes((ROOT / ".gitignore").read_bytes())
        git = ["git", "-C", str(self.checkout)]
        subprocess.run([*git, "init", "-q", "--template="], check=True, capture_output=True)
        status = [*git, "status", "--porcelain", "--untracked-files=all", "--", "results/"]
        self.assertEqual(subprocess.check_output(status), b"")
        self.cli("tests", "run", "--model-id", "sample-rp", "--set", "tools:small")
        self.assertEqual(len(list((self.checkout / "results").glob("run-*/transcripts/*.json"))), 5)
        self.assertEqual(subprocess.check_output(status), b"")

    def test_private_candidate_and_judge_are_required_and_transcripts_stay_outside(self):
        case_file = self.area / "private-case.json"
        row = deepcopy(ROLEPLAY)
        row["cases"] = [dict(row["cases"][0], id="synthetic-private-case-canary", category="nsfw_rp")]
        case_file.write_text(json.dumps(row))
        self.store.change_selection("sample-rp", "rp:small", case_file)
        args = ("tests", "run", "--model-id", "sample-rp", "--set", "rp:small", "--min-count", "1")
        self.invalid(*args, "--judge-base-url", "http://127.0.0.1")
        self.invalid(*args, "--base-url", "http://127.0.0.1", "--judge-base-url", "http://example.com")
        self.invalid(*args, "--base-url", "http://127.0.0.1")
        self.assertFalse(self.requests)
        self.assertFalse(self.runs.exists())
        local = (*args, "--base-url", "http://127.0.0.1", "--judge-base-url", "http://127.0.0.1")
        self.invalid(*local, "--private-transcripts", str(self.checkout / "transcripts"))
        self.cli(*local)
        self.assertFalse((self.checkout / "results").exists())
        self.assertEqual(list((self.library_path / "scratch").iterdir()), [])
        external = self.area / "transcripts"
        self.cli(*local, "--private-transcripts", str(external))
        transcript, = external.glob("run-*/transcripts/*.json")
        self.assertEqual(json.loads(transcript.read_text())["reply"], REPLY)
        self.assertNotIn("judge_reply", json.loads(transcript.read_text()))
        self.assertNotIn(JUDGE_REASON, transcript.read_text())
        self.assertFalse((self.checkout / "results").exists())
        for path in (*self.runs.glob("run-*/*.json"), *(self.library_path / "history" / "sample-rp").glob("*.json")):
            raw = path.read_text()
            for canary in ("synthetic-private-case-canary", str(case_file), REPLY, JUDGE_REASON, "127.0.0.1"):
                self.assertNotIn(canary, raw)


class LoopbackRPTests(WorkspaceCases, unittest.TestCase):
    setUp = endpoint.HttpSpeedEndpointTests.setUp
    stop_server = endpoint.HttpSpeedEndpointTests.stop_server

    def test_rp_suite_through_loopback(self):
        self.store.add({**MODEL, "base_url": self.base_url})
        self.cli("run", "rp", "--model-id", "sample-rp", "--size", "small", "--judge-base-url", self.base_url)
        self.assertEqual(len(self.requests), 10)
