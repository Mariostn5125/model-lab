"""Offline CLI integration using generated GGUF files and synthetic profiles."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tests.test_metadata_gguf import dense_entries, dense_file, gguf
from tests.test_qwen3_metadata import qwen3_entries


ROOT = Path(__file__).resolve().parents[1]


class FitCliTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory(prefix="fit-cli-", dir=ROOT / "tests")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.profile = self.directory / "hardware.toml"
        self.profile_text = (ROOT / "tests" / "fixtures" / "hardware.toml").read_text(encoding="utf-8")
        self.profile.write_text(self.profile_text, encoding="utf-8")
        self.gguf = self.directory / "synthetic.gguf"
        self.gguf.write_bytes(dense_file().data)
        self.complete = ["--workspace-bytes", "gpu-0=0", "--allocator-bytes", "gpu-0=0", "--host-engine-bytes", "0"]

    def run_fit(self, *extra: str, launcher: bool = False) -> subprocess.CompletedProcess[str]:
        entry = [str(ROOT / "bin" / "modellab")] if launcher else [sys.executable, "-m", "modellab"]
        return subprocess.run([*entry, "fit", "--profile", str(self.profile), "--gguf", str(self.gguf),
                               "--context", "3", "--concurrency", "1", "--kv-type", "f16", *extra],
                              cwd=ROOT, capture_output=True, text=True, check=False)

    def test_json_and_table_with_exact_bytes(self) -> None:
        result = self.run_fit(*self.complete, "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["decision"], "fits")
        self.assertEqual(report["calibration"], "uncalibrated")
        self.assertEqual(len(report["assignments"]), 4)
        gpu = report["devices"]["gpu-0"]
        self.assertEqual(gpu["components_bytes"]["weights_bytes"], 1504)
        self.assertEqual(gpu["components_bytes"]["kv_bytes"], 192)
        self.assertEqual(gpu["required_bytes"], 2208)
        self.assertEqual(gpu["remaining_bytes"], 1888)
        self.assertTrue(any("unverified" in text for text in report["assumptions"]))
        table = self.run_fit(*self.complete, launcher=True)
        self.assertEqual(table.returncode, 0, table.stderr)
        for expected in ("gpu-0", "host", "Remaining", "uncalibrated", "1888"):
            self.assertIn(expected, table.stdout)

    def test_default_unknown_allowances_are_incomplete(self) -> None:
        result = self.run_fit("--json")
        self.assertEqual(result.returncode, 3, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["decision"], "incomplete")
        self.assertIsNone(report["devices"]["gpu-0"]["remaining_bytes"])
        self.assertIsNone(report["devices"]["host"]["peak_bytes"])
        self.assertTrue(any("workspace_bytes" in reason for reason in report["reasons"]))

    def test_exact_budget_and_one_byte_over_exit_codes(self) -> None:
        for budget, code, remaining in ((2208, 0, 0), (2207, 1, -1)):
            with self.subTest(budget=budget):
                self.profile.write_text(self.profile_text.replace("usable_vram_bytes = 4096", f"usable_vram_bytes = {budget}"), encoding="utf-8")
                result = self.run_fit(*self.complete, "--json")
                self.assertEqual(result.returncode, code, result.stderr)
                self.assertEqual(json.loads(result.stdout)["devices"]["gpu-0"]["remaining_bytes"], remaining)

    def test_mixed_cache_types(self) -> None:
        entries = [(key, tag, 1 if key in ("llama.attention.head_count", "llama.attention.head_count_kv") else value)
                   for key, tag, value in dense_entries()]
        self.gguf.write_bytes(gguf(entries, [("token_embd.weight", (32, 8), 1, 0)]).data)
        result = self.run_fit(*self.complete, "--kv-type", "q8_0", "--kv-value-type", "q4_0", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        parts = json.loads(result.stdout)["devices"]["gpu-0"]["components_bytes"]
        self.assertEqual(parts["weights_bytes"], 512)
        self.assertEqual(parts["kv_bytes"], 156)

    def test_multiple_shards_and_incomplete_set(self) -> None:
        common = [("split.count", 2, 2), ("split.tensors.count", 5, 2)]
        self.gguf.write_bytes(gguf(dense_entries() + common + [("split.no", 2, 0)],
                                  [("token_embd.weight", (32, 8), 1, 0)]).data)
        second = self.directory / "second.gguf"
        second.write_bytes(gguf(common + [("split.no", 2, 1)], [("output_norm.weight", (32,), 0, 0)]).data)
        missing = self.run_fit(*self.complete, "--json")
        self.assertEqual(missing.returncode, 3, missing.stderr)
        self.assertIn("incomplete_shards", json.loads(missing.stdout)["reasons"][0])
        result = self.run_fit(*self.complete, "--shard", str(second), "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["devices"]["gpu-0"]["required_bytes"], 1344)
        self.assertEqual(len(report["assignments"]), 2)

    def test_split_prefixes_reconcile_each_declared_size(self) -> None:
        common = [("split.count", 2, 2), ("split.tensors.count", 5, 2)]
        first = gguf(dense_entries() + common + [("split.no", 2, 0)],
                     [("token_embd.weight", (32, 8), 20, 0)])
        second = gguf(common + [("split.no", 2, 1), ("general.alignment", 4, 64)],
                      [("synthetic.weight", (128,), 143, 0)], alignment=64)
        self.gguf.write_bytes(first.data[:first.directory_end])
        second_path = self.directory / "second.head"
        second_path.write_bytes(second.data[:second.directory_end])
        files = ["--gguf", str(second_path)]
        sizes = ["--file-bytes", str(len(first.data)), "--file-bytes", str(second.data_offset + 64)]
        result = self.run_fit(*files, *sizes, *self.complete, "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["devices"]["gpu-0"]["components_bytes"]["weights_bytes"], 224)
        bad_count = self.run_fit(*files, *sizes[:2])
        self.assertEqual(bad_count.returncode, 2)
        self.assertIn("one --file-bytes for each --gguf", bad_count.stderr)
        wrong_size = self.run_fit(*files, *sizes[:2], "--file-bytes", str(len(second.data) + 1))
        self.assertEqual(wrong_size.returncode, 2)
        self.assertIn("GGUF input 2", wrong_size.stderr)
        self.assertIn("final alignment", wrong_size.stderr)

    def test_storage_opt_in_by_input_shard_or_glob_with_host_page_cache(self) -> None:
        split = [("split.count", 2, 2), ("split.tensors.count", 5, 3)]
        # Supply the shard whose GGUF split.no is 1 first on the command line.
        self.gguf.write_bytes(gguf(split + [("split.no", 2, 1)], [
            ("engram.lookup.weight", (32, 257), 1, 0), ("index.weight", (1,), 1, 16448),
        ]).data)
        second = self.directory / "core.gguf"
        second.write_bytes(gguf(dense_entries() + split + [("split.no", 2, 0)], [
            ("token_embd.weight", (32, 8), 1, 0),
        ]).data)
        args = (*self.complete, "--gguf", str(second))
        baseline = self.run_fit(*args, "--json")
        self.assertEqual(baseline.returncode, 1, baseline.stderr)
        self.assertNotIn("storage", json.loads(baseline.stdout)["devices"])

        shard_args = (*args, "--storage-shard", "1")
        result = self.run_fit(*shard_args, "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        devices = report["devices"]
        self.assertIn("engine_mmap_storage_assumed", report["assumptions"])
        self.assertEqual(devices["storage"]["components_bytes"], {"weights_bytes": 16450})
        self.assertIsNone(devices["storage"]["budget_bytes"])
        self.assertIsNone(devices["storage"]["decision"])
        self.assertIsNone(devices["storage"]["persistent_bytes"])
        self.assertEqual(devices["gpu-0"]["components_bytes"]["weights_bytes"], 512)
        self.assertEqual(devices["gpu-0"]["components_bytes"]["kv_bytes"], 192)
        self.assertEqual(devices["host"]["peak_bytes"], 0)
        self.assertEqual(devices["host"]["components_bytes"]["page_cache_bytes"], 0)
        self.assertEqual({row["name"]: (row["device"], row["resident_bytes"], row["storage_bytes"])
                          for row in report["assignments"]}, {
                              "engram.lookup.weight": ("storage", 0, 16448), "index.weight": ("storage", 0, 2),
                              "token_embd.weight": ("gpu-0", 512, 0),
                          })

        glob = self.run_fit(*args, "--storage-pattern", "engram.*", "--host-page-cache-bytes", "8192", "--json")
        self.assertEqual(glob.returncode, 0, glob.stderr)
        devices = json.loads(glob.stdout)["devices"]
        self.assertEqual(devices["storage"]["components_bytes"]["weights_bytes"], 16448)
        self.assertEqual(devices["gpu-0"]["components_bytes"]["weights_bytes"], 544)
        self.assertEqual(devices["host"]["components_bytes"]["page_cache_bytes"], 8192)
        self.assertEqual(devices["host"]["remaining_bytes"], 0)
        over = self.run_fit(*shard_args, "--host-page-cache-bytes", "8193", "--json")
        self.assertEqual(over.returncode, 1, over.stderr)
        self.assertEqual(json.loads(over.stdout)["devices"]["host"]["remaining_bytes"], -1)

        table = self.run_fit(*shard_args, "--host-page-cache-bytes", "11")
        self.assertEqual(table.returncode, 0, table.stderr)
        storage_row, = [line for line in table.stdout.splitlines() if line.startswith("storage ")]
        self.assertEqual(storage_row.split(), ["storage", "16450", *(["n/a"] * 6)])
        self.assertIn("Host page-cache allowance: 11 bytes (uncalibrated)", table.stdout)
        self.assertIn("engine_mmap_storage_assumed", table.stdout)
        for index in ("0", "3"):
            invalid = self.run_fit(*args, "--storage-shard", index)
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("1-based position", invalid.stderr)

    def test_unknown_hybrid_reports_split_weights_and_unresolved_kv(self) -> None:
        common = [("split.count", 2, 2), ("split.tensors.count", 5, 2)]
        first = gguf(common + [("general.architecture", 8, "synthetic-hybrid"), ("split.no", 2, 0)],
                     [("synthetic.weights", (64, 2), 40, 0)])
        second = gguf(common + [("split.no", 2, 1)], [("synthetic.state", (128, 2), 149, 0)])
        self.gguf.write_bytes(first.data[:first.directory_end])
        second_path = self.directory / "second.head"
        second_path.write_bytes(second.data[:second.directory_end])
        result = self.run_fit(*self.complete, "--gguf", str(second_path), "--file-bytes", str(len(first.data)),
                              "--file-bytes", str(len(second.data)), "--storage-shard", "2", "--json")
        self.assertEqual(result.returncode, 3, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["reasons"], ["unsupported_architecture_kv"])
        self.assertEqual(report["decision"], "incomplete")
        self.assertEqual(report["gguf_tensor_bytes_by_shard"], {"shard-0": 72, "shard-1": 116})
        self.assertEqual(report["devices"]["storage"]["components_bytes"]["weights_bytes"], 116)
        self.assertIn("engine_mmap_storage_assumed", report["assumptions"])
        self.assertIsNone(report["devices"]["gpu-0"]["components_bytes"]["kv_bytes"])
        self.assertIsNone(report["devices"]["gpu-0"]["peak_bytes"])

    def test_expert_offload_host_peak(self) -> None:
        self.profile.write_text(self.profile_text.replace("host_ram_budget_bytes = 8192", "host_ram_budget_bytes = 16384"), encoding="utf-8")
        self.gguf.write_bytes(gguf(qwen3_entries(), [
            ("token_embd.weight", (32, 2), 30, 0),
            ("blk.0.ffn_down_exps.weight", (256, 32, 2), 12, 128),
            ("output_norm.weight", (32,), 30, 9344),
        ]).data)
        result = self.run_fit(*self.complete, "--context", "2", "--offload-experts", "all",
                              "--host-pinned-bytes", "16", "--host-loading-bytes", "32",
                              "--gpu-staging-bytes", "gpu-0=8", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["devices"]["host"]["peak_bytes"], 9264)
        self.assertEqual(report["devices"]["gpu-0"]["required_bytes"], 840)
        self.assertEqual(sum(item["device"] == "host" for item in report["assignments"]), 1)

    def test_mtp_supplied_bytes_on_off_and_unknown(self) -> None:
        unknown = self.run_fit(*self.complete, "--mtp", "on", "--json")
        self.assertEqual(unknown.returncode, 3, unknown.stderr)
        result = self.run_fit(*self.complete, "--mtp", "on", "--speculative-tokens", "2",
                              "--mtp-weight-bytes", "20", "--mtp-head-kv-bytes", "30",
                              "--mtp-draft-bytes-per-token", "4", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["kv_context_tokens"], 5)
        self.assertEqual(report["devices"]["gpu-0"]["required_bytes"], 2394)
        for extra, weight in (([], 20), (["--unload-mtp-heads"], 0)):
            with self.subTest(extra=extra):
                off = self.run_fit(*self.complete, "--mtp", "off", "--mtp-weight-bytes", "20", *extra, "--json")
                self.assertEqual(off.returncode, 0, off.stderr)
                self.assertEqual(json.loads(off.stdout)["devices"]["gpu-0"]["components_bytes"]["mtp_extra_weights_bytes"], weight)

    def test_explicit_two_gpu_layer_split_and_overlap_error(self) -> None:
        second_gpu = "[[gpus]]" + self.profile_text.split("[[gpus]]")[1].replace('id = "gpu-0"', 'id = "gpu-1"')
        self.profile.write_text(self.profile_text + "\n" + second_gpu, encoding="utf-8")
        extra = [*self.complete, "--workspace-bytes", "gpu-1=0", "--allocator-bytes", "gpu-1=0"]
        result = self.run_fit(*extra, "--layer-device", "0=gpu-1", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["devices"]["gpu-0"]["peak_bytes"], 928)
        self.assertEqual(report["devices"]["gpu-1"]["peak_bytes"], 768)
        bad = self.run_fit(*extra, "--layer-device", "0=gpu-1", "--layer-device", "0=gpu-0")
        self.assertEqual(bad.returncode, 2)
        self.assertIn("overlap", bad.stderr)

    def test_unresolved_metadata_and_bad_inputs_have_no_tracebacks(self) -> None:
        for arguments in (("--context", "-1"), ("--concurrency", "0"),
                          ("--workspace-bytes", "gpu-0=invalid"), ("--workspace-bytes", "absent=0"),
                          ("--offload-experts", "5-6"), ("--device", "absent")):
            with self.subTest(arguments=arguments):
                result = self.run_fit(*self.complete, *arguments)
                self.assertEqual(result.returncode, 2)
                self.assertNotIn("Traceback", result.stderr)
        self.gguf.write_bytes(b"GGUF")
        broken = self.run_fit(*self.complete, "--json")
        self.assertEqual(broken.returncode, 2)
        self.assertIn("truncated", broken.stderr)
        self.gguf.write_bytes(gguf([("general.architecture", 8, "synthetic-unknown")],
                                  [("token_embd.weight", (32, 8), 1, 0)]).data)
        unknown = self.run_fit(*self.complete, "--json")
        self.assertEqual(unknown.returncode, 3, unknown.stderr)
        report = json.loads(unknown.stdout)
        self.assertIn("unsupported_architecture", report["reasons"][0])
        self.assertTrue(all(item["remaining_bytes"] is None for item in report["devices"].values()))
        # A recognized base architecture with an unknown native MTP layout must
        # not be made to pass by ignoring its head metadata, even with MTP off.
        self.gguf.write_bytes(gguf(dense_entries() + [("llama.nextn_predict_layers", 4, 1)],
                                  [("token_embd.weight", (32, 8), 1, 0)]).data)
        native_mtp = self.run_fit(*self.complete, "--mtp", "off", "--json")
        self.assertEqual(native_mtp.returncode, 3, native_mtp.stderr)
        self.assertIn("unsupported_mtp_layout", json.loads(native_mtp.stdout)["reasons"][0])
