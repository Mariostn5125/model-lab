"""Offline byte reconciliation of published GGUF sizes and tensor directories."""

from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile
import unittest

from modellab.cli import main
from modellab.domain import ValidationError
from modellab.fit import account_weights
from modellab.golden import GoldenRecord, extract_golden
from modellab.metadata import normalize_gguf, read_gguf
from modellab.metadata.gguf import GGUFMetadata
from tests.test_metadata_gguf import dense_entries, gguf

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "fixtures" / "golden"
RECORD_KEYS = {
    "schema_version", "fixture_id", "architecture", "revision", "artifact_sha256",
    "file_bytes", "data_offset", "alignment", "tensors",
}
TENSOR_KEYS = {"name", "shape", "ggml_type", "offset"}

# Geometry needed by the architecture normalizer. These numeric test inputs
# are separate from the extracted tensor directories and shared by each family.
GEOMETRY = {
    "llama": {
        "block_count": 32, "context_length": 131072, "embedding_length": 4096,
        "feed_forward_length": 14336, "attention.head_count": 32, "attention.head_count_kv": 8,
    },
    "qwen3moe": {
        "block_count": 48, "context_length": 40960, "embedding_length": 2048,
        "feed_forward_length": 6144, "attention.head_count": 32, "attention.head_count_kv": 4,
        "attention.key_length": 128, "attention.value_length": 128,
        "expert_count": 128, "expert_used_count": 8, "expert_feed_forward_length": 768,
    },
}
# Observed metadata offset and publisher-reported full size, in bytes.
REFERENCE_SIZES = {
    "dense-q4-k-m": (7840928, 4920739232),
    "dense-q6-k": (7840928, 6596011424),
    "dense-q8-0": (7840928, 8540775840),
    "moe-q4-k-m": (5969408, 18556685824),
    "moe-q8-0": (5969408, 32483931648),
}


def rebuild_directory(record: GoldenRecord) -> GGUFMetadata:
    """Rebuild a metadata-only prefix using public shapes and test geometry."""
    family = record["architecture"]
    alignment = record["alignment"]
    entries = [("general.architecture", 8, family), ("general.alignment", 4, alignment)]
    entries.extend((f"{family}.{key}", 4, value) for key, value in GEOMETRY[family].items())
    directory = gguf(entries, [(row["name"], tuple(row["shape"]), row["ggml_type"], row["offset"])
                               for row in record["tensors"]], alignment=alignment, payload=False)
    span = record["file_bytes"] - record["data_offset"]
    return read_gguf(BytesIO(directory.data[:directory.directory_end]), declared_file_size=directory.data_offset + span)


class PublishedGoldenTests(unittest.TestCase):
    def test_public_inventory_reconciles_exactly(self) -> None:
        files = sorted(GOLDEN.glob("*.json"))
        self.assertEqual({path.stem for path in files}, REFERENCE_SIZES.keys())
        self.assertLess(sum(path.stat().st_size for path in files), 2_000_000)
        for path in files:
            with self.subTest(fixture=path.stem):
                record: GoldenRecord = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(record.keys(), RECORD_KEYS)
                self.assertEqual(record["schema_version"], 1)
                self.assertEqual(record["fixture_id"], path.stem)
                self.assertEqual((record["data_offset"], record["file_bytes"]), REFERENCE_SIZES[path.stem])
                self.assertEqual(record["data_offset"] % record["alignment"], 0)
                self.assertTrue(all(row.keys() == TENSOR_KEYS for row in record["tensors"]))
                metadata = rebuild_directory(record)
                model, quantization = normalize_gguf(
                    metadata, model_id=path.stem, revision=record["revision"], quantization_id=path.stem,
                    artifact_revision=record["revision"], artifact_digest=record["artifact_sha256"],
                )
                expected_geometry = ("llama", 8030261312, 8030261312) if path.stem.startswith("dense-") else (
                    "qwen3_moe", 30532122624, 3353032704,
                )
                self.assertEqual((model.architecture, model.total_parameters, model.active_parameters), expected_geometry)

                alignment = record["alignment"]
                end = inter_tensor_padding = 0
                for item in sorted(metadata.tensors, key=lambda tensor: tensor.offset):
                    self.assertEqual(item.offset % alignment, 0)
                    self.assertGreaterEqual(item.offset, end)
                    padding = item.offset - end
                    self.assertEqual(padding, (-end) % alignment)
                    inter_tensor_padding += padding
                    end = item.offset + item.stored_bytes
                tail = record["file_bytes"] - record["data_offset"] - end
                self.assertIn(tail, (0, (-end) % alignment))
                self.assertEqual(record["data_offset"] + end + tail, record["file_bytes"])
                # These specific artifacts use no inter-tensor or final padding.
                self.assertEqual((inter_tensor_padding, tail), (0, 0))

                weights = account_weights(model.tensors, quantization.tensors)
                self.assertEqual({tensor.tensor_name: tensor.bytes.stored_bytes for tensor in weights.tensors},
                                 {item.name: item.stored_bytes for item in metadata.tensors})
                span = record["file_bytes"] - record["data_offset"] - tail
                self.assertEqual(weights.total.stored_bytes, span - inter_tensor_padding)

    def test_extract_cli_projects_only_public_fields(self) -> None:
        entries = dense_entries() + [("tokenizer.ggml.tokens", 9, (8, ["synthetic-tokenizer-canary"])),
                                      ("general.description", 8, "synthetic-metadata-canary")]
        fixture = gguf(entries, [("token_embd.weight", (32, 1), 1, 0)])
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            source = Path(folder) / "synthetic.head"
            output = Path(folder) / "synthetic.json"
            source.write_bytes(fixture.data[:fixture.directory_end])
            with redirect_stdout(StringIO()):
                code = main(["golden", "extract", "--header", str(source), "--out", str(output),
                             "--fixture-id", "synthetic-dense", "--file-bytes", str(len(fixture.data)),
                             "--revision", "a" * 40, "--artifact-sha256", "b" * 64])
            self.assertEqual(code, 0)
            raw = output.read_text(encoding="utf-8")
            self.assertNotIn("canary", raw)
            self.assertNotIn(str(source), raw)
            record = json.loads(raw)
            self.assertEqual(record.keys(), RECORD_KEYS)
            self.assertEqual(record["tensors"], [{"name": "token_embd.weight", "shape": [32, 1], "ggml_type": 1, "offset": 0}])
            self.assertEqual(record["data_offset"], fixture.data_offset)
            self.assertEqual(record["file_bytes"], len(fixture.data))
            self.assertEqual(record["artifact_sha256"], "b" * 64)
            self.assertEqual(source.read_bytes(), fixture.data[:fixture.directory_end])

    def test_extract_checks_exact_end_and_allows_final_alignment(self) -> None:
        fixture = gguf(dense_entries(), [("token_embd.weight", (32, 1), 2, 0)])
        header = fixture.data[:fixture.directory_end]
        settings = {"fixture_id": "synthetic-q4", "revision": "a" * 40, "artifact_sha256": "b" * 64}
        for size in (len(fixture.data), len(fixture.data) + 14):
            with self.subTest(file_bytes=size):
                self.assertEqual(extract_golden(BytesIO(header), file_bytes=size, **settings)["file_bytes"], size)
        with self.assertRaisesRegex(ValidationError, "final alignment"):
            extract_golden(BytesIO(header), file_bytes=len(fixture.data) + 1, **settings)

    def test_extract_cli_accepts_unknown_architecture_and_reconciles_split_sizes(self) -> None:
        common = [("split.count", 2, 2), ("split.tensors.count", 5, 2)]
        first = gguf(common + [("split.no", 2, 0), ("general.architecture", 8, "synthetic-hybrid")],
                     [("synthetic.trunk", (32, 3), 39, 0)])
        second = gguf(common + [("split.no", 2, 1), ("general.alignment", 4, 64)],
                      [("synthetic.state", (128,), 145, 0)], alignment=64)
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            first_path, second_path, output = (Path(folder) / name for name in ("first.head", "second.head", "split.json"))
            first_path.write_bytes(first.data[:first.directory_end])
            second_path.write_bytes(second.data[:second.directory_end])
            command = ["golden", "extract", "--fixture-id", "synthetic-split", "--revision", "a" * 40,
                       "--artifact-sha256", "b" * 64, "--out", str(output)]
            first_args = ["--header", str(first_path), "--file-bytes", str(len(first.data))]
            second_args = ["--header", str(second_path), "--file-bytes", str(second.data_offset + 64)]
            with redirect_stdout(StringIO()):
                self.assertEqual(main(command + second_args), 0)
                single = json.loads(output.read_text(encoding="utf-8"))
                self.assertEqual((single["split_index"], single["split_count"]), (1, 2))
                self.assertIsNone(single["architecture"])
                self.assertEqual(main(command + second_args + first_args), 0)
                combined = output.read_text(encoding="utf-8")
                self.assertEqual(main(command + first_args + second_args), 0)
                self.assertEqual(combined, output.read_text(encoding="utf-8"))
            record = json.loads(combined)
            self.assertEqual(record["architecture"], "synthetic-hybrid")
            self.assertEqual([(shard["split_index"], shard["data_offset"], shard["file_bytes"], shard["alignment"])
                              for shard in record["shards"]],
                             [(0, first.data_offset, len(first.data), 32),
                              (1, second.data_offset, second.data_offset + 64, 64)])
            self.assertEqual([shard["tensors"][0]["offset"] for shard in record["shards"]], [0, 0])
            for arguments, message in ((second_args[:2], "one --file-bytes for each --header"),
                                       (second_args[:-1] + [str(len(second.data) - 1)], "truncated GGUF tensor"),
                                       (second_args[:-1] + [str(len(second.data) + 1)], "final alignment"),
                                       (first_args, "duplicate GGUF split.no")):
                with self.subTest(message=message), redirect_stderr(StringIO()) as stderr:
                    with self.assertRaises(SystemExit) as failure:
                        main(command + first_args + arguments)
                    self.assertEqual(failure.exception.code, 2)
                    self.assertIn(message, stderr.getvalue())
                    self.assertEqual(output.read_text(encoding="utf-8"), combined)
