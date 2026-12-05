"""Generated split GGUF inventories, independent file offsets and exact totals."""

from copy import deepcopy
from dataclasses import replace
from io import BytesIO
import unittest
from unittest.mock import patch

from modellab.domain import Model, Quantization, ValidationError
from modellab.fit import WeightBytes, account_weights
from modellab.metadata import normalize_gguf, read_gguf
from modellab.metadata.gguf import GGUFMetadata
from tests.test_metadata_gguf import DirectoryOnlyStream, dense_entries, dense_file, gguf


def shard_metadata() -> list[GGUFMetadata]:
    common = [("split.count", 2, 2), ("split.tensors.count", 5, 4)]
    first = gguf(dense_entries() + common + [("split.no", 2, 0)], [
        ("token_embd.weight", (32, 8), 1, 0),
    ])
    # Only the first shard carries architecture metadata, as real split sets can.
    second = gguf(common + [("split.no", 2, 1), ("general.alignment", 4, 64)], [
        ("blk.0.attn_q.weight", (32, 32), 2, 0),
        ("output_norm.weight", (32,), 0, 576),
        ("output.weight", (32, 8), 8, 704),
    ], alignment=64)
    return [read_gguf(DirectoryOnlyStream(first)), read_gguf(DirectoryOnlyStream(second))]


def normalize(shards: GGUFMetadata | list[GGUFMetadata], **kwargs: str) -> tuple[Model, Quantization]:
    return normalize_gguf(shards, model_id="synthetic-model", revision="synthetic-v1",
                          quantization_id="synthetic-quantization", artifact_revision="synthetic-q-v1",
                          artifact_digest="synthetic-complete-artifact-set", **kwargs)


class ShardMetadataTests(unittest.TestCase):
    def test_complete_set_is_order_independent_and_preserves_sources(self) -> None:
        shards = shard_metadata()
        original = deepcopy(shards)
        model, quantization = normalize(shards)
        self.assertEqual(normalize(list(reversed(shards))), (model, quantization))
        self.assertEqual(shards, original)
        self.assertEqual(model.total_parameters, 1568)
        self.assertEqual(model.layers[0].kv_heads, 2)
        self.assertEqual([item.shard_id for item in quantization.tensors], ["shard-0", "shard-1", "shard-1", "shard-1"])
        self.assertEqual([item.alignment_bytes for item in quantization.tensors], [32, 64, 64, 64])
        result = account_weights(model.tensors, quantization.tensors)
        self.assertEqual(result.total.stored_bytes, 1488)
        self.assertEqual(result.total.padding_bytes, 48)
        self.assertEqual(result.total.allocated_bytes, 1536)
        self.assertEqual(result.by_shard["shard-0"], WeightBytes(512, 0, 0))
        self.assertEqual(result.by_shard["shard-1"], WeightBytes(896, 80, 48))
        self.assertEqual(quantization.artifact_digest, "synthetic-complete-artifact-set")
        self.assertNotEqual(model.metadata_digest, shards[0].metadata_digest)
        self.assertNotEqual(model.metadata_digest, shards[1].metadata_digest)

    def test_incomplete_missing_or_duplicate_split_indices(self) -> None:
        first, second = shard_metadata()
        cases = [([], "incomplete_shards"), ([first], "incomplete_shards"),
                 ([first, first], "duplicate GGUF split.no")]
        for key, value in (("split.count", 3), ("split.count", True), ("split.no", -1),
                           ("split.no", 2), ("split.no", True), ("split.no", 0),
                           ("split.tensors.count", 5), ("split.tensors.count", True)):
            modified = replace(second, values={**second.values, key: value})
            cases.append(([first, modified], "duplicate GGUF split.no" if key == "split.no" and type(value) is int and value == 0
                          else "incomplete_shards"))
        for key in ("split.count", "split.no"):
            values = dict(second.values)
            del values[key]
            cases.append(([first, replace(second, values=values)], "incomplete_shards"))
        for shards, message in cases:
            with self.subTest(message=message, shards=shards):
                with self.assertRaisesRegex(ValidationError, message):
                    normalize(shards)
        with self.assertRaisesRegex(ValidationError, "incomplete_shards"):
            normalize(first)

    def test_duplicate_tensors_conflicts_and_combined_limit(self) -> None:
        first, second = shard_metadata()
        duplicate = replace(second, tensors=(first.tensors[0], *second.tensors[1:]))
        with self.assertRaisesRegex(ValidationError, "duplicate GGUF tensor name across shards"):
            normalize([first, duplicate])
        for key, value in (("general.architecture", "qwen3moe"), ("llama.context_length", 2048),
                           ("llama.block_count", True)):
            with self.subTest(key=key):
                conflicting = replace(second, values={**second.values, key: value})
                with self.assertRaisesRegex(ValidationError, "conflicting GGUF shard metadata"):
                    normalize([first, conflicting])
        with patch("modellab.metadata.gguf.MAX_TENSORS", 3):
            with self.assertRaisesRegex(ValidationError, "combined GGUF tensor count"):
                normalize([first, second])
        with self.assertRaisesRegex(ValidationError, "shard_id override"):
            normalize([first, second], shard_id="synthetic-shard")

    def test_repeated_common_metadata_and_optional_total(self) -> None:
        first, second = shard_metadata()
        # Repeated global metadata is allowed when identical; total count is optional.
        second_values = {**first.values, **second.values}
        first_values = dict(first.values)
        del first_values["split.tensors.count"]
        del second_values["split.tensors.count"]
        model, _ = normalize([replace(first, values=first_values), replace(second, values=second_values)])
        self.assertEqual(model.total_parameters, 1568)

    def test_single_file_behavior_and_custom_shard_id_are_preserved(self) -> None:
        metadata = read_gguf(BytesIO(dense_file().data))
        self.assertEqual(normalize(metadata), normalize([metadata]))
        model, quantization = normalize(metadata, shard_id="synthetic-single")
        self.assertEqual(model.metadata_digest, metadata.metadata_digest)
        self.assertTrue(all(item.shard_id == "synthetic-single" for item in quantization.tensors))
