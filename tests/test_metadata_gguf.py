"""Tiny in-memory GGUF writer and adversarial metadata reader tests."""

from dataclasses import dataclass
from io import BytesIO
from math import prod
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from modellab.domain import Model, Quantization, ValidationError
from modellab.fit import account_weights
from modellab.metadata import UnresolvedMetadata, load_gguf, normalize_gguf, read_gguf
from modellab.metadata.gguf import GGUFError, GGUFLimits, gguf_weight_inventory


# Independent expected (elements, stored bytes) for the new block layouts.
NEW_TYPE_SIZES = {
    20: (32, 18), 23: (256, 136), 39: (32, 17), 40: (64, 36),
    143: (128, 28), 144: (128, 34), 145: (128, 26), 146: (128, 30),
    147: (128, 42), 148: (128, 50), 149: (128, 58),
}


def string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def value(kind: int, data: object) -> bytes:
    if kind == 8:
        return string(data)
    if kind == 9:
        subtype, entries = data
        return struct.pack("<IQ", subtype, len(entries)) + b"".join(value(subtype, entry) for entry in entries)
    formats = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
               7: "B", 10: "Q", 11: "q", 12: "d"}
    return struct.pack("<" + formats[kind], data)


@dataclass
class SyntheticGGUF:
    data: bytes
    directory_end: int
    data_offset: int


def gguf(entries: list[tuple[str, int, object]],
         tensors: list[tuple[str, tuple[int, ...], int, int]], *, version: int = 3,
         alignment: int = 32, payload: bool = True) -> SyntheticGGUF:
    header = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(entries))
    for key, kind, data in entries:
        header += string(key) + struct.pack("<I", kind) + value(kind, data)
    for name, shape, kind, offset in tensors:
        header += string(name) + struct.pack("<I", len(shape))
        header += b"".join(struct.pack("<Q", size) for size in shape)
        header += struct.pack("<IQ", kind, offset)
    directory_end = len(header)
    data_offset = (directory_end + alignment - 1) // alignment * alignment
    data = header + bytes(data_offset - directory_end)
    if payload:
        # Independent fixture byte sizes, never imported from the reader's table.
        sizes = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20),
                 6: (32, 22), 7: (32, 24), 8: (32, 34), 10: (256, 84),
                 11: (256, 110), 12: (256, 144), 13: (256, 176),
                 14: (256, 210), 15: (256, 292), 30: (1, 2)} | NEW_TYPE_SIZES
        end = max((offset + prod(shape) // sizes[kind][0] * sizes[kind][1]
                   for _, shape, kind, offset in tensors), default=0)
        if end > 65536:
            raise AssertionError("test fixtures must remain small")
        data += bytes(end)
    return SyntheticGGUF(data, directory_end, data_offset)


def dense_entries(prefix: str = "llama") -> list[tuple[str, int, object]]:
    return [
        ("general.architecture", 8, prefix), (prefix + ".block_count", 4, 1),
        (prefix + ".embedding_length", 4, 32), (prefix + ".attention.head_count", 4, 4),
        (prefix + ".attention.head_count_kv", 4, 2),
        (prefix + ".feed_forward_length", 4, 64), (prefix + ".context_length", 4, 4096),
    ]


def dense_file(*, version: int = 3) -> SyntheticGGUF:
    return gguf(dense_entries(), [
        ("token_embd.weight", (32, 8), 1, 0),
        ("blk.0.attn_q.weight", (32, 32), 2, 512),
        ("output_norm.weight", (32,), 0, 1088),
        ("output.weight", (32, 8), 8, 1216),
    ], version=version)


def normalized(data: bytes) -> tuple[Model, Quantization]:
    return normalize_gguf(read_gguf(BytesIO(data)), model_id="synthetic-model",
                          revision="synthetic-model-v1", quantization_id="synthetic-quantization",
                          artifact_revision="synthetic-quantization-v1", artifact_digest="synthetic-artifact-digest")


class DirectoryOnlyStream(BytesIO):
    def __init__(self, fixture: SyntheticGGUF) -> None:
        super().__init__(fixture.data)
        self.directory_end = fixture.directory_end
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        if size < 0 or self.tell() + size > self.directory_end:
            raise AssertionError("reader attempted to read padding or tensor payload")
        self.bytes_read += size
        return super().read(size)


class GGUFMetadataTests(unittest.TestCase):
    def test_new_storage_layouts_account_without_architecture_geometry(self) -> None:
        entries = [("general.architecture", 8, "synthetic-hybrid")]
        for kind, (block, stored) in NEW_TYPE_SIZES.items():
            with self.subTest(kind=kind):
                fixture = gguf(entries, [("synthetic.weight", (block * 2, 3), kind, 0)])
                directory = read_gguf(DirectoryOnlyStream(fixture))
                tensors, storage = gguf_weight_inventory(directory)
                weights = account_weights(tensors, storage)
                self.assertEqual(tensors[0].shape, [3, block * 2])
                self.assertEqual(storage[0].block_elements, block)
                self.assertFalse(storage[0].unquantized)
                self.assertEqual(weights.tensors[0].blocks, 6)
                self.assertEqual(directory.tensors[0].stored_bytes, 6 * stored)
                self.assertEqual(weights.total.stored_bytes, 6 * stored)
                if kind >= 143:
                    self.assertEqual((storage[0].block_bytes, storage[0].overhead_bytes), (stored, 0))
                invalid = gguf(entries, [("synthetic.weight", (block - 1, block), kind, 0)])
                with self.assertRaisesRegex(GGUFError, "row is not divisible"):
                    read_gguf(DirectoryOnlyStream(invalid))

    def test_declared_size_validates_tensor_ranges_but_not_truncated_metadata(self) -> None:
        fixture = dense_file()
        prefix = fixture.data[:fixture.directory_end]
        stream = BytesIO(prefix)
        metadata = read_gguf(stream, declared_file_size=len(fixture.data))
        self.assertEqual(metadata, read_gguf(BytesIO(fixture.data)))
        self.assertEqual(stream.tell(), fixture.directory_end)
        with self.assertRaisesRegex(GGUFError, "truncated"):
            read_gguf(BytesIO(prefix))
        with self.assertRaisesRegex(GGUFError, "truncated GGUF tensor data range"):
            read_gguf(BytesIO(prefix), declared_file_size=len(fixture.data) - 1)
        with self.assertRaisesRegex(GGUFError, "truncated"):
            read_gguf(BytesIO(prefix[:-1]), declared_file_size=len(fixture.data))
        for invalid_size in (True, len(prefix) - 1, 2**63):
            with self.subTest(declared_file_size=invalid_size), self.assertRaisesRegex(GGUFError, "declared"):
                read_gguf(BytesIO(prefix), declared_file_size=invalid_size)

    def test_expanded_types_have_exact_spans_without_payload_reads(self) -> None:
        # A [2, 256] logical matrix: two contiguous rows of 256 elements.
        cases = ((30, "bf16", 1024), (3, "q4_1", 320),
                 (6, "q5_0", 352), (7, "q5_1", 384),
                 (10, "q2_k", 168), (11, "q3_k", 220),
                 (12, "q4_k", 288), (13, "q5_k", 352),
                 (14, "q6_k", 420), (15, "q8_k", 584))
        for kind, storage_type, expected in cases:
            with self.subTest(kind=kind):
                entries = [(key, tag, 256 if key == "llama.embedding_length" else value)
                           for key, tag, value in dense_entries()]
                fixture = gguf(entries, [("token_embd.weight", (256, 2), kind, 0)])
                parsed = read_gguf(DirectoryOnlyStream(fixture))
                self.assertEqual(parsed.tensors[0].stored_bytes, expected)
                _, quantization = normalized(fixture.data)
                self.assertEqual(quantization.tensors[0].storage_type, storage_type)
        for kind in (16, 17, 18, 19, 21, 22, 29, 38, 41, 99, 142, 150):
            with self.subTest(unsupported_kind=kind):
                fixture = gguf([], [("unsupported", (256,), kind, 0)], payload=False)
                with self.assertRaisesRegex(GGUFError, "unsupported GGML tensor type"):
                    read_gguf(BytesIO(fixture.data))
        for kind in (10, 11, 12, 13, 14, 15):
            with self.subTest(invalid_row_type=kind):
                fixture = gguf([], [("bad-row", (128, 2), kind, 0)], payload=False)
                with self.assertRaisesRegex(GGUFError, "block size"):
                    read_gguf(BytesIO(fixture.data))

    def test_exact_descriptors_and_no_payload_reads(self) -> None:
        for version in (2, 3):
            with self.subTest(version=version):
                fixture = dense_file(version=version)
                stream = DirectoryOnlyStream(fixture)
                metadata = read_gguf(stream)
                self.assertEqual(stream.bytes_read, fixture.directory_end)
                self.assertEqual(stream.tell(), fixture.directory_end)
                self.assertFalse(stream.closed)
                self.assertEqual(metadata.version, version)
                self.assertEqual(metadata.values["general.architecture"], "llama")
                self.assertEqual(metadata.directory_end, fixture.directory_end)
                self.assertEqual(metadata.data_offset, fixture.data_offset)
                self.assertEqual(metadata.file_size, len(fixture.data))
                self.assertEqual([(t.name, t.shape, t.ggml_type, t.offset, t.stored_bytes) for t in metadata.tensors], [
                    ("token_embd.weight", (32, 8), 1, 0, 512),
                    ("blk.0.attn_q.weight", (32, 32), 2, 512, 576),
                    ("output_norm.weight", (32,), 0, 1088, 128),
                    ("output.weight", (32, 8), 8, 1216, 272),
                ])

    def test_existing_domain_records_and_storage_layouts(self) -> None:
        model, quantization = normalized(dense_file().data)
        self.assertEqual(model.tensors[0].shape, [8, 32])
        self.assertEqual(model.total_parameters, 1568)
        self.assertEqual(model.active_parameters, 1568)
        self.assertEqual(model.layers[0].kv_heads, 2)
        self.assertEqual(model.layers[0].key_dimension, 8)
        self.assertEqual(model.context_limit_tokens, 4096)
        self.assertEqual(quantization.model_id, model.id)
        self.assertEqual([tensor.storage_type for tensor in quantization.tensors], ["f16", "q4_0", "f32", "q8_0"])
        self.assertEqual([(t.block_bytes, t.overhead_bytes) for t in quantization.tensors], [(2, 0), (16, 2), (4, 0), (32, 2)])
        self.assertEqual(quantization.artifact_digest, "synthetic-artifact-digest")
        self.assertNotEqual(model.metadata_digest, quantization.artifact_digest)
        self.assertIsNone(quantization.published_tensor_bytes)
        self.assertIsNone(quantization.published_file_bytes)
        self.assertEqual(Model.from_json(model.to_json()), model)
        self.assertEqual(Quantization.from_json(quantization.to_json()), quantization)

    def test_moe_observed_tensor_inventory(self) -> None:
        entries = dense_entries("qwen2moe") + [
            ("qwen2moe.expert_count", 4, 4), ("qwen2moe.expert_used_count", 4, 2),
            ("qwen2moe.expert_feed_forward_length", 4, 16),
            ("qwen2moe.expert_shared_feed_forward_length", 4, 8),
        ]
        fixture = gguf(entries, [
            ("token_embd.weight", (32, 8), 1, 0),
            ("blk.0.ffn_gate_exps.weight", (32, 16, 4), 1, 512),
            ("blk.0.ffn_up_shexp.weight", (32, 8), 1, 4608),
            ("output_norm.weight", (32,), 0, 5120),
        ])
        model, _ = normalized(fixture.data)
        self.assertEqual(model.architecture, "qwen2_moe")
        self.assertEqual(model.layers[0].expert_count, 4)
        self.assertEqual(model.layers[0].active_experts, 2)
        self.assertEqual(model.tensors[1].shape, [4, 16, 32])
        self.assertEqual(model.tensors[1].role, "expert")
        self.assertEqual(model.tensors[2].role, "shared_expert")
        self.assertEqual(model.total_parameters, 2592)
        self.assertEqual(model.active_parameters, 1568)

    def test_scalar_and_array_metadata_types(self) -> None:
        entries = [("unsigned-byte", 0, 255), ("signed-byte", 1, -2),
                   ("unsigned-short", 2, 65535), ("signed-short", 3, -300),
                   ("unsigned-int", 4, 2**32 - 1), ("signed-int", 5, -40000),
                   ("float", 6, 1.5), ("boolean", 7, True), ("text", 8, "synthetic"),
                   ("unsigned-long", 10, 2**64 - 1), ("signed-long", 11, -2**63),
                   ("double", 12, 2.5), ("strings", 9, (8, ["", "synthetic"])),
                   ("numbers", 9, (4, [1, 2, 3])), ("empty", 9, (0, []))]
        metadata = read_gguf(BytesIO(gguf(entries, []).data))
        for key, kind, original in entries:
            with self.subTest(key=key):
                self.assertEqual(metadata.values[key], original[1] if kind == 9 else original)
        self.assertIs(metadata.values["boolean"], True)

    def test_every_truncation_before_directory_and_data_end(self) -> None:
        fixture = dense_file()
        for cut in list(range(fixture.directory_end)) + [fixture.data_offset - 1, fixture.data_offset, len(fixture.data) - 1]:
            with self.subTest(cut=cut):
                with self.assertRaises(GGUFError):
                    read_gguf(BytesIO(fixture.data[:cut]))

    def test_header_magic_version_byte_order_and_counts(self) -> None:
        for header, message in (
            (b"NOPE" + bytes(20), "magic"),
            (b"GGUF" + struct.pack("<IQQ", 1, 0, 0), "version"),
            (b"GGUF" + struct.pack("<IQQ", 4, 0, 0), "version"),
            (b"GGUF" + struct.pack(">IQQ", 3, 0, 0), "version"),
            (b"GGUF" + struct.pack("<IQQ", 3, 2**64 - 1, 0), "count"),
            (b"GGUF" + struct.pack("<IQQ", 3, 0, 2**64 - 1), "count"),
        ):
            with self.subTest(message=message, header=header):
                with self.assertRaisesRegex(GGUFError, message):
                    read_gguf(BytesIO(header))

    def test_length_array_and_total_metadata_limits(self) -> None:
        header = b"GGUF" + struct.pack("<IQQ", 3, 0, 1)
        with self.assertRaisesRegex(GGUFError, "length limit"):
            read_gguf(BytesIO(header + struct.pack("<Q", 2**64 - 1)))
        array = header + string("array") + struct.pack("<IIQ", 9, 0, 2**64 - 1)
        with self.assertRaisesRegex(GGUFError, "element limit"):
            read_gguf(BytesIO(array))
        fixture = gguf([("a", 9, (4, [1, 2])), ("b", 9, (4, [3, 4]))], [])
        with self.assertRaisesRegex(GGUFError, "element limit"):
            read_gguf(BytesIO(fixture.data), limits=GGUFLimits(array_elements=3))
        with self.assertRaisesRegex(GGUFError, "byte limit"):
            read_gguf(BytesIO(dense_file().data), limits=GGUFLimits(metadata_bytes=24))
        short_array = header + string("array") + struct.pack("<IIQ", 9, 10, 100)
        with self.assertRaisesRegex(GGUFError, "truncated or oversized"):
            read_gguf(BytesIO(short_array))

    def test_metadata_rejects_bad_types_duplicates_and_encoding(self) -> None:
        for entries, message in (
            ([("duplicate", 4, 1), ("duplicate", 4, 2)], "duplicate"),
            ([("invalid", 7, 2)], "boolean"),
            ([("invalid", 6, float("nan"))], "non-finite"),
            ([("nested", 9, (9, [(4, [1])]))], "array element"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(GGUFError, message):
                    read_gguf(BytesIO(gguf(entries, []).data))
        header = b"GGUF" + struct.pack("<IQQ", 3, 0, 1)
        for tail, message in ((struct.pack("<Q", 1) + b"\xff", "UTF-8"),
                              (string("key") + struct.pack("<I", 99), "value type")):
            with self.subTest(message=message):
                with self.assertRaisesRegex(GGUFError, message):
                    read_gguf(BytesIO(header + tail))

    def test_tensor_ranks_dimensions_spans_and_types(self) -> None:
        for shape, kind, offset, message in (
            ((), 1, 0, "rank"), ((1,) * 5, 1, 0, "rank"),
            ((0,), 1, 0, "dimension"), ((2**32,), 1, 0, "dimension"),
            ((2**32 - 1, 2**32 - 1), 1, 0, "element count overflow"),
            ((2**30, 2**30, 4), 0, 0, "byte span overflow"),
            ((31,), 2, 0, "block size"), ((32,), 99, 0, "GGML tensor type"),
            ((32,), 1, 1, "offset"), ((32,), 1, 2**64 - 1, "offset"),
            ((32,), 1, 2**63 - 32, "range overflow"),
        ):
            with self.subTest(shape=shape, kind=kind, offset=offset):
                fixture = gguf([], [("tensor", shape, kind, offset)], payload=False)
                with self.assertRaisesRegex(GGUFError, message):
                    read_gguf(BytesIO(fixture.data))

    def test_alignment_overlap_and_duplicate_names(self) -> None:
        for alignment in (0, 3, 2**21, True):
            with self.subTest(alignment=alignment):
                fixture = gguf([("general.alignment", 7 if alignment is True else 4, alignment)], [])
                with self.assertRaisesRegex(GGUFError, "alignment"):
                    read_gguf(BytesIO(fixture.data))
        for tensors, message in (
            ([("same", (32,), 1, 0), ("same", (32,), 1, 64)], "duplicate"),
            ([("one", (32,), 1, 0), ("two", (32,), 1, 32)], "overlapping"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(GGUFError, message):
                    read_gguf(BytesIO(gguf([], tensors).data))
        fixture = gguf([("general.alignment", 4, 64)], [("tensor", (32,), 1, 0)], alignment=64)
        self.assertEqual(read_gguf(BytesIO(fixture.data)).data_offset % 64, 0)

    def test_unknown_incomplete_or_conflicting_geometry_is_unresolved(self) -> None:
        tensor = [("token_embd.weight", (32, 8), 1, 0)]
        cases = [([("general.architecture", 8, "synthetic-unknown")], "unsupported_architecture"),
                 ([entry for entry in dense_entries() if entry[0] != "llama.attention.head_count_kv"], "missing_geometry"),
                 (dense_entries() + [("split.count", 2, 2)], "incomplete_shards"),
                 (dense_entries() + [("llama.nextn_predict_layers", 4, 1)], "unsupported_mtp_layout"),
                 (dense_entries() + [("llama.attention.value_length", 4, 16)], "unsupported_attention_geometry"),
                 (dense_entries() + [("llama.attention.sliding_window", 4, 16)], "unsupported_window_layout")]
        for entries, reason in cases:
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(UnresolvedMetadata, reason):
                    normalized(gguf(entries, tensor).data)
        with self.assertRaisesRegex(ValidationError, "embedding shape"):
            normalized(gguf(dense_entries(), [("token_embd.weight", (16, 8), 1, 0)]).data)
        with self.assertRaisesRegex(UnresolvedMetadata, "missing_tensors"):
            normalized(gguf(dense_entries(), []).data)

    def test_path_loader_and_metadata_digest_excludes_payload(self) -> None:
        fixture = dense_file()
        metadata = read_gguf(BytesIO(fixture.data))
        changed_payload = fixture.data[:-1] + b"\x01"
        self.assertEqual(read_gguf(BytesIO(changed_payload)).metadata_digest, metadata.metadata_digest)
        with TemporaryDirectory(dir=Path(__file__).parent, prefix="gguf-test-") as directory:
            path = Path(directory) / "synthetic.gguf"
            path.write_bytes(fixture.data)
            self.assertEqual(load_gguf(path), metadata)

    def test_seekability_and_limit_configuration(self) -> None:
        class NonSeekable(BytesIO):
            def seekable(self) -> bool:
                return False
        with self.assertRaisesRegex(GGUFError, "seekable"):
            read_gguf(NonSeekable(b"GGUF"))
        for size in (0, -1, True):
            with self.subTest(size=size):
                with self.assertRaises(ValueError):
                    GGUFLimits(metadata_bytes=size)
