"""Mutate synthetic directories, including ones rebuilt from golden records."""

from io import BytesIO
import json
from random import Random
import struct

from modellab.metadata.gguf import GGUFError, GGUFLimits, read_gguf
from tests.fuzz.support import FuzzTest, iterations
from tests.test_golden import GEOMETRY, GOLDEN
from tests.test_metadata_gguf import dense_entries, gguf

LIMITS = GGUFLimits(metadata_bytes=64 * 1024, array_elements=1024)
MAX_FIELD = 2**64 - 1


def fixture():
    entries = dense_entries() + [("synthetic.array", 9, (8, ["sample", "fuzz café"]))]
    return gguf(entries, [("token_embd.weight", (32, 2), 1, 0), ("output.weight", (32, 2), 2, 128)], payload=False)


class GGUFFuzz(FuzzTest):
    def assert_bounded(self, data: bytes, full_size: int) -> None:
        stream = BytesIO(data)
        try:
            result = read_gguf(stream, declared_file_size=full_size, limits=LIMITS)
        except GGUFError:
            return
        self.assertEqual(stream.tell(), result.directory_end)
        self.assertLessEqual(result.directory_end, len(data))
        self.assertLessEqual(result.data_offset, result.file_size)
        end = 0
        for tensor in sorted(result.tensors, key=lambda item: item.offset):
            self.assertEqual(tensor.offset % result.alignment, 0)
            self.assertGreaterEqual(tensor.offset, end)
            end = tensor.offset + tensor.stored_bytes
        self.assertLessEqual(result.data_offset + end, full_size)

    def test_truncation_at_every_byte(self) -> None:
        synthetic = fixture()
        data = synthetic.data[:synthetic.directory_end]
        full_size = synthetic.data_offset + 164
        for stop in range(len(data)):
            with self.case(boundary=stop), self.assertRaises(GGUFError):
                read_gguf(BytesIO(data[:stop]), declared_file_size=full_size, limits=LIMITS)
        self.assert_bounded(data, full_size)

    def test_structural_errors_are_bounded(self) -> None:
        synthetic = fixture()
        overlapping = gguf(dense_entries(), [("tensor.a", (8,), 1, 0), ("tensor.b", (8,), 1, 0)],
                           payload=False)
        duplicate = gguf(dense_entries() + [("general.architecture", 8, "llama")], [], payload=False)
        nested = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1) + b"x" + struct.pack("<IIQ", 9, 9, 1)
        huge = struct.pack("<Q", MAX_FIELD)
        examples = (
            (synthetic.data[:8] + huge + synthetic.data[16:], "header count"),
            (synthetic.data[:16] + huge + synthetic.data[24:], "header count"),
            (synthetic.data[:24] + huge + synthetic.data[32:], "string exceeds"),
            (overlapping.data, "overlapping"), (duplicate.data, "duplicate"), (nested, "nested arrays"),
        )
        for data, reason in examples:
            with self.case(reason=reason), self.assertRaisesRegex(GGUFError, reason):
                read_gguf(BytesIO(data), declared_file_size=4096, limits=LIMITS)

    def test_seeded_mutations_of_synthetic_and_golden_directories(self) -> None:
        random = Random(31091)
        synthetic = fixture()
        directories = [("synthetic", synthetic.data[:synthetic.directory_end], synthetic.data_offset + 164)]
        for path in sorted(GOLDEN.glob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            family = record["architecture"]
            entries = [("general.architecture", 8, family)]
            entries.extend((family + "." + name, 4, value) for name, value in GEOMETRY[family].items())
            directory = gguf(entries, [(tensor["name"], tuple(tensor["shape"]), tensor["ggml_type"], tensor["offset"])
                                       for tensor in record["tensors"]], alignment=record["alignment"], payload=False)
            directories.append((path.stem, directory.data[:directory.directory_end],
                                record["file_bytes"] - record["data_offset"] + directory.data_offset))
        for name, data, size in directories:
            self.assert_bounded(data, size)
            for index in range(iterations()):
                mutated = bytearray(data)
                if random.randrange(3) == 0:
                    del mutated[random.randrange(len(data)):]
                else:
                    for _ in range(random.randint(1, 4)):
                        mutated[random.randrange(len(mutated))] ^= 1 << random.randrange(8)
                with self.case(fixture=name, mutation=index):
                    self.assert_bounded(bytes(mutated), size)
