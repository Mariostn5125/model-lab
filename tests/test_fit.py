"""Hand-computed weights; these fixtures are independent of the GGML table."""

from dataclasses import replace
import unittest

from modellab.domain import Tensor, TensorStorage, ValidationError
from modellab.fit import WeightBytes, account_weights, tensor_weight


def tensor(name: str, shape: list[int], role: str = "weight", tied_to: str | None = None) -> Tensor:
    return Tensor(name=name, shape=shape, role=role, tied_to=tied_to)


def storage(name: str, kind: str = "f16", *, block: int = 1, payload: int = 2,
            overhead: int = 0, alignment: int = 32, shard: str = "shard-0",
            plain: bool = True) -> TensorStorage:
    return TensorStorage(tensor_name=name, storage_type=kind, block_elements=block,
                         block_bytes=payload, overhead_bytes=overhead,
                         alignment_bytes=alignment, shard_id=shard, unquantized=plain)


class WeightTests(unittest.TestCase):
    def test_all_supported_block_layouts(self) -> None:
        cases = (
            ("f32", 1, 4, 0, True, 24), ("f16", 1, 2, 0, True, 12),
            ("bf16", 1, 2, 0, True, 12),
            ("q4_0", 32, 16, 2, False, 108), ("q4_1", 32, 16, 4, False, 120),
            ("q5_0", 32, 20, 2, False, 132), ("q5_1", 32, 20, 4, False, 144),
            ("q8_0", 32, 32, 2, False, 204),
            ("q2_k", 256, 64, 20, False, 504), ("q3_k", 256, 96, 14, False, 660),
            ("q4_k", 256, 128, 16, False, 864), ("q5_k", 256, 160, 16, False, 1056),
            ("q6_k", 256, 192, 18, False, 1260), ("q8_k", 256, 256, 36, False, 1752),
        )
        for kind, block, payload, overhead, plain, expected in cases:
            with self.subTest(kind=kind):
                result = tensor_weight(
                    tensor("weight", [2, block * 3]),
                    storage("weight", kind, block=block, payload=payload, overhead=overhead, plain=plain),
                )
                self.assertEqual(result.blocks, 6)
                self.assertEqual(result.bytes.stored_bytes, expected)
                self.assertEqual(result.bytes.payload_bytes, 6 * payload)
                self.assertEqual(result.bytes.overhead_bytes, 6 * overhead)
                self.assertEqual(result.bytes.allocated_bytes % 32, 0)
                self.assertLess(result.bytes.padding_bytes, 32)

    def test_mixed_types_roles_shards_and_separate_padding(self) -> None:
        tensors = [tensor("embed", [2, 3], "embedding"), tensor("query", [2, 64], "attention"),
                   tensor("expert-a", [2, 256], "expert"), tensor("expert-b", [1, 512], "expert"),
                   tensor("norm", [3], "norm")]
        layouts = [storage("embed", "bf16"),
                   storage("query", "q4_1", block=32, payload=16, overhead=4, plain=False),
                   storage("expert-a", "q2_k", block=256, payload=64, overhead=20, plain=False, shard="shard-1"),
                   storage("expert-b", "q6_k", block=256, payload=192, overhead=18, plain=False, shard="shard-1"),
                   storage("norm", "f32", payload=4, shard="shard-1")]
        result = account_weights(tensors, layouts)
        self.assertEqual(result.total, WeightBytes(600, 92, 108))
        self.assertEqual(result.total.stored_bytes, 692)
        self.assertEqual(result.total.allocated_bytes, 800)
        self.assertEqual(result.by_role["expert"], WeightBytes(512, 76, 52))
        self.assertEqual(result.by_role["embedding"], WeightBytes(12, 0, 20))
        self.assertEqual(result.by_role["norm"], WeightBytes(12, 0, 20))
        self.assertEqual(result.by_shard["shard-0"], WeightBytes(76, 16, 36))
        self.assertEqual(result.by_shard["shard-1"], WeightBytes(524, 76, 72))
        self.assertEqual(sum(group.stored_bytes for group in result.by_role.values()), 692)
        self.assertEqual(sum(group.allocated_bytes for group in result.by_shard.values()), 800)
        self.assertEqual(account_weights(list(reversed(tensors)), list(reversed(layouts))), result)

    def test_tied_chains_only_share_with_explicit_flag(self) -> None:
        tensors = [tensor("head", [2, 3], "output", "alias"),
                   tensor("alias", [2, 3], "output", "embed"),
                   tensor("embed", [2, 3], "embedding")]
        layouts = [storage("head", "bf16", shard="shard-1"),
                   storage("alias", "bf16", shard="shard-1"), storage("embed", "bf16")]
        original = [item.to_json() for item in tensors + layouts]
        unshared = account_weights(tensors, layouts)
        shared = account_weights(tensors, layouts, share_tied=True)
        self.assertEqual(unshared.total, WeightBytes(36, 0, 60))
        self.assertEqual(shared.total, WeightBytes(12, 0, 20))
        self.assertEqual(shared.by_role["output"], WeightBytes())
        self.assertEqual(shared.by_shard["shard-1"], WeightBytes())
        for item in shared.tensors:
            self.assertEqual(item.shared_with, None if item.tensor_name == "embed" else "embed")
        self.assertEqual(original, [item.to_json() for item in tensors + layouts])
        # The single-tensor function is deliberately independent of tie policy.
        self.assertEqual(tensor_weight(tensors[0], layouts[0]).bytes.stored_bytes, 12)

    def test_sharing_requires_compatible_shape_type_and_alignment(self) -> None:
        tensors = [tensor("root", [2, 3]), tensor("alias", [2, 3], tied_to="root")]
        for alias in (storage("alias", "f32", payload=4), storage("alias", alignment=64)):
            with self.subTest(alias=alias):
                self.assertGreater(account_weights(tensors, [storage("root"), alias]).total.stored_bytes, 12)
                with self.assertRaisesRegex(ValidationError, "shared tied storage layouts"):
                    account_weights(tensors, [storage("root"), alias], share_tied=True)
        for share in (False, True):
            with self.assertRaisesRegex(ValidationError, "shapes disagree"):
                account_weights([tensors[0], replace(tensors[1], shape=[3, 2])],
                                [storage("root"), storage("alias")], share_tied=share)

    def test_bad_inventory_and_ties_fail_clearly(self) -> None:
        root = tensor("root", [2, 3])
        alias = tensor("alias", [2, 3], tied_to="root")
        cases = (
            ([root], [], "missing storage"),
            ([root], [storage("root"), storage("absent")], "absent tensors"),
            ([root, root], [storage("root")], "duplicate tensor"),
            ([root], [storage("root"), storage("root")], "duplicate storage"),
            ([alias], [storage("alias")], "missing tied tensor"),
            ([root, alias], [storage("root")], "missing storage"),
            ([replace(root, tied_to="alias"), alias], [storage("root"), storage("alias")], "cycle"),
            ([replace(root, tied_to="root")], [storage("root")], "cycle"),
        )
        for tensors, layouts, message in cases:
            for share in (False, True):
                with self.subTest(message=message, share=share):
                    with self.assertRaisesRegex(ValidationError, message):
                        account_weights(tensors, layouts, share_tied=share)
        with self.assertRaisesRegex(ValidationError, "share_tied"):
            account_weights([root], [storage("root")], share_tied=1)

    def test_invalid_shapes_row_divisibility_and_unknown_types(self) -> None:
        for shape in ([], [0], [-1], [1.5], [True]):
            with self.subTest(shape=shape):
                item = tensor("weight", [1])
                item.shape[:] = shape
                with self.assertRaises(ValidationError):
                    tensor_weight(item, storage("weight"))
        with self.assertRaisesRegex(ValidationError, "row width"):
            tensor_weight(tensor("weight", [32, 1]),
                          storage("weight", "q4_0", block=32, payload=16, overhead=2, plain=False))
        with self.assertRaisesRegex(ValidationError, "row width"):
            tensor_weight(tensor("weight", [2, 128]),
                          storage("weight", "q2_k", block=256, payload=64, overhead=20, plain=False))
        for kind in ("iq1_s", "synthetic-unknown"):
            with self.assertRaisesRegex(ValidationError, "unsupported tensor storage type"):
                tensor_weight(tensor("weight", [32]), storage("weight", kind))
        for kind in ("q4_0", "iq4_nl"):
            with self.assertRaisesRegex(ValidationError, "storage layout"):
                tensor_weight(tensor("weight", [32]), storage("weight", kind))
        with self.assertRaisesRegex(ValidationError, "tensor name"):
            tensor_weight(tensor("weight", [32]), storage("other"))

    def test_overflow_is_rejected_without_allocating_tensors(self) -> None:
        for shape in ([2**62], [2**62, 4]):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValidationError, "overflow"):
                    tensor_weight(tensor("weight", shape), storage("weight", "f32", payload=4))
        with self.assertRaisesRegex(ValidationError, "inventory byte count overflow"):
            account_weights([tensor("a", [2**61]), tensor("b", [2**61])], [storage("a"), storage("b")])

    def test_empty_inventory_and_unaligned_single_tensor(self) -> None:
        result = account_weights([], [])
        self.assertEqual(result.total, WeightBytes())
        self.assertEqual(result.by_shard, {})
        self.assertEqual(result.by_role, {})
        self.assertEqual(tensor_weight(tensor("weight", [3]), storage("weight", alignment=1)).bytes, WeightBytes(6))

    def test_long_tie_chain_does_not_depend_on_recursion_limit(self) -> None:
        tensors = [tensor(f"weight-{i}", [1], tied_to=f"weight-{i + 1}" if i < 1099 else None)
                   for i in range(1100)]
        result = account_weights(tensors, [storage(item.name) for item in tensors], share_tied=True)
        self.assertEqual(result.total, WeightBytes(2, 0, 30))
