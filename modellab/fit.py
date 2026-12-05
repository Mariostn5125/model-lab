"""Pure tensor weight accounting, without KV cache, runtime overhead or placement.

Domain shapes use logical order: the LAST dimension is the contiguous row width.
Each row must contain whole quantization blocks. Padding is an independent
round-up of each tensor's byte span to its declared alignment, including a final
tensor's tail. It is an allocation convention, not a reconstruction of file
headers, arbitrary inter-tensor gaps, or exact file sizes. Stored bytes exclude
this padding; they include block scales and other quantization overhead.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

from modellab.domain import Tensor, TensorStorage, ValidationError
from modellab.metadata.gguf import GGML_TYPES


MAX_BYTES = 2**63 - 1


@dataclass(frozen=True)
class WeightBytes:
    payload_bytes: int = 0
    overhead_bytes: int = 0
    padding_bytes: int = 0

    @property
    def stored_bytes(self) -> int:
        return self.payload_bytes + self.overhead_bytes

    @property
    def allocated_bytes(self) -> int:
        return self.stored_bytes + self.padding_bytes


@dataclass(frozen=True)
class TensorWeight:
    tensor_name: str
    role: str
    shard_id: str
    blocks: int
    bytes: WeightBytes
    shared_with: str | None = None


@dataclass(frozen=True)
class WeightReport:
    tensors: tuple[TensorWeight, ...]
    total: WeightBytes
    by_role: dict[str, WeightBytes]
    by_shard: dict[str, WeightBytes]


def _layout(storage: TensorStorage) -> tuple[str, int, int, int, bool]:
    return (storage.storage_type, storage.block_elements, storage.block_bytes,
            storage.overhead_bytes, storage.unquantized)


def tensor_weight(tensor: Tensor, storage: TensorStorage) -> TensorWeight:
    """Account one tensor independently, even if it declares a tied_to relation."""
    # Revalidate nested mutable fields (notably Tensor.shape) at the boundary.
    tensor.__post_init__()
    storage.__post_init__()
    if tensor.name != storage.tensor_name:
        raise ValidationError("tensor name does not match storage tensor_name")
    expected = next((layout for layout in GGML_TYPES.values() if layout[0] == storage.storage_type), None)
    if expected is None:
        raise ValidationError(f"unsupported tensor storage type: {storage.storage_type}")
    if _layout(storage) != expected:
        raise ValidationError(f"{tensor.name}: storage layout disagrees with its GGML type")
    if tensor.shape[-1] % storage.block_elements:
        raise ValidationError(f"{tensor.name}: row width is not divisible by block_elements")
    elements = 1
    for dimension in tensor.shape:
        if elements > MAX_BYTES // dimension:
            raise ValidationError(f"{tensor.name}: tensor element count overflow")
        elements *= dimension
    blocks = elements // storage.block_elements
    block_size = storage.block_bytes + storage.overhead_bytes
    if blocks > MAX_BYTES // block_size or storage.alignment_bytes > MAX_BYTES:
        raise ValidationError(f"{tensor.name}: tensor byte count overflow")
    payload = blocks * storage.block_bytes
    overhead = blocks * storage.overhead_bytes
    padding = (-(payload + overhead)) % storage.alignment_bytes
    if payload + overhead + padding > MAX_BYTES:
        raise ValidationError(f"{tensor.name}: aligned tensor byte count overflow")
    return TensorWeight(tensor.name, tensor.role, storage.shard_id, blocks,
                        WeightBytes(payload, overhead, padding))


def _add(left: WeightBytes, right: WeightBytes) -> WeightBytes:
    result = WeightBytes(left.payload_bytes + right.payload_bytes,
                         left.overhead_bytes + right.overhead_bytes,
                         left.padding_bytes + right.padding_bytes)
    if result.allocated_bytes > MAX_BYTES:
        raise ValidationError("weight inventory byte count overflow")
    return result


def _tie_roots(tensors: dict[str, Tensor]) -> dict[str, str]:
    """Resolve chains iteratively so long valid chains do not exhaust recursion."""
    roots: dict[str, str] = {}
    for name in tensors:
        path: list[str] = []
        seen: set[str] = set()
        current = name
        while current not in roots:
            if current in seen:
                raise ValidationError("cycle in tied tensor references")
            seen.add(current)
            path.append(current)
            target = tensors[current].tied_to
            if target is None:
                roots[current] = current
                break
            if target not in tensors:
                raise ValidationError(f"{current}: missing tied tensor target")
            if tensors[current].shape != tensors[target].shape:
                raise ValidationError(f"{current}: tied tensor shapes disagree")
            current = target
        for item in path:
            roots[item] = roots[current]
    return roots


def account_weights(tensors: Sequence[Tensor], storage: Sequence[TensorStorage], *,
                    share_tied: bool = False) -> WeightReport:
    """Count a complete inventory, including every resident MoE expert.

    Require exactly one storage entry per tensor, including tied aliases. When
    share_tied=True, tied tensors must have identical shapes, types and alignment.
    Only the ultimate owner contributes bytes, attributed to its role and shard;
    aliases remain visible with zero contributions and shared_with=owner. Shard
    totals then describe this sharing policy, not physical file contents. When
    sharing is disabled, each alias is stored independently in its own format.
    """
    if type(share_tied) is not bool:
        raise ValidationError("share_tied: expected a boolean")
    by_name: dict[str, Tensor] = {}
    storage_by_name: dict[str, TensorStorage] = {}
    for tensor in tensors:
        tensor.__post_init__()
        if tensor.name in by_name:
            raise ValidationError("duplicate tensor name in weight inventory")
        by_name[tensor.name] = tensor
    for entry in storage:
        entry.__post_init__()
        if entry.tensor_name in storage_by_name:
            raise ValidationError("duplicate storage entry in weight inventory")
        storage_by_name[entry.tensor_name] = entry
    missing = by_name.keys() - storage_by_name.keys()
    extra = storage_by_name.keys() - by_name.keys()
    if missing:
        raise ValidationError(f"missing storage entries: {', '.join(sorted(missing))}")
    if extra:
        raise ValidationError(f"storage entries reference absent tensors: {', '.join(sorted(extra))}")
    roots = _tie_roots(by_name)
    weights: list[TensorWeight] = []
    total = WeightBytes()
    by_role: dict[str, WeightBytes] = {}
    by_shard: dict[str, WeightBytes] = {}
    for name in sorted(by_name):
        entry = storage_by_name[name]
        weight = tensor_weight(by_name[name], entry)
        root = roots[name]
        if share_tied and root != name:
            owner = storage_by_name[root]
            if _layout(entry) != _layout(owner) or entry.alignment_bytes != owner.alignment_bytes:
                raise ValidationError(f"{name}: shared tied storage layouts disagree")
            weight = replace(weight, blocks=0, bytes=WeightBytes(), shared_with=root)
        weights.append(weight)
        total = _add(total, weight.bytes)
        by_role[weight.role] = _add(by_role.get(weight.role, WeightBytes()), weight.bytes)
        by_shard[weight.shard_id] = _add(by_shard.get(weight.shard_id, WeightBytes()), weight.bytes)
    return WeightReport(tuple(weights), total, by_role, by_shard)
