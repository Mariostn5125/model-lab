"""Pure weight, KV cache and recurrent-state accounting, without placement.

Domain shapes use logical order: the LAST dimension is the contiguous row width.
Each row must contain whole quantization blocks. Padding is an independent
round-up of each tensor's byte span to its declared alignment, including a final
tensor's tail. It is an allocation convention, not a reconstruction of file
headers, arbitrary inter-tensor gaps, or exact file sizes. Stored bytes exclude
this padding; they include block scales and other quantization overhead.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

from modellab.domain import CacheType, Layer, LayerKind, Tensor, TensorStorage, ValidationError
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


class UnsupportedCacheError(ValidationError):
    """An explicit unsupported cache layout, rather than a guessed estimate."""

    def __init__(self, reason: str, detail: str) -> None:
        self.reason = reason
        super().__init__(f"{reason}: {detail}")


@dataclass(frozen=True)
class LayerKV:
    """Byte fields include all sequences; token slots are per sequence.

    Key/value bytes include quantization overhead, but exclude buffer alignment.
    Padding is the sum of separate K, V and state buffer alignment, per sequence.
    Missing geometry leaves ALL byte fields null, never a partial layer total.
    """

    layer_index: int
    kind: LayerKind
    retained_tokens: int | None
    allocated_tokens: int | None
    key_bytes: int | None
    value_bytes: int | None
    recurrent_bytes: int | None
    padding_bytes: int | None
    total_bytes: int | None
    reasons: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        return self.total_bytes is not None


@dataclass(frozen=True)
class KVReport:
    requested_context_tokens: int
    allocated_context_tokens: int  # Allocation target BEFORE window/page rounding.
    concurrency: int
    key_cache_type: CacheType
    value_cache_type: CacheType
    page_size_tokens: int
    alignment_bytes: int
    reclaims_window: bool
    layers: tuple[LayerKV, ...]
    total_bytes: int | None
    assumptions: list[str]
    reasons: list[str]

    @property
    def complete(self) -> bool:
        return self.total_bytes is not None


def _cache_integer(value: int, name: str, *, minimum: int = 0) -> None:
    if type(value) is not int or not minimum <= value <= MAX_BYTES:
        raise ValidationError(f"{name}: expected an integer in [{minimum}, {MAX_BYTES}]")


def _cache_type(value: CacheType | str) -> CacheType:
    try:
        return CacheType(value)
    except (ValueError, TypeError) as error:
        raise UnsupportedCacheError("unsupported_cache_type", "supported cache types are f16, q8_0 and q4_0") from error


def _cache_product(*values: int) -> int:
    result = 1
    for value in values:
        if value == 0:
            return 0
        if result > MAX_BYTES // value:
            raise ValidationError("cache byte count overflow")
        result *= value
    return result


def _cache_sum(values: Sequence[int]) -> int:
    total = sum(values)
    if total > MAX_BYTES:
        raise ValidationError("cache byte count overflow")
    return total


def _cache_round_up(value: int, multiple: int) -> int:
    result = (value + multiple - 1) // multiple * multiple
    if result > MAX_BYTES:
        raise ValidationError("cache allocation rounding overflow")
    return result


def _cache_buffer(slots: int, heads: int, dimension: int, cache_type: CacheType,
                  *, layer_index: int, side: str) -> int:
    # One row per token and KV head, with dimension as the contiguous axis.
    # Do not silently flatten heads or pad a quantization row to make it fit.
    _, block, payload, overhead, _ = next(layout for layout in GGML_TYPES.values() if layout[0] == cache_type.value)
    if dimension % block:
        raise ValidationError(f"layer {layer_index}: {side}_dimension must be divisible by {cache_type.value} block size {block}")
    return _cache_product(slots, heads, dimension // block, payload + overhead)


def _layer_kv(layer: Layer, *, allocation: int, concurrency: int,
              key_type: CacheType, value_type: CacheType, page_size: int,
              alignment: int, reclaims_window: bool) -> LayerKV:
    if layer.kind == LayerKind.LATENT_ATTENTION:
        raise UnsupportedCacheError("unsupported_latent_attention", f"layer {layer.index} needs an explicit latent cache rule")
    missing: list[str] = []
    retained: int | None = 0
    slots: int | None = 0
    key = value = state = 0
    if layer.kind == LayerKind.RECURRENT:
        if layer.recurrent_state_bytes is None:
            missing.append("recurrent_state_bytes")
        else:
            _cache_integer(layer.recurrent_state_bytes, f"layer {layer.index}.recurrent_state_bytes")
            state = layer.recurrent_state_bytes
    else:
        geometry = {"kv_heads": layer.kv_heads, "key_dimension": layer.key_dimension,
                    "value_dimension": layer.value_dimension}
        for name, size in geometry.items():
            if size is None:
                missing.append(name)
            else:
                _cache_integer(size, f"layer {layer.index}.{name}", minimum=1)
        retained = allocation
        if layer.kind == LayerKind.SLIDING_ATTENTION:
            window = layer.sliding_window_tokens
            if window is not None:
                _cache_integer(window, f"layer {layer.index}.sliding_window_tokens", minimum=1)
            if reclaims_window:
                if window is None:
                    missing.append("sliding_window_tokens")
                    retained = None
                else:
                    retained = min(allocation, window)
        slots = _cache_round_up(retained, page_size) if retained is not None else None
        if not missing:
            assert slots is not None and layer.kv_heads is not None
            assert layer.key_dimension is not None and layer.value_dimension is not None
            key = _cache_buffer(slots, layer.kv_heads, layer.key_dimension, key_type,
                                layer_index=layer.index, side="key")
            value = _cache_buffer(slots, layer.kv_heads, layer.value_dimension, value_type,
                                  layer_index=layer.index, side="value")
    if missing:
        reason = f"missing_geometry: layer {layer.index} requires {', '.join(missing)}"
        return LayerKV(layer.index, layer.kind, retained, slots, None, None, None, None, None, (reason,))
    # Recurrent state is already bytes/sequence, independent of context and cache
    # types. Align each separate buffer BEFORE scaling by sequence count.
    padding = sum(_cache_round_up(size, alignment) - size for size in (key, value, state))
    components = tuple(_cache_product(size, concurrency) for size in (key, value, state, padding))
    return LayerKV(layer.index, layer.kind, retained, slots, *components, _cache_sum(components))


def account_kv(layers: Sequence[Layer], *, requested_context_tokens: int,
               allocated_context_tokens: int | None = None, concurrency: int = 1,
               key_cache_type: CacheType | str = CacheType.F16,
               value_cache_type: CacheType | str = CacheType.F16,
               page_size_tokens: int = 1, alignment_bytes: int = 1,
               reclaims_window: bool = False) -> KVReport:
    """Account independent K/V buffers and recurrent state for the supplied layers.

    Without an allocated_context_tokens override, allocation tracks the requested
    context. With an override, it models a configured/preallocated capacity and
    must cover the request. Both values are per sequence, before page rounding;
    actual slots appear in LayerKV.allocated_tokens. Window reclamation caps the
    allocation target BEFORE rounding up to page_size_tokens (so a partial last
    page may exceed the window). No token-page sharing across sequences is assumed.

    A missing window is irrelevant when reclamation is disabled: full allocation
    remains a conservative, complete estimate. Other required missing geometry,
    or an empty layer inventory, produces an incomplete report with total_bytes
    set to None. Known layers retain their breakdowns, but no partial sum is
    presented as the total. Latent attention raises UnsupportedCacheError.

    Rows of quantized K/V must each contain whole GGML blocks. alignment_bytes
    rounds each sequence's K, V or recurrent buffer separately; its default of 1
    adds no byte padding. Engine support for types, layout, allocation policy and
    reclamation must be confirmed by the caller. This is not a full VRAM estimate.
    """
    _cache_integer(requested_context_tokens, "requested_context_tokens")
    allocation = requested_context_tokens if allocated_context_tokens is None else allocated_context_tokens
    _cache_integer(allocation, "allocated_context_tokens")
    if allocation < requested_context_tokens:
        raise ValidationError("allocated_context_tokens must cover requested_context_tokens")
    _cache_integer(concurrency, "concurrency", minimum=1)
    _cache_integer(page_size_tokens, "page_size_tokens", minimum=1)
    _cache_integer(alignment_bytes, "alignment_bytes", minimum=1)
    if type(reclaims_window) is not bool:
        raise ValidationError("reclaims_window: expected a boolean")
    key_type, value_type = _cache_type(key_cache_type), _cache_type(value_cache_type)
    indices: set[int] = set()
    for layer in layers:
        layer.__post_init__()
        if layer.index in indices:
            raise ValidationError("duplicate layer index in cache inventory")
        indices.add(layer.index)
    results = tuple(_layer_kv(layer, allocation=allocation, concurrency=concurrency,
                              key_type=key_type, value_type=value_type, page_size=page_size_tokens,
                              alignment=alignment_bytes, reclaims_window=reclaims_window)
                    for layer in sorted(layers, key=lambda item: item.index))
    reasons = [reason for result in results for reason in result.reasons]
    if not results:
        reasons.append("missing_geometry: no layers supplied")
    total = None if reasons else _cache_sum([result.total_bytes for result in results if result.total_bytes is not None])
    assumptions = [
        f"Allocation target is {allocation} tokens per sequence before page/window rounding; requested context is {requested_context_tokens}.",
        "Allocation follows requested context." if allocated_context_tokens is None else
        "An explicit allocation target models configured/preallocated capacity.",
        f"Each of {concurrency} sequences owns independent buffers; no prefix or page sharing is assumed.",
        f"Attention slots round up to multiples of {page_size_tokens} after any window cap.",
        f"Key cache is {key_type.value}; value cache is {value_type.value}; engine support is assumed by the caller.",
        "Each token/KV-head row is contiguous in head dimension; GGML block overhead is included; no implicit row padding or transposition.",
        f"K, V and recurrent buffers align separately per sequence to {alignment_bytes} bytes; padding is reported separately.",
        "Sliding windows are reclaimed and capped at the supplied window." if reclaims_window else
        "Sliding windows are not reclaimed; their layers retain full allocation even if window size is unknown.",
        "Recurrent state is supplied bytes per sequence and does not scale with context; zero requested tokens still reserve that state.",
        "Totals cover only KV/state buffers; weights, MTP additions, page-table metadata, workspace and placement are excluded.",
    ]
    return KVReport(requested_context_tokens, allocation, concurrency, key_type, value_type,
                    page_size_tokens, alignment_bytes, reclaims_window, results, total, assumptions, reasons)
