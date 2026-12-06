"""Bounded little-endian GGUF v2/v3 metadata and tensor-directory reader.

No tensor payload or alignment padding is read. A seekable binary stream supplies
the available byte count. A caller may declare the full artifact size when only
its prefix is available. Physical shapes retain GGUF order (fastest axis first).
Domain Tensor shapes reverse it to logical output/input order.

Supported storage layouts are listed below. Unlisted types and nested metadata
arrays fail explicitly. Block spans here validate
file ranges; the weight estimator uses the same layouts. A digest of the metadata
prefix is NOT a digest of the complete artifact or a complete shard set.
"""

from dataclasses import dataclass, fields, replace
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import struct
from typing import BinaryIO

from modellab.domain import Model, Quantization, SCHEMA_VERSION, Tensor, TensorStorage, ValidationError
from modellab.metadata.architectures import MAX_PARAMETERS, MAX_TENSORS, UnresolvedMetadata, normalize_architecture


MAX_OFFSET = 2**63 - 1
# Reference: ggml's type_traits in ggml/src/ggml.c, the ggml_type enum in
# ggml/include/ggml.h, and block structs in ggml/src/ggml-common.h (QK_K = 256).
# This is the single production table for parsing and weight validation.
# name, elements/block, payload bytes/block, overhead bytes/block, unquantized
# Payload includes quantized value bit planes; overhead includes scales, minima,
# and auxiliary sums (Q8_K). The final byte size is payload + overhead.
UPSTREAM_GGML_TYPES: dict[int, tuple[str, int, int, int, bool]] = {
    0: ("f32", 1, 4, 0, True),
    1: ("f16", 1, 2, 0, True),
    2: ("q4_0", 32, 16, 2, False),
    3: ("q4_1", 32, 16, 4, False),
    6: ("q5_0", 32, 20, 2, False),
    7: ("q5_1", 32, 20, 4, False),
    8: ("q8_0", 32, 32, 2, False),
    10: ("q2_k", 256, 64, 20, False),  # 84 bytes
    11: ("q3_k", 256, 96, 14, False),  # 110 bytes
    12: ("q4_k", 256, 128, 16, False),  # 144 bytes
    13: ("q5_k", 256, 160, 16, False),  # 176 bytes
    14: ("q6_k", 256, 192, 18, False),  # 210 bytes
    15: ("q8_k", 256, 256, 36, False),  # 292 bytes
    20: ("iq4_nl", 32, 16, 2, False),
    23: ("iq4_xs", 256, 128, 8, False),
    30: ("bf16", 1, 2, 0, True),
    39: ("mxfp4", 32, 16, 1, False),
    40: ("nvfp4", 64, 32, 4, False),
}
# Fork-only Strata / Gyro trellis types. The payload/overhead split is unknown,
# so the full block size goes in payload and overhead is zero.
FORK_GGML_TYPES: dict[int, tuple[str, int, int, int, bool]] = {
    143: ("ptq1_0", 128, 28, 0, False),
    144: ("tq2_t", 128, 34, 0, False),
    145: ("tqk6", 128, 26, 0, False),
    146: ("tqk7", 128, 30, 0, False),
    147: ("tqp5", 128, 42, 0, False),
    148: ("tqp6", 128, 50, 0, False),
    149: ("tqp7", 128, 58, 0, False),
}
GGML_TYPES = UPSTREAM_GGML_TYPES | FORK_GGML_TYPES
_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
            6: "f", 7: "B", 10: "Q", 11: "q", 12: "d"}


class GGUFError(ValidationError):
    """Malformed, unsupported, or over-budget GGUF metadata."""


@dataclass(frozen=True)
class GGUFLimits:
    metadata_bytes: int = 64 * 1024 * 1024
    metadata_entries: int = 65_536
    tensor_count: int = 100_000
    string_bytes: int = 1024 * 1024
    array_elements: int = 1_000_000  # Cumulative across all arrays.
    dimension: int = 2**32 - 1
    tensor_elements: int = MAX_PARAMETERS
    alignment: int = 1024 * 1024

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or value < 1:
                raise ValueError(f"GGUFLimits.{field.name}: expected a positive integer")


@dataclass(frozen=True)
class GGUFTensor:
    name: str
    shape: tuple[int, ...]
    ggml_type: int
    offset: int  # Relative to the aligned start of tensor data.
    stored_bytes: int


@dataclass(frozen=True)
class GGUFMetadata:
    version: int
    values: dict[str, object]
    tensors: tuple[GGUFTensor, ...]
    alignment: int
    directory_end: int
    data_offset: int
    file_size: int
    metadata_digest: str


class _Reader:
    def __init__(self, stream: BinaryIO, limits: GGUFLimits) -> None:
        if not stream.seekable():
            raise GGUFError("GGUF requires a seekable binary stream")
        stream.seek(0, 2)
        self.size = stream.tell()
        if not 0 <= self.size <= MAX_OFFSET:
            raise GGUFError("GGUF file size exceeds offset limit")
        stream.seek(0)
        self.stream = stream
        self.limits = limits
        self.position = 0
        self.array_elements = 0
        self.digest = sha256()

    def read(self, size: int) -> bytes:
        if size > self.limits.metadata_bytes - self.position:
            raise GGUFError("GGUF metadata exceeds byte limit")
        if size > self.size - self.position:
            raise GGUFError("truncated GGUF metadata")
        data = self.stream.read(size)
        if not isinstance(data, bytes) or len(data) != size:
            raise GGUFError("truncated GGUF binary stream")
        self.position += size
        self.digest.update(data)
        return data

    def number(self, fmt: str) -> int | float:
        return struct.unpack("<" + fmt, self.read(struct.calcsize("<" + fmt)))[0]

    def uint(self, fmt: str) -> int:
        return int(self.number(fmt))

    def string(self, *, name: bool = False) -> str:
        length = self.uint("Q")
        if length > self.limits.string_bytes:
            raise GGUFError("GGUF string exceeds length limit")
        try:
            value = self.read(length).decode("utf-8")
        except UnicodeDecodeError as error:
            raise GGUFError("GGUF string is not UTF-8") from error
        if name and (not value.strip() or "\0" in value):
            raise GGUFError("GGUF names must be nonempty and contain no NUL")
        return value

    def value(self, kind: int) -> object:
        if kind == 8:
            return self.string()
        if kind == 9:
            subtype = self.uint("I")
            if subtype not in _SCALARS and subtype != 8:
                raise GGUFError("unsupported GGUF array element type (nested arrays are unsupported)")
            count = self.uint("Q")
            self.array_elements += count
            if self.array_elements > self.limits.array_elements:
                raise GGUFError("GGUF arrays exceed element limit")
            minimum_size = 8 if subtype == 8 else struct.calcsize("<" + _SCALARS[subtype])
            remaining = min(self.size, self.limits.metadata_bytes) - self.position
            if count > remaining // minimum_size:
                raise GGUFError("truncated or oversized GGUF array")
            return [self.value(subtype) for _ in range(count)]
        if kind not in _SCALARS:
            raise GGUFError("unsupported GGUF metadata value type")
        value = self.number(_SCALARS[kind])
        if kind == 7:
            if value not in (0, 1):
                raise GGUFError("invalid GGUF boolean")
            return bool(value)
        if isinstance(value, float) and not math.isfinite(value):
            raise GGUFError("non-finite GGUF metadata value")
        return value


def read_gguf(stream: BinaryIO, *, limits: GGUFLimits | None = None,
              declared_file_size: int | None = None) -> GGUFMetadata:
    """Read the directory and validate tensor ranges against the full file size.

    With a declared size, metadata and the directory must still fit within
    the actual stream. The caller supplies the full size for tensor ranges.
    """
    limits = limits or GGUFLimits()
    reader = _Reader(stream, limits)
    file_size = reader.size if declared_file_size is None else declared_file_size
    if type(file_size) is not int or not reader.size <= file_size <= MAX_OFFSET:
        raise GGUFError("declared GGUF file size must cover the stream and fit the offset limit")
    if reader.read(4) != b"GGUF":
        raise GGUFError("invalid GGUF magic (only little-endian GGUF is supported)")
    version = reader.uint("I")
    if version not in (2, 3):
        raise GGUFError("unsupported GGUF version or byte order; expected little-endian v2/v3")
    count = reader.uint("Q")
    entries = reader.uint("Q")
    if count > limits.tensor_count or entries > limits.metadata_entries:
        raise GGUFError("GGUF header count exceeds limit")
    values: dict[str, object] = {}
    for _ in range(entries):
        key = reader.string(name=True)
        if key in values:
            raise GGUFError("duplicate GGUF metadata key")
        values[key] = reader.value(reader.uint("I"))
    alignment = values.get("general.alignment", 32)
    if (type(alignment) is not int or not 1 <= alignment <= limits.alignment
            or alignment & (alignment - 1)):
        raise GGUFError("GGUF alignment must be a bounded positive power of two")
    tensors: list[GGUFTensor] = []
    names: set[str] = set()
    for _ in range(count):
        name = reader.string(name=True)
        if name in names:
            raise GGUFError("duplicate GGUF tensor name")
        names.add(name)
        rank = reader.uint("I")
        if not 1 <= rank <= 4:
            raise GGUFError("GGUF tensor rank must be between 1 and 4")
        shape: list[int] = []
        elements = 1
        for _ in range(rank):
            dimension = reader.uint("Q")
            if not 1 <= dimension <= limits.dimension:
                raise GGUFError("GGUF tensor dimension exceeds limit or is zero")
            if elements > limits.tensor_elements // dimension:
                raise GGUFError("GGUF tensor element count overflow")
            elements *= dimension
            shape.append(dimension)
        kind = reader.uint("I")
        if kind not in GGML_TYPES:
            raise GGUFError(f"unsupported GGML tensor type {kind}")
        _, block, payload, overhead, _ = GGML_TYPES[kind]
        if shape[0] % block:
            raise GGUFError("GGUF tensor row is not divisible by quantization block size")
        blocks = elements // block
        if blocks > MAX_OFFSET // (payload + overhead):
            raise GGUFError("GGUF tensor byte span overflow")
        stored_bytes = blocks * (payload + overhead)
        offset = reader.uint("Q")
        if offset > MAX_OFFSET or offset % alignment:
            raise GGUFError("GGUF tensor offset is out of range or unaligned")
        tensors.append(GGUFTensor(name, tuple(shape), kind, offset, stored_bytes))
    directory_end = reader.position
    data_offset = (directory_end + alignment - 1) // alignment * alignment
    if data_offset > file_size:
        raise GGUFError("truncated GGUF alignment padding")
    end = 0
    for tensor in sorted(tensors, key=lambda item: item.offset):
        if tensor.offset < end:
            raise GGUFError("overlapping GGUF tensor ranges")
        if tensor.offset > MAX_OFFSET - data_offset - tensor.stored_bytes:
            raise GGUFError("GGUF absolute tensor range overflow")
        end = tensor.offset + tensor.stored_bytes
        if end > file_size - data_offset:
            raise GGUFError("truncated GGUF tensor data range")
    return GGUFMetadata(version, values, tuple(tensors), alignment, directory_end,
                        data_offset, file_size, reader.digest.hexdigest())


def load_gguf(path: str | Path, *, limits: GGUFLimits | None = None,
              declared_file_size: int | None = None) -> GGUFMetadata:
    with Path(path).open("rb") as stream:
        return read_gguf(stream, limits=limits, declared_file_size=declared_file_size)


def reconcile_gguf_size(metadata: GGUFMetadata) -> None:
    """Require the declared full size to end at the last tensor or its alignment."""
    if not metadata.tensors:
        raise GGUFError("size reconciliation requires a nonempty GGUF tensor directory")
    tensor = max(metadata.tensors, key=lambda item: item.offset)
    end = tensor.offset + tensor.stored_bytes
    tail = metadata.file_size - metadata.data_offset - end
    if tail not in (0, (-end) % metadata.alignment):
        raise GGUFError("declared file size disagrees with tensor end and final alignment")


def _gguf_config(values: dict[str, object], tensors: list[GGUFTensor]) -> dict[str, object]:
    family = values.get("general.architecture")
    if family not in ("llama", "qwen2moe", "qwen3moe"):
        raise UnresolvedMetadata("unsupported_architecture_kv", "no KV or recurrent state rule for this GGUF architecture")
    if not tensors:
        raise UnresolvedMetadata("missing_tensors", "GGUF contains no tensors")
    prefix = str(family) + "."
    mapping = {
        "num_hidden_layers": "block_count", "hidden_size": "embedding_length",
        "num_attention_heads": "attention.head_count", "num_key_value_heads": "attention.head_count_kv",
        "intermediate_size": "feed_forward_length", "max_position_embeddings": "context_length",
        "head_dim": "attention.key_length", "mtp_head_count": "nextn_predict_layers",
    }
    config: dict[str, object] = {"model_type": {
        "llama": "llama", "qwen2moe": "qwen2_moe", "qwen3moe": "qwen3_moe",
    }[family]}
    for key, suffix in mapping.items():
        if prefix + suffix in values:
            config[key] = values[prefix + suffix]
    # Vocabulary count is required for architecture normalization. GGUF stores
    # the vocabulary in metadata or in token_embd's second (slow) dimension.
    embedding = next((tensor for tensor in tensors if tensor.name == "token_embd.weight"), None)
    if embedding is None or len(embedding.shape) != 2:
        raise UnresolvedMetadata("missing_geometry", "GGUF requires a token_embd.weight matrix")
    if embedding.shape[0] != config.get("hidden_size"):
        raise ValidationError("GGUF embedding shape disagrees with embedding_length")
    config["vocab_size"] = embedding.shape[1]
    tokens = values.get("tokenizer.ggml.tokens")
    if tokens is not None and (not isinstance(tokens, list) or len(tokens) != embedding.shape[1]):
        raise ValidationError("GGUF vocabulary disagrees with embedding shape")
    value_length = values.get(prefix + "attention.value_length")
    if value_length is not None:
        key_length = config.get("head_dim")
        if key_length is None:
            hidden, heads = config.get("hidden_size"), config.get("num_attention_heads")
            if type(hidden) is not int or type(heads) is not int or heads <= 0 or hidden % heads:
                raise UnresolvedMetadata("missing_geometry", "cannot determine GGUF key dimension")
            key_length = hidden // heads
        if type(value_length) is not int or value_length != key_length:
            raise UnresolvedMetadata("unsupported_attention_geometry", "key/value dimensions differ")
    if prefix + "attention.sliding_window" in values:
        raise UnresolvedMetadata("unsupported_window_layout", "GGUF window needs an explicit per-layer rule")
    if family in ("qwen2moe", "qwen3moe"):
        for key, suffix in (
            ("num_experts", "expert_count"), ("num_experts_per_tok", "expert_used_count"),
            ("moe_intermediate_size", "expert_feed_forward_length"),
            ("shared_expert_intermediate_size", "expert_shared_feed_forward_length"),
        ):
            if prefix + suffix in values:
                config[key] = values[prefix + suffix]
        # Published Qwen3-MoE GGUFs can declare a distinct routed-expert width.
        # Earlier files without that field use feed_forward_length as a fallback.
        if family == "qwen3moe" and "intermediate_size" in config:
            config.setdefault("moe_intermediate_size", config["intermediate_size"])
    return config


def _role(name: str) -> str:
    if name == "token_embd.weight":
        return "embedding"
    if name == "output.weight":
        return "output"
    if re.fullmatch(r"blk\.\d+\.ffn_(gate|up|down)_exps\.weight", name):
        return "expert"
    if "_shexp" in name:
        return "shared_expert"
    if "ffn_gate_inp" in name:
        return "router"
    if "norm" in name:
        return "norm"
    if "attn_" in name:
        return "attention"
    if "ffn_" in name:
        return "feed_forward"
    return "unclassified"


def _same_value(left: object, right: object) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(_same_value(a, b) for a, b in zip(left, right))
    return left == right


def gguf_shard_info(shard: GGUFMetadata) -> tuple[int, int]:
    count = shard.values.get("split.count", 1)
    index = shard.values.get("split.no", 0 if count == 1 else None)
    if type(count) is not int or not 1 <= count <= 65535:
        raise UnresolvedMetadata("incomplete_shards", "invalid GGUF split.count")
    if type(index) is not int or not 0 <= index < count:
        raise UnresolvedMetadata("incomplete_shards", "split.no must cover zero-based shard indices")
    return index, count


def assemble_gguf_shards(metadata: GGUFMetadata | list[GGUFMetadata]
                         ) -> tuple[dict[str, object], list[GGUFMetadata]]:
    """Validate a complete inventory and return merged metadata and ordered shards."""
    shards = [metadata] if isinstance(metadata, GGUFMetadata) else metadata
    if not isinstance(shards, list) or not shards:
        raise UnresolvedMetadata("incomplete_shards", "at least one GGUF shard is required")
    if len(shards) > 65535:
        raise GGUFError("GGUF shard count exceeds limit")
    indexed: dict[int, GGUFMetadata] = {}
    total_tensors = 0
    for shard in shards:
        if not isinstance(shard, GGUFMetadata):
            raise ValidationError("expected GGUFMetadata for every shard")
        index, count = gguf_shard_info(shard)
        if count != len(shards):
            raise UnresolvedMetadata("incomplete_shards", "every split.count must match the supplied shard count")
        if index in indexed:
            raise GGUFError("duplicate GGUF split.no")
        indexed[index] = shard
        total_tensors += len(shard.tensors)
        if total_tensors > MAX_TENSORS:
            raise GGUFError("combined GGUF tensor count exceeds limit")
    # Each file was range-checked separately. Offsets are deliberately not joined:
    # they belong to independent files, each with its own alignment and payload.
    values: dict[str, object] = {}
    names: set[str] = set()
    ordered = [shard for _, shard in sorted(indexed.items())]
    for shard in ordered:
        declared_total = shard.values.get("split.tensors.count")
        if "split.tensors.count" in shard.values and (
                type(declared_total) is not int or declared_total != total_tensors):
            raise UnresolvedMetadata("incomplete_shards", "split.tensors.count disagrees with combined inventory")
        for key, value in shard.values.items():
            if key in ("split.no", "split.count", "split.tensors.count", "general.alignment"):
                continue
            if key in values and not _same_value(values[key], value):
                raise GGUFError(f"conflicting GGUF shard metadata: {key}")
            values[key] = value
        for tensor in shard.tensors:
            if tensor.name in names:
                raise GGUFError("duplicate GGUF tensor name across shards")
            names.add(tensor.name)
    return values, ordered


def _weight_inventory(shards: list[GGUFMetadata], shard_id: str) -> tuple[list[Tensor], list[TensorStorage]]:
    if len(shards) > 1 and shard_id != "shard-0":
        raise ValidationError("shard_id override is only supported for a single shard")
    tensors: list[Tensor] = []
    storage: list[TensorStorage] = []
    for index, shard in enumerate(shards):
        source_id = f"shard-{index}" if len(shards) > 1 else shard_id
        for descriptor in shard.tensors:
            tensors.append(Tensor(name=descriptor.name, shape=list(reversed(descriptor.shape)),
                                  role=_role(descriptor.name), tied_to=None))
            if descriptor.ggml_type not in GGML_TYPES:
                raise GGUFError("unsupported GGML tensor type")
            name, block, payload, overhead, plain = GGML_TYPES[descriptor.ggml_type]
            storage.append(TensorStorage(tensor_name=descriptor.name, storage_type=name,
                                         block_elements=block, block_bytes=payload, overhead_bytes=overhead,
                                         alignment_bytes=shard.alignment, shard_id=source_id, unquantized=plain))
    return tensors, storage


def gguf_weight_inventory(metadata: GGUFMetadata | list[GGUFMetadata]) -> tuple[list[Tensor], list[TensorStorage]]:
    """Build inputs for account_weights from a complete directory without geometry rules."""
    _, shards = assemble_gguf_shards(metadata)
    return _weight_inventory(shards, "shard-0")


def normalize_gguf(metadata: GGUFMetadata | list[GGUFMetadata], *, model_id: str, revision: str,
                   quantization_id: str, artifact_revision: str, artifact_digest: str,
                   shard_id: str = "shard-0") -> tuple[Model, Quantization]:
    """Normalize observed tensors; caller supplies the FULL artifact identity.

    A list must be a complete split set with unique split.no indices and tensor
    names. Later shards may omit common metadata; any repeated values must agree.
    Shard IDs derive from split.no, and per-file alignments are preserved. For a
    split set artifact_digest must identify the full set, supplied by the caller.
    GGUF inventories, not config-derived tensors, determine parameter totals.
    Missing output weights do not create an extra resident tied tensor. Published
    size fields remain null: an observed file size is not a published reference.
    """
    values, shards = assemble_gguf_shards(metadata)
    descriptors = [descriptor for shard in shards for descriptor in shard.tensors]
    config = _gguf_config(values, descriptors)
    digest = shards[0].metadata_digest
    if len(shards) > 1:
        # Stable under caller list order; still only a metadata digest.
        manifest = [(index, shard.metadata_digest) for index, shard in enumerate(shards)]
        digest = sha256(json.dumps(manifest, separators=(",", ":")).encode("utf-8")).hexdigest()
    model = normalize_architecture(config, model_id=model_id, revision=revision, metadata_digest=digest)
    tensors, storage = _weight_inventory(shards, shard_id)
    total = active = 0
    for descriptor, tensor in zip(descriptors, tensors, strict=True):
        role = tensor.role
        if model.architecture == "qwen3_moe":
            match = re.fullmatch(r"blk\.(\d+)\.attn_([qk])_norm\.weight", descriptor.name)
            if match:
                index = int(match[1])
                if index >= len(model.layers) or descriptor.shape != (model.layers[index].key_dimension,):
                    raise ValidationError("Qwen3-MoE GGUF Q/K norm shape must be [head_dim]")
            if re.fullmatch(r"blk\.\d+\.attn_[qkvo]\.bias", descriptor.name):
                raise UnresolvedMetadata("unsupported_bias_layout", "Qwen3-MoE requires bias-free projections")
        size = math.prod(descriptor.shape)
        total += size
        if total > MAX_PARAMETERS:
            raise GGUFError("GGUF model parameter count overflow")
        if role == "expert":
            layer_index = int(descriptor.name.split(".")[1])
            if layer_index >= len(model.layers):
                raise ValidationError("GGUF expert tensor references an absent layer")
            layer = model.layers[layer_index]
            if len(descriptor.shape) != 3 or not layer.expert_count or descriptor.shape[-1] != layer.expert_count:
                raise ValidationError("GGUF expert tensor shape disagrees with expert_count")
            if model.architecture == "qwen3_moe":
                hidden, width = config["hidden_size"], config["moe_intermediate_size"]
                expected = (width, hidden) if ".ffn_down_exps." in descriptor.name else (hidden, width)
                if descriptor.shape[:2] != expected:
                    raise ValidationError("Qwen3-MoE GGUF expert tensor shape disagrees with feed-forward geometry")
            active += size // layer.expert_count * layer.active_experts
        else:
            if model.architecture in ("qwen2_moe", "qwen3_moe") and (role == "unclassified" or "exps" in descriptor.name):
                raise UnresolvedMetadata("unsupported_tensor_role", "cannot determine expert activation for tensor")
            active += size
    model = replace(model, tensors=tensors, total_parameters=total, active_parameters=active)
    quantization = Quantization(schema_version=SCHEMA_VERSION, id=quantization_id, model_id=model_id,
                                artifact_digest=artifact_digest, revision=artifact_revision,
                                tensors=storage, published_tensor_bytes=None, published_file_bytes=None)
    return model, quantization
