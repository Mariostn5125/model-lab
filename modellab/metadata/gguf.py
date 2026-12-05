"""Bounded little-endian GGUF v2/v3 metadata and tensor-directory reader.

No tensor payload or alignment padding is read. A seekable binary stream supplies
the file size for range checks. Physical shapes retain GGUF order (fastest axis
first); domain Tensor shapes reverse it to logical output/input order.

The initial storage whitelist is F32, F16, Q4_0 and Q8_0. Other types and nested
metadata arrays fail explicitly. Block spans here validate file ranges only;
runtime weight placement/accounting remains a separate milestone. A digest of
the metadata prefix is NOT a digest of the complete artifact.
"""

from dataclasses import dataclass, fields, replace
from hashlib import sha256
import math
from pathlib import Path
import re
import struct
from typing import BinaryIO

from modellab.domain import Model, Quantization, SCHEMA_VERSION, Tensor, TensorStorage, ValidationError
from modellab.metadata.architectures import MAX_PARAMETERS, UnresolvedMetadata, normalize_architecture


MAX_OFFSET = 2**63 - 1
# name, elements/block, payload bytes/block, scale bytes/block, unquantized
_STORAGE: dict[int, tuple[str, int, int, int, bool]] = {
    0: ("f32", 1, 4, 0, True),
    1: ("f16", 1, 2, 0, True),
    2: ("q4_0", 32, 16, 2, False),
    8: ("q8_0", 32, 32, 2, False),
}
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


def read_gguf(stream: BinaryIO, *, limits: GGUFLimits | None = None) -> GGUFMetadata:
    """Read from offset zero, stopping at directory_end without closing stream."""
    limits = limits or GGUFLimits()
    reader = _Reader(stream, limits)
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
        if kind not in _STORAGE:
            raise GGUFError("unsupported GGML tensor type")
        _, block, payload, overhead, _ = _STORAGE[kind]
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
    if data_offset > reader.size:
        raise GGUFError("truncated GGUF alignment padding")
    end = 0
    for tensor in sorted(tensors, key=lambda item: item.offset):
        if tensor.offset < end:
            raise GGUFError("overlapping GGUF tensor ranges")
        if tensor.offset > MAX_OFFSET - data_offset - tensor.stored_bytes:
            raise GGUFError("GGUF absolute tensor range overflow")
        end = tensor.offset + tensor.stored_bytes
        if end > reader.size - data_offset:
            raise GGUFError("truncated GGUF tensor data range")
    return GGUFMetadata(version, values, tuple(tensors), alignment, directory_end,
                        data_offset, reader.size, reader.digest.hexdigest())


def load_gguf(path: str | Path, *, limits: GGUFLimits | None = None) -> GGUFMetadata:
    with Path(path).open("rb") as stream:
        return read_gguf(stream, limits=limits)


def _gguf_config(metadata: GGUFMetadata) -> dict[str, object]:
    values = metadata.values
    family = values.get("general.architecture")
    if family not in ("llama", "qwen2moe"):
        raise UnresolvedMetadata("unsupported_architecture", "GGUF rules support llama and qwen2moe")
    split_count = values.get("split.count", 1)
    if type(split_count) is not int or split_count != 1:
        raise UnresolvedMetadata("incomplete_shards", "multi-shard normalization requires all shard inventories")
    if not metadata.tensors:
        raise UnresolvedMetadata("missing_tensors", "GGUF contains no tensors")
    prefix = str(family) + "."
    mapping = {
        "num_hidden_layers": "block_count", "hidden_size": "embedding_length",
        "num_attention_heads": "attention.head_count", "num_key_value_heads": "attention.head_count_kv",
        "intermediate_size": "feed_forward_length", "max_position_embeddings": "context_length",
        "head_dim": "attention.key_length", "mtp_head_count": "nextn_predict_layers",
    }
    config: dict[str, object] = {"model_type": "llama" if family == "llama" else "qwen2_moe"}
    for key, suffix in mapping.items():
        if prefix + suffix in values:
            config[key] = values[prefix + suffix]
    # Vocabulary count is required for architecture normalization. GGUF stores
    # the vocabulary in metadata or in token_embd's second (slow) dimension.
    embedding = next((tensor for tensor in metadata.tensors if tensor.name == "token_embd.weight"), None)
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
    if family == "qwen2moe":
        for key, suffix in (
            ("num_experts", "expert_count"), ("num_experts_per_tok", "expert_used_count"),
            ("moe_intermediate_size", "expert_feed_forward_length"),
            ("shared_expert_intermediate_size", "expert_shared_feed_forward_length"),
        ):
            if prefix + suffix in values:
                config[key] = values[prefix + suffix]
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


def normalize_gguf(metadata: GGUFMetadata, *, model_id: str, revision: str,
                   quantization_id: str, artifact_revision: str, artifact_digest: str,
                   shard_id: str = "shard-0") -> tuple[Model, Quantization]:
    """Normalize observed tensors; caller supplies the FULL artifact identity.

    GGUF inventories, not config-derived tensors, determine parameter totals.
    Missing output weights do not create an extra resident tied tensor. Published
    size fields remain null: an observed file size is not a published reference.
    """
    model = normalize_architecture(_gguf_config(metadata), model_id=model_id,
                                   revision=revision, metadata_digest=metadata.metadata_digest)
    tensors: list[Tensor] = []
    storage: list[TensorStorage] = []
    total = active = 0
    for descriptor in metadata.tensors:
        role = _role(descriptor.name)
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
            active += size // layer.expert_count * layer.active_experts
        else:
            if model.architecture == "qwen2_moe" and (role == "unclassified" or "exps" in descriptor.name):
                raise UnresolvedMetadata("unsupported_tensor_role", "cannot determine expert activation for tensor")
            active += size
        tensors.append(Tensor(name=descriptor.name, shape=list(reversed(descriptor.shape)),
                              role=role, tied_to=None))
        name, block, payload, overhead, plain = _STORAGE[descriptor.ggml_type]
        storage.append(TensorStorage(tensor_name=descriptor.name, storage_type=name,
                                     block_elements=block, block_bytes=payload, overhead_bytes=overhead,
                                     alignment_bytes=metadata.alignment, shard_id=shard_id,
                                     unquantized=plain))
    model = replace(model, tensors=tensors, total_parameters=total, active_parameters=active)
    quantization = Quantization(schema_version=SCHEMA_VERSION, id=quantization_id, model_id=model_id,
                                artifact_digest=artifact_digest, revision=artifact_revision,
                                tensors=storage, published_tensor_bytes=None, published_file_bytes=None)
    return model, quantization
