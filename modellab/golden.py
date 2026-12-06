"""Extract reviewable tensor inventories from local GGUF prefixes."""

from collections.abc import Sequence
import re
from typing import BinaryIO, NotRequired, TypedDict

from modellab.domain import ValidationError
from modellab.metadata.gguf import GGUFMetadata, assemble_gguf_shards, gguf_shard_info, read_gguf, reconcile_gguf_size


class GoldenTensor(TypedDict):
    name: str
    shape: list[int]
    ggml_type: int
    offset: int


class GoldenInventory(TypedDict):
    file_bytes: int
    data_offset: int
    alignment: int
    tensors: list[GoldenTensor]
    split_index: NotRequired[int]
    split_count: NotRequired[int]


class GoldenIdentity(TypedDict):
    schema_version: int
    fixture_id: str
    architecture: str | None
    revision: str
    artifact_sha256: str


class GoldenRecord(GoldenIdentity, GoldenInventory):
    pass


class GoldenSplitRecord(GoldenIdentity):
    shards: list[GoldenInventory]


def _validate_identity(fixture_id: str, revision: str, artifact_sha256: str) -> None:
    if len(fixture_id) > 64 or re.fullmatch(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", fixture_id) is None:
        raise ValidationError("expected a neutral lowercase fixture ID")
    if re.fullmatch(r"(?:[a-f0-9]{40}|[a-f0-9]{64})", revision) is None:
        raise ValidationError("expected a pinned hexadecimal revision")
    if re.fullmatch(r"[a-f0-9]{64}", artifact_sha256) is None:
        raise ValidationError("expected the full-artifact SHA-256")


def _identity(values: dict[str, object], fixture_id: str, revision: str, artifact_sha256: str) -> GoldenIdentity:
    architecture = values.get("general.architecture")
    if architecture is not None and (not isinstance(architecture, str) or not architecture.strip()):
        raise ValidationError("GGUF architecture must be a nonempty string")
    return {
        "schema_version": 1,
        "fixture_id": fixture_id,
        "architecture": architecture,
        "revision": revision,
        "artifact_sha256": artifact_sha256,
    }


def _inventory(metadata: GGUFMetadata) -> GoldenInventory:
    index, count = gguf_shard_info(metadata)
    reconcile_gguf_size(metadata)
    record: GoldenInventory = {
        "file_bytes": metadata.file_size,
        "data_offset": metadata.data_offset,
        "alignment": metadata.alignment,
        "tensors": [{"name": tensor.name, "shape": list(tensor.shape), "ggml_type": tensor.ggml_type, "offset": tensor.offset}
                    for tensor in metadata.tensors],
    }
    if count > 1:
        record["split_index"] = index
        record["split_count"] = count
    return record


def extract_golden(stream: BinaryIO, *, fixture_id: str, revision: str, artifact_sha256: str,
                   file_bytes: int) -> GoldenRecord:
    """Project one file's directory, including an independently verified split member."""
    _validate_identity(fixture_id, revision, artifact_sha256)
    metadata = read_gguf(stream, declared_file_size=file_bytes)
    return {**_identity(metadata.values, fixture_id, revision, artifact_sha256), **_inventory(metadata)}


def extract_golden_shards(headers: Sequence[tuple[BinaryIO, int]], *, fixture_id: str, revision: str,
                          artifact_sha256: str) -> GoldenSplitRecord:
    """Project a complete split set with an independent inventory for each file."""
    _validate_identity(fixture_id, revision, artifact_sha256)
    metadata = [read_gguf(stream, declared_file_size=size) for stream, size in headers]
    values, shards = assemble_gguf_shards(metadata)
    return {**_identity(values, fixture_id, revision, artifact_sha256),
            "shards": [_inventory(shard) for shard in shards]}
