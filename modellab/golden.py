"""Extract reviewable tensor inventories from local public GGUF prefixes."""

import re
from typing import BinaryIO, TypedDict

from modellab.domain import ValidationError
from modellab.metadata import read_gguf


class GoldenTensor(TypedDict):
    name: str
    shape: list[int]
    ggml_type: int
    offset: int


class GoldenRecord(TypedDict):
    schema_version: int
    fixture_id: str
    architecture: str
    revision: str
    artifact_sha256: str
    file_bytes: int
    data_offset: int
    alignment: int
    tensors: list[GoldenTensor]


def extract_golden(stream: BinaryIO, *, fixture_id: str, revision: str, artifact_sha256: str,
                   file_bytes: int) -> GoldenRecord:
    """Project a single-file GGUF prefix onto its public inventory and supplied identity."""
    if len(fixture_id) > 64 or re.fullmatch(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", fixture_id) is None:
        raise ValidationError("expected a neutral lowercase fixture ID")
    if re.fullmatch(r"(?:[a-f0-9]{40}|[a-f0-9]{64})", revision) is None:
        raise ValidationError("expected a pinned hexadecimal revision")
    if re.fullmatch(r"[a-f0-9]{64}", artifact_sha256) is None:
        raise ValidationError("expected the published full-artifact SHA-256")
    metadata = read_gguf(stream, declared_file_size=file_bytes)
    architecture = metadata.values.get("general.architecture")
    if not isinstance(architecture, str) or architecture not in ("llama", "qwen2moe", "qwen3moe"):
        raise ValidationError("unsupported golden GGUF architecture")
    split_count = metadata.values.get("split.count", 1)
    if type(split_count) is not int or split_count != 1 or not metadata.tensors:
        raise ValidationError("golden extraction requires one complete tensor directory")
    last = max(metadata.tensors, key=lambda tensor: tensor.offset)
    end = last.offset + last.stored_bytes
    tail = metadata.file_size - metadata.data_offset - end
    if tail not in (0, (-end) % metadata.alignment):
        raise ValidationError("published file size disagrees with tensor end and final alignment")

    return {
        "schema_version": 1,
        "fixture_id": fixture_id,
        "architecture": architecture,
        "revision": revision,
        "artifact_sha256": artifact_sha256,
        "file_bytes": metadata.file_size,
        "data_offset": metadata.data_offset,
        "alignment": metadata.alignment,
        "tensors": [{"name": tensor.name, "shape": list(tensor.shape), "ggml_type": tensor.ggml_type, "offset": tensor.offset}
                    for tensor in metadata.tensors],
    }
