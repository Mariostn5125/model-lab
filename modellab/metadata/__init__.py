"""Offline metadata readers; no model downloads or tensor payload loading.

Config normalization returns a domain Model or raises UnresolvedMetadata with
an explicit reason. GGUF reading preserves physical descriptors separately;
normalization returns a Model and Quantization using caller-supplied identity.
"""

from modellab.metadata.architectures import UnresolvedMetadata
from modellab.metadata.config import load_config, normalize_config
from modellab.metadata.gguf import load_gguf, normalize_gguf, read_gguf

__all__ = [
    "UnresolvedMetadata", "load_config", "normalize_config", "load_gguf",
    "read_gguf", "normalize_gguf",
]
