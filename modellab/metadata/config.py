"""Bounded config.json loading and deterministic architecture normalization.

Only logical geometry is derived: quantization storage and artifact digests
cannot be established from config.json alone. No Quantization is fabricated.
Unknown JSON fields may contain ordinary model settings and are retained in the
metadata digest; unsupported architecture/layout selectors are handled by rules.
"""

from hashlib import sha256
import json
from pathlib import Path

from modellab.domain import Model, ValidationError
from modellab.metadata.architectures import normalize_architecture


MAX_CONFIG_BYTES = 2 * 1024 * 1024


def _object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValidationError("config.json: duplicate field")
        result[key] = value
    return result


def _constant(value: str) -> object:
    raise ValidationError("config.json: non-finite number")


def normalize_config(config: dict[str, object], *, model_id: str, revision: str) -> Model:
    if not isinstance(config, dict) or any(type(key) is not str for key in config):
        raise ValidationError("config.json: expected an object with string keys")
    try:
        canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, RecursionError, UnicodeError) as error:
        raise ValidationError("config.json: expected finite JSON data") from error
    if len(canonical) > MAX_CONFIG_BYTES:
        raise ValidationError("config.json: exceeds byte limit")
    return normalize_architecture(config, model_id=model_id, revision=revision,
                                  metadata_digest=sha256(canonical).hexdigest())


def load_config(path: str | Path, *, model_id: str, revision: str) -> Model:
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_CONFIG_BYTES + 1)
    if len(raw) > MAX_CONFIG_BYTES:
        raise ValidationError("config.json: exceeds byte limit")
    try:
        config = json.loads(raw.decode("utf-8"), object_pairs_hook=_object, parse_constant=_constant)
    except (ValueError, UnicodeError, RecursionError) as error:
        raise ValidationError("config.json: invalid JSON") from error
    return normalize_config(config, model_id=model_id, revision=revision)
