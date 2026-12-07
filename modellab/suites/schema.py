"""Deliberately restricted JSON Schema validation; no references or execution.

Every schema node requires one type. Unsupported keywords fail before any run.
Error messages are static: neither schema property names nor data are echoed.
"""

from hashlib import sha256
import json
import math
from pathlib import Path

from modellab.privacy import open_case
from modellab.errors import UserError


class CaseError(UserError):
    """Invalid suite input, with a sanitized diagnostic."""


def _pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise CaseError("duplicate JSON field")
        result[key] = value
    return result


def _constant(value: str) -> object:
    raise CaseError("non-finite JSON value")


def json_value(value: object, depth: int = 0) -> bool:
    if depth > 32:
        return False
    if value is None or type(value) in (str, bool, int):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if isinstance(value, list):
        return all(json_value(item, depth + 1) for item in value)
    if isinstance(value, dict):
        return all(isinstance(key, str) and json_value(item, depth + 1) for key, item in value.items())
    return False


def read_json(path: Path) -> object:
    try:
        return read_json_document(path.resolve(strict=True))[0]
    except (OSError, RuntimeError):
        raise CaseError("invalid or unreadable case JSON") from None


def read_json_document(path: Path, *, private: bool = False) -> tuple[object, str]:
    try:
        with open_case(path, single_link=private) as handle:
            raw = handle.read(4 * 1024 * 1024 + 1)
        if len(raw) > 4 * 1024 * 1024:
            raise CaseError("case file exceeds size limit")
        value = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant)
        if not json_value(value):
            raise CaseError("case file exceeds JSON limits")
        return value, sha256(raw).hexdigest()
    except (OSError, ValueError, UnicodeError, RecursionError):
        raise CaseError("invalid or unreadable case JSON") from None


def fields(value: object, required: set[str], optional: set[str] = frozenset()) -> dict[str, object]:
    if not isinstance(value, dict) or not required <= value.keys() or value.keys() - required - optional:
        raise CaseError("missing or unsupported case fields")
    return value


def text(value: object, maximum: int = 65536) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise CaseError("invalid case text")
    return value


def cases_document(value: object, suite: str, *, versions: tuple[int, ...] = (1,)) -> list[object]:
    document = fields(value, {"schema_version", "suite", "cases"})
    if type(document["schema_version"]) is not int or document["schema_version"] not in versions or document["suite"] != suite:
        raise CaseError("unsupported case schema version or suite")
    rows = document["cases"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= 1000:
        raise CaseError("suite requires between one and 1000 cases")
    identifiers = [text(row.get("id"), 128) if isinstance(row, dict) else None for row in rows]
    if None in identifiers or len(set(identifiers)) != len(identifiers):
        raise CaseError("invalid or duplicate case identifiers")
    return rows


def equal(left: object, right: object) -> bool:
    """JSON equality, distinguishing booleans from numbers (including in enums)."""
    if type(left) in (int, float) and type(right) in (int, float):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal(left[key], right[key]) for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(equal(a, b) for a, b in zip(left, right))
    return left == right


def _enum_key(value: object) -> tuple:
    """Hashable form with the same equality as validated JSON values."""
    if isinstance(value, dict):
        return (dict, frozenset((key, _enum_key(item)) for key, item in value.items()))
    if isinstance(value, list):
        return (list, tuple(_enum_key(item) for item in value))
    if type(value) in (int, float):
        return (int, value)
    return (type(value), value)


KEYWORDS = {
    "type", "required", "properties", "additionalProperties", "enum", "items",
    "minimum", "maximum", "minLength", "maxLength",
}
TYPES = {"object", "array", "string", "integer", "number", "boolean", "null"}


def check_schema(schema: object, depth: int = 0) -> None:
    if depth > 24 or not isinstance(schema, dict) or schema.keys() - KEYWORDS:
        raise CaseError("unsupported schema keyword or structure")
    kind = schema.get("type")
    if not isinstance(kind, str) or kind not in TYPES:
        raise CaseError("schema requires one supported type")
    groups = {"object": {"properties", "required", "additionalProperties"}, "array": {"items"},
              "string": {"minLength", "maxLength"}, "integer": {"minimum", "maximum"},
              "number": {"minimum", "maximum"}, "boolean": set(), "null": set()}
    if schema.keys() - {"type", "enum"} - groups[kind]:
        raise CaseError("schema keyword is incompatible with type")
    if kind == "object":
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        if (not isinstance(properties, dict) or len(properties) > 256 or any(not isinstance(key, str) for key in properties)
                or not isinstance(required, list) or any(not isinstance(key, str) for key in required)
                or len(set(required)) != len(required) or any(key not in properties for key in required)
                or type(schema.get("additionalProperties", True)) is not bool):
            raise CaseError("invalid object schema")
        for child in properties.values():
            check_schema(child, depth + 1)
    if "items" in schema:
        check_schema(schema["items"], depth + 1)
    for key in ("minLength", "maxLength"):
        if key in schema and (type(schema[key]) is not int or schema[key] < 0):
            raise CaseError("invalid schema string bound")
    for key in ("minimum", "maximum"):
        if key in schema and (type(schema[key]) not in (int, float) or not json_value(schema[key])):
            raise CaseError("invalid schema numeric bound")
    for low, high in (("minimum", "maximum"), ("minLength", "maxLength")):
        if low in schema and high in schema and schema[low] > schema[high]:
            raise CaseError("reversed schema bounds")
    if "enum" in schema:
        values = schema["enum"]
        without_enum = {key: value for key, value in schema.items() if key != "enum"}
        if not isinstance(values, list) or not 1 <= len(values) <= 256 or not json_value(values):
            raise CaseError("invalid schema enum")
        if any(not matches(value, without_enum) for value in values):
            raise CaseError("enum does not satisfy schema")
        if len({_enum_key(value) for value in values}) != len(values):
            raise CaseError("duplicate schema enum values")


def matches(value: object, schema: dict[str, object]) -> bool:
    """Validate data against an already checked schema. No coercion or defaults."""
    if not json_value(value):
        return False
    kind = schema["type"]
    types = {"object": isinstance(value, dict), "array": isinstance(value, list), "string": isinstance(value, str),
             "integer": type(value) is int or (type(value) is float and value.is_integer()),
             "number": type(value) in (int, float), "boolean": type(value) is bool, "null": value is None}
    if not types[kind] or ("enum" in schema and not any(equal(value, item) for item in schema["enum"])):
        return False
    if kind == "object":
        properties = schema.get("properties", {})
        if any(key not in value for key in schema.get("required", [])):
            return False
        if schema.get("additionalProperties", True) is False and value.keys() - properties.keys():
            return False
        return all(key not in properties or matches(item, properties[key]) for key, item in value.items())
    if kind == "array" and "items" in schema:
        return all(matches(item, schema["items"]) for item in value)
    if kind == "string":
        return schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", len(value))
    if kind in ("integer", "number"):
        return schema.get("minimum", value) <= value <= schema.get("maximum", value)
    return True
