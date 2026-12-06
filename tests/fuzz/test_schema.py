"""Mutate the tool schema grammar and its synthetic argument values."""

from copy import deepcopy
from random import Random
from unittest.mock import patch

from modellab.suites import schema
from tests.fuzz.support import CANARY, FuzzTest, iterations

BASE = {
    "type": "object",
    "required": ["count", "labels"],
    "additionalProperties": False,
    "properties": {
        "count": {"type": "integer", "minimum": 0, "maximum": 9},
        "labels": {"type": "array", "items": {"type": "string", "maxLength": 8}},
    },
}


class SchemaFuzz(FuzzTest):
    def test_mutated_tool_definitions_and_arguments(self):
        random = Random(41102)
        values = [None, True, 2**256, float("nan"), float("inf"), {}, [], [False], CANARY, "é", 2.5, 3.0]
        for index in range(iterations() * 3):
            tool = deepcopy(BASE)
            target = random.choice([tool, tool["properties"]["count"], tool["properties"]["labels"]])
            key = random.choice([*target, "enum", "unsupported"])
            if random.randrange(3) == 0:
                target.pop(key, None)
            else:
                target[key] = random.choice(values)
            with self.case(mutation=index):
                try:
                    schema.check_schema(tool)
                except schema.CaseError as error:
                    self.assertNotIn(CANARY, str(error))
                    continue
                args = random.choice(values + [{"count": random.randrange(12), "labels": ["é"]}])
                self.assertIs(type(schema.matches(args, tool)), bool)

    def test_nested_schema_is_rejected_with_static_error(self):
        value = {"type": "null"}
        for _ in range(30):
            value = {"type": "array", "items": value}
        with self.assertRaises(schema.CaseError):
            schema.check_schema(value)

    def test_enum_uniqueness_does_not_compare_every_pair(self):
        values = list(range(128))
        with patch.object(schema, "equal", wraps=schema.equal) as compare:
            schema.check_schema({"type": "integer", "enum": values})
        self.assertLessEqual(compare.call_count, len(values))

    def test_enum_retains_json_equality_for_numbers_and_boolean_values(self):
        with self.assertRaisesRegex(schema.CaseError, "duplicate"):
            schema.check_schema({"type": "array", "enum": [[{"a": 1, "b": False}], [{"b": False, "a": 1.0}]]})
        schema.check_schema({"type": "array", "enum": [[{"a": True}], [{"a": 1}]]})
