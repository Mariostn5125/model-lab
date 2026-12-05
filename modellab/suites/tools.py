"""Pure tool-call scoring. Tool names are data; no tool is ever executed."""

from collections import Counter
from dataclasses import dataclass, field

from modellab.engines import GenerationRequest, GenerationResponse, Message, ToolDefinition
from modellab.suites import Evaluation
from modellab.suites.schema import CaseError, cases_document, check_schema, equal, fields, matches, text


@dataclass(frozen=True)
class ToolCase:
    id: str = field(repr=False)
    prompt: str = field(repr=False)
    tools: tuple[ToolDefinition, ...] = field(repr=False)
    expected: tuple[dict[str, object], ...] = field(repr=False)


def load_cases(document: object) -> tuple[ToolCase, ...]:
    cases = []
    for row in cases_document(document, "tools"):
        row = fields(row, {"id", "prompt", "tools", "expected_calls"})
        definitions, expected = row["tools"], row["expected_calls"]
        if not isinstance(definitions, list) or not 1 <= len(definitions) <= 64:
            raise CaseError("tool cases require between one and 64 definitions")
        if not isinstance(expected, list) or len(expected) > 64:
            raise CaseError("invalid expected calls")
        tools = []
        for definition in definitions:
            definition = fields(definition, {"name", "parameters"}, {"description"})
            check_schema(definition["parameters"])
            if definition["parameters"]["type"] != "object":
                raise CaseError("function parameters must use object schema")
            tools.append(ToolDefinition(text(definition["name"], 64), definition["parameters"], definition.get("description", "")))
        try:
            GenerationRequest("synthetic-validation", (Message("user", text(row["prompt"])),), tools=tuple(tools)).validate()
        except (ValueError, TypeError):
            raise CaseError("invalid tool definitions") from None
        by_name = {tool.name: tool for tool in tools}
        for call in expected:
            call = fields(call, {"name", "arguments"})
            if not isinstance(call["name"], str) or call["name"] not in by_name:
                raise CaseError("expected function is not defined")
            if not matches(call["arguments"], by_name[call["name"]].parameters):
                raise CaseError("expected arguments violate schema")
        cases.append(ToolCase(row["id"], row["prompt"], tuple(tools), tuple(expected)))
    return tuple(cases)


def evaluate(case: ToolCase, response: GenerationResponse) -> Evaluation:
    definitions = {tool.name: tool for tool in case.tools}
    expected_names = Counter(call["name"] for call in case.expected)
    actual_names = Counter(call.name for call in response.tool_calls)
    choice = all(name in expected_names for name in actual_names)
    required = all(actual_names[name] >= count for name, count in expected_names.items())
    valid = all(call.name in definitions and matches(call.arguments, definitions[call.name].parameters)
                for call in response.tool_calls)
    remaining = list(case.expected)
    exact = True
    for call in response.tool_calls:
        match = next((index for index, expected in enumerate(remaining)
                      if call.name == expected["name"] and equal(call.arguments, expected["arguments"])), None)
        if match is None:
            exact = False
        else:
            remaining.pop(match)
    exact = exact and not remaining
    invalid = not valid or (not response.tool_calls and not response.text.strip())
    components = {"function_choice": choice, "required_calls": required, "arguments_valid": valid,
                  "arguments_match": exact}
    return Evaluation(all(components.values()) and not invalid, invalid, components)
