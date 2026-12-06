"""Pure tool-call scoring. Tool names are data; no tool is ever executed."""

from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import zip_longest

from modellab.domain import Metric
from modellab.engines import ErrorCode, GenerationRequest, GenerationResponse, Message, ToolCall, ToolDefinition
from modellab.privacy import TOOL_CATEGORIES, TOOL_CATEGORY_MEASURES
from modellab.suites import Evaluation
from modellab.suites.schema import CaseError, cases_document, check_schema, equal, fields, json_value, matches, text

ArgumentPath = tuple[str | int, ...]


def _number(value: int | float) -> Fraction:
    return Fraction(str(value) if type(value) is float else value)


@dataclass(frozen=True)
class ToolCase:
    id: str = field(repr=False)
    prompt: str = field(repr=False)
    tools: tuple[ToolDefinition, ...] = field(repr=False)
    expected: tuple[dict[str, object], ...] = field(repr=False)
    category: str | None = None
    history: tuple[Message, ...] = field(default=(), repr=False)
    tolerances: tuple[dict[ArgumentPath, Fraction], ...] = field(default=(), repr=False)


def _call(value: object, schemas: dict[str, ToolDefinition], *, historical: bool = False,
          version: int = 1) -> dict[str, object]:
    call = fields(value, {"name", "arguments", "id"} if historical else {"name", "arguments"},
                  {"tolerances"} if not historical and version == 2 else frozenset())
    name = call["name"]
    if not isinstance(name, str) or name not in schemas:
        raise CaseError("expected or historical function is not defined")
    if not matches(call["arguments"], schemas[name].parameters):
        raise CaseError("expected or historical arguments violate schema")
    return call


def _history(value: object, schemas: dict[str, ToolDefinition]) -> tuple[Message, ...]:
    if not isinstance(value, list) or not 1 <= len(value) <= 32:
        raise CaseError("invalid conversation history")
    messages = []
    for row in value:
        row = fields(row, {"role"}, {"content", "tool_calls", "tool_call_id"})
        role = row["role"]
        if role == "assistant" and "tool_calls" in row:
            fields(row, {"role", "tool_calls"}, {"content"})
            calls = row["tool_calls"]
            if not isinstance(calls, list) or not 1 <= len(calls) <= 64:
                raise CaseError("invalid historical tool calls")
            parsed = [_call(call, schemas, historical=True) for call in calls]
            messages.append(Message("assistant", text(row["content"]) if "content" in row else "", tuple(
                ToolCall(text(call["id"], 128), call["name"], call["arguments"]) for call in parsed)))
        elif role == "tool":
            fields(row, {"role", "content", "tool_call_id"})
            messages.append(Message("tool", text(row["content"]), tool_call_id=text(row["tool_call_id"], 128)))
        elif role in ("user", "assistant"):
            fields(row, {"role", "content"})
            messages.append(Message(role, text(row["content"])))
        else:
            raise CaseError("unsupported conversation history role")
    if not any(message.tool_calls for message in messages):
        raise CaseError("multi-turn cases need a historical tool call and result")
    return tuple(messages)


def _tolerances(call: dict[str, object]) -> dict[ArgumentPath, Fraction]:
    rows = call.get("tolerances", [])
    if not isinstance(rows, list) or len(rows) > 64:
        raise CaseError("invalid argument tolerances")
    limits = {}
    for row in rows:
        rule = fields(row, {"path", "absolute"})
        path, bound = rule["path"], rule["absolute"]
        if (not isinstance(path, list) or not 1 <= len(path) <= 24 or
                type(bound) not in (int, float) or not json_value(bound) or bound < 0):
            raise CaseError("invalid argument tolerance")
        target = call["arguments"]
        for part in path:
            if isinstance(target, dict) and isinstance(part, str) and part in target:
                target = target[part]
            elif isinstance(target, list) and type(part) is int and 0 <= part < len(target):
                target = target[part]
            else:
                raise CaseError("argument tolerance path must address an expected number")
        key = tuple(path)
        if type(target) not in (int, float) or key in limits:
            raise CaseError("argument tolerance path must address a distinct expected number")
        limits[key] = _number(bound)
    return limits


def load_cases(document: object) -> tuple[ToolCase, ...]:
    cases = []
    rows = cases_document(document, "tools", versions=(1, 2))
    version = document["schema_version"]
    for row in rows:
        required = {"id", "prompt", "tools", "expected_calls"}
        row = fields(row, required | {"category"}, {"history"}) if version == 2 else fields(row, required)
        category = row.get("category")
        if version == 2 and category not in TOOL_CATEGORIES:
            raise CaseError("unsupported tool case category")
        if ("history" in row) != (category == "multi_turn"):
            raise CaseError("conversation history is required for multi-turn cases only")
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
        by_name = {tool.name: tool for tool in tools}
        history = _history(row["history"], by_name) if "history" in row else ()
        try:
            GenerationRequest("synthetic-validation", (*history, Message("user", text(row["prompt"]))),
                              tools=tuple(tools)).validate()
        except (ValueError, TypeError):
            raise CaseError("invalid tool definitions") from None
        expected = tuple(_call(call, by_name, version=version) for call in expected)
        if category in ("irrelevance", "missing_info") and expected:
            raise CaseError("no-call categories require an empty reference")
        cases.append(ToolCase(row["id"], row["prompt"], tuple(tools), expected, category, history,
                              tuple(_tolerances(call) for call in expected)))
    return tuple(cases)


def _close(actual: object, expected: object, limits: dict[ArgumentPath, Fraction], path: ArgumentPath = ()) -> bool:
    if not limits:
        return equal(actual, expected)
    if path in limits:
        return type(actual) in (int, float) and abs(_number(actual) - _number(expected)) <= limits[path]
    if isinstance(expected, dict):
        return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
            _close(actual[key], value, limits, (*path, key)) for key, value in expected.items())
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(
            _close(item, value, limits, (*path, index)) for index, (item, value) in enumerate(zip(actual, expected)))
    return equal(actual, expected)


def _match_calls(case: ToolCase, calls: tuple[ToolCall, ...]) -> bool:
    # Tolerance windows can overlap. Use augmenting paths to find a one-to-one
    # match wherever one exists, independently of response order.
    edges = [tuple(index for index, expected in enumerate(case.expected)
                   if call.name == expected["name"] and _close(call.arguments, expected["arguments"],
                                                               case.tolerances[index] if case.tolerances else {}))
             for call in calls]
    paired: dict[int, int] = {}

    def assign(call: int, seen: set[int]) -> bool:
        for index in edges[call]:
            if index not in seen:
                seen.add(index)
                if index not in paired or assign(paired[index], seen):
                    paired[index] = call
                    return True
        return False

    return all(assign(index, set()) for index in range(len(calls)))


def evaluate(case: ToolCase, response: GenerationResponse) -> Evaluation:
    definitions = {tool.name: tool for tool in case.tools}
    expected_names = Counter(call["name"] for call in case.expected)
    actual_names = Counter(call.name for call in response.tool_calls)
    choice = all(name in expected_names for name in actual_names)
    required = all(actual_names[name] >= count for name, count in expected_names.items())
    valid = all(call.name in definitions and matches(call.arguments, definitions[call.name].parameters)
                for call in response.tool_calls)
    exact = valid and actual_names == expected_names and _match_calls(case, response.tool_calls)
    invalid = not valid or (not response.tool_calls and not response.text.strip()
                            and (case.category is None or bool(case.expected)))
    components = {"function_choice": choice, "required_calls": required, "arguments_valid": valid,
                  "arguments_match": exact}
    return Evaluation(all(components.values()) and not invalid, invalid, components)


def category_metrics(cases: tuple[ToolCase, ...], observations: list[Evaluation | ErrorCode], *,
                     min_count: int | None) -> dict[str, Metric]:
    groups: dict[str, list[Evaluation]] = {case.category: [] for case in cases if case.category is not None}
    for case, score in zip(cases, observations):
        if case.category is not None and isinstance(score, Evaluation):
            groups[case.category].append(score)
    # Counts or scores for a single suppressed category could be recovered by
    # subtracting all the published groups from the suite totals.
    if min_count is not None and any(len(scores) < min_count for scores in groups.values()):
        return {}
    metrics = {}
    for category in TOOL_CATEGORIES:
        if category not in groups:
            continue
        scores = groups[category]
        evaluated, passed = len(scores), sum(score.passed for score in scores)
        values = {"evaluated_count": evaluated, "passed_count": passed, "invalid_outputs": sum(score.invalid for score in scores),
                  "pass_rate": passed / evaluated if evaluated else None}
        metrics.update({f"tools_{category}_{name}": Metric(unit=unit, value=values[name], uncertainty=None)
                        for name, unit in TOOL_CATEGORY_MEASURES.items()})
    return metrics


def select_cases(cases: tuple[ToolCase, ...], size: str) -> tuple[ToolCase, ...]:
    """Select stable, category-stratified public cases without a random seed."""
    if size not in ("small", "medium", "big"):
        raise CaseError("invalid tool test set size")
    if size == "big":
        return cases
    target = min(len(cases), 5 if size == "small" else 20)
    groups: dict[str, list[ToolCase]] = {}
    for case in sorted(cases, key=lambda case: (case.category or "", case.id)):
        groups.setdefault(case.category or "", []).append(case)
    strata = list(groups.values())
    if len(strata) > target:
        return tuple(strata[index * len(strata) // target][0] for index in range(target))
    return tuple(case for layer in zip_longest(*strata) for case in layer if case is not None)[:target]
