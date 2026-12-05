"""Exact answer comparison under explicit, versioned normalization rules."""

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import re

from modellab.engines import GenerationResponse
from modellab.suites import Evaluation
from modellab.suites.schema import CaseError, cases_document, fields, text


NORMALIZATIONS = ("trim-v1", "casefold-v1", "numeric-v1")


def normalize(answer: str, mode: str) -> str | Decimal:
    answer = answer.strip()
    if mode == "trim-v1":
        return answer
    if mode == "casefold-v1":
        return answer.casefold()
    if mode != "numeric-v1":
        raise CaseError("unsupported normalization version")
    if len(answer) > 4096 or re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", answer) is None:
        raise CaseError("invalid numeric answer")
    try:
        number = Decimal(answer)
        if not number.is_finite() or abs(number.adjusted()) > 10000:
            raise CaseError("numeric answer exceeds limits")
        return number
    except InvalidOperation:
        raise CaseError("invalid numeric answer") from None


@dataclass(frozen=True)
class ReasoningCase:
    id: str = field(repr=False)
    prompt: str = field(repr=False)
    answer: str = field(repr=False)
    normalization: str


def load_cases(document: object) -> tuple[ReasoningCase, ...]:
    cases = []
    for row in cases_document(document, "reasoning"):
        row = fields(row, {"id", "prompt", "answer", "normalization"})
        if row["normalization"] not in NORMALIZATIONS:
            raise CaseError("unsupported normalization version")
        answer = text(row["answer"])
        normalize(answer, row["normalization"])
        cases.append(ReasoningCase(row["id"], text(row["prompt"]), answer, row["normalization"]))
    return tuple(cases)


def evaluate(case: ReasoningCase, response: GenerationResponse) -> Evaluation:
    if response.tool_calls or not response.text.strip():
        return Evaluation(False, True)
    try:
        answer = normalize(response.text, case.normalization)
    except CaseError:
        return Evaluation(False, True)
    return Evaluation(answer == normalize(case.answer, case.normalization), False)
