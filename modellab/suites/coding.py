"""Generate Python solutions and score call-based unit tests in isolation."""

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Literal

from modellab import privacy
from modellab.domain import ResultStatus
from modellab.engines import EngineAdapter, GenerationRequest, Message
from modellab.sampling import Sampling
from modellab.sandbox import Bubblewrap, ExecutionStatus
from modellab.suites.schema import CaseError, cases_document, equal, fields, json_value, read_json, text

SUITE_VERSION = "coding-v1"
PROMPT = "Return only Python source implementing the requested function. Do not include an explanation."
_FENCE = re.compile(r"\A```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n```\Z", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class UnitTest:
    args: tuple[object, ...] = field(repr=False)
    expected: object = field(repr=False)


@dataclass(frozen=True)
class CodingCase:
    id: str = field(repr=False)
    prompt: str = field(repr=False)
    function: str = field(repr=False)
    tests: tuple[UnitTest, ...] = field(repr=False)


@dataclass(frozen=True)
class CodingResult:
    status: ResultStatus
    reason_code: Literal["isolation_unavailable", "interrupted", "incomplete_suite"] | None
    passed: int | None
    failed: int | None
    timeouts: int | None

    def to_dict(self) -> dict[str, object]:
        return {"schema_version": 1, "suite": SUITE_VERSION, "status": self.status.value,
                "reason_code": self.reason_code, "passed_count": self.passed,
                "failed_count": self.failed, "timeout_count": self.timeouts}


def load_cases(document: object) -> tuple[CodingCase, ...]:
    cases = []
    for row in cases_document(document, "coding"):
        row = fields(row, {"id", "prompt", "function", "tests"})
        function = text(row["function"], 64)
        if re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*", function) is None:
            raise CaseError("invalid test function")
        if not isinstance(tests := row["tests"], list) or not 1 <= len(tests) <= 64:
            raise CaseError("coding cases require one to 64 unit tests")
        unit_tests = []
        for test in tests:
            test = fields(test, {"args", "expected"})
            args, expected = test["args"], test["expected"]
            if not isinstance(args, list) or len(args) > 16 or not json_value(args) or not json_value(expected):
                raise CaseError("invalid unit test data")
            unit_tests.append(UnitTest(tuple(args), expected))
        cases.append(CodingCase(row["id"], text(row["prompt"]), function, tuple(unit_tests)))
    return tuple(cases)


def run_coding(adapter: EngineAdapter, model: str, *, cases: tuple[CodingCase, ...] | None = None,
               output_tokens: int = 1024, sampling: Sampling | None = None) -> CodingResult:
    """Evaluate prepared synthetic cases or the built-in suite."""
    if type(output_tokens) is not int or not 1 <= output_tokens <= 65536:
        raise CaseError("invalid coding output token cap")
    if cases is None:
        path = privacy.case_path(privacy.WORKSPACE / "suites" / "data" / "coding.json", private=False)
        cases = load_cases(read_json(path))
    if not cases:
        raise CaseError("coding suite requires cases")

    passed = failed = timeouts = 0
    reason = None
    try:
        executor = Bubblewrap.probe()
        if executor is None:
            return CodingResult(ResultStatus.UNSUPPORTED, "isolation_unavailable", None, None, None)
        for case in cases:
            request = GenerationRequest(model=model, messages=(Message("system", PROMPT), Message("user", case.prompt)),
                                        temperature=0, max_tokens=output_tokens, sampling=sampling)
            try:
                response = adapter.generate(request) if adapter.preflight(request).ok else None
            except Exception:
                response = None
            if response is None or response.error is not None:
                reason = "incomplete_suite"
                continue
            if not response.text.strip() or response.tool_calls:
                failed += 1
                continue
            source = response.text.strip()
            if fence := _FENCE.fullmatch(source):
                source = fence[1]
            execution = executor.execute(source, case.function, tuple(test.args for test in case.tests))
            if execution.status == ExecutionStatus.UNAVAILABLE:
                if not (passed or failed or timeouts):
                    return CodingResult(ResultStatus.UNSUPPORTED, "isolation_unavailable", None, None, None)
                reason = "isolation_unavailable"
                break
            if execution.status == ExecutionStatus.TIMEOUT:
                timeouts += 1
                reason = "incomplete_suite"
            elif (execution.status == ExecutionStatus.COMPLETE and execution.outputs is not None
                  and len(execution.outputs) == len(case.tests)
                  and all(equal(actual, test.expected) for actual, test in zip(execution.outputs, case.tests))):
                passed += 1
            else:
                failed += 1
    except KeyboardInterrupt:
        reason = "interrupted"
    return CodingResult(ResultStatus.PARTIAL if reason else ResultStatus.COMPLETE, reason, passed, failed, timeouts)
