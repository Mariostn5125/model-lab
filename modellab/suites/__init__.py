"""Bounded suite loading and aggregate-only execution/persistence.

External cases stay in memory. No per-case result, identifier, input digest,
reference, response, file path or runtime endpoint is written to run artifacts.
"""

from dataclasses import dataclass, field
from pathlib import Path
from time import time_ns
from uuid import uuid4

from modellab.benchmark import prompt_cache_policy
from modellab.domain import CacheType, ExperimentSettings, Metric, Result, ResultStatus
from modellab.engines import EngineAdapter, ErrorCode, GenerationRequest, Message
from modellab.runner import _atomic_json
from modellab.suites.schema import CaseError, read_json


@dataclass(frozen=True)
class Evaluation:
    passed: bool
    invalid: bool
    components: dict[str, bool] = field(default_factory=dict)


@dataclass(frozen=True)
class SuiteRun:
    id: str
    status: str
    result: Result


def run_suite(adapter: EngineAdapter, model: str, suite: str, *, cases_path: Path | None = None,
              runs_directory: Path | None = None, output_tokens: int = 256) -> SuiteRun:
    from modellab.suites import reasoning, tools

    if suite not in ("tools", "reasoning") or type(output_tokens) is not int or not 1 <= output_tokens <= 65536:
        raise CaseError("invalid suite settings")
    workspace = Path(__file__).resolve().parents[2]
    module = tools if suite == "tools" else reasoning
    path = cases_path if cases_path is not None else workspace / "suites" / "data" / f"{suite}.json"
    cases = module.load_cases(read_json(path))  # Validate the entire file before requests or output creation.
    root = (runs_directory if runs_directory is not None else workspace / "runs").resolve()
    if not root.is_relative_to(workspace):
        raise CaseError("suite results directory must be inside the workspace")
    root.mkdir(parents=True, exist_ok=True)
    run_id = "run-" + uuid4().hex
    directory = root / run_id
    directory.mkdir()
    start = time_ns()
    manifest = {"schema_version": 1, "id": run_id, "suite": suite + "-v1", "status": "running",
                "started_at_ns": start, "ended_at_ns": None, "output_tokens": output_tokens,
                "temperature": 0, "stream": False, "source": "external" if cases_path is not None else "synthetic_builtin",
                "normalization_contract": "per-case-v1", "reproducibility": "unverified_endpoint_and_model",
                "prompt_cache": prompt_cache_policy(adapter, distinct_prompts=False), "reason_code": None}
    _atomic_json(directory / "results.json", [])
    _atomic_json(directory / "manifest.json", manifest)
    evaluated = passed = invalid = failures = unsupported = 0
    components = {name: 0 for name in ("function_choice", "required_calls", "arguments_valid", "arguments_match")} if suite == "tools" else {}
    malformed = {ErrorCode.MALFORMED_JSON, ErrorCode.MALFORMED_RESPONSE, ErrorCode.RESPONSE_TOO_LARGE}
    try:
        for case in cases:
            request = GenerationRequest(model=model, messages=(Message("user", case.prompt),), max_tokens=output_tokens,
                                        temperature=0, tools=case.tools if suite == "tools" else (),
                                        tool_choice="auto" if suite == "tools" else None)
            try:
                preflight = adapter.preflight(request)
                if not preflight.ok:
                    if preflight.error == ErrorCode.UNSUPPORTED_FEATURE:
                        unsupported += 1
                    else:
                        failures += 1
                    continue
                response = adapter.generate(request)
            except Exception:
                failures += 1
                continue
            if response.error is not None and response.error not in malformed:
                if response.error == ErrorCode.UNSUPPORTED_FEATURE:
                    unsupported += 1
                else:
                    failures += 1
                continue
            score = Evaluation(False, True) if response.error in malformed else module.evaluate(case, response)
            evaluated += 1
            passed += score.passed
            invalid += score.invalid
            for name in components:
                components[name] += score.components.get(name, False)
    except KeyboardInterrupt:
        manifest["reason_code"] = "interrupted"
    status = ResultStatus.COMPLETE if evaluated == len(cases) else ResultStatus.PARTIAL
    counts = {"case_count": len(cases), "evaluated_count": evaluated, "passed_count": passed,
              "wrong_count": evaluated - passed - invalid, "invalid_outputs": invalid,
              "failure_count": failures, "unsupported_count": unsupported,
              "unattempted_count": len(cases) - evaluated - failures - unsupported}
    settings = ExperimentSettings(context_tokens=1, output_tokens=output_tokens, concurrency=1,
                                  key_cache_type=CacheType.F16, value_cache_type=CacheType.F16, mtp_enabled=False,
                                  engine_options={"suite": suite + "-v1", "context_tokens": "unmeasured_schema_placeholder",
                                                  "cache_types": "uncontrolled_schema_placeholders", "mtp_mode": "uncontrolled"})
    metrics = {name: Metric(unit="count", value=value, uncertainty=None) for name, value in counts.items()}
    metrics["pass_rate"] = Metric(unit="fraction", value=passed / evaluated if evaluated else None, uncertainty=None)
    metrics.update({name + "_passed": Metric(unit="count", value=value, uncertainty=None) for name, value in components.items()})
    result = Result(schema_version=1, id=run_id + "-aggregate", run_id=run_id, case_group_id=suite + "-aggregate",
                    settings=settings, status=status, sample_count=evaluated, metrics=metrics, fit=None,
                    reason_code=None if status == ResultStatus.COMPLETE else manifest["reason_code"] or "incomplete_suite")
    _atomic_json(directory / "results.json", [result.to_dict()])
    manifest["status"] = status.value
    manifest["ended_at_ns"] = max(start, time_ns())
    _atomic_json(directory / "manifest.json", manifest)
    return SuiteRun(run_id, status.value, result)
