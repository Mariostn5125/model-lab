"""Bounded task suites with aggregate-only run artifacts."""

from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path

from modellab import privacy
from modellab.benchmark import CaseSpeed, CaseTimings
from modellab.domain import CacheType, ExperimentSettings, HardwareProfile, Metric, Result, ResultStatus
from modellab.engines import EngineAdapter, ErrorCode, GenerationRequest, LlamaCppAdapter, Message
from modellab.engines.openai import OpenAIAdapter
from modellab.runner import ArtifactDigests, RunJournal, _atomic_json
from modellab.sampling import Sampling
from modellab.suites.schema import CaseError, read_json_document


@dataclass(frozen=True)
class Evaluation:
    passed: bool
    invalid: bool
    components: dict[str, bool] = field(default_factory=dict)


@dataclass(frozen=True)
class SuiteRun:
    id: str
    status: str
    result: Result | None
    directory: Path
    v100_preflight: dict[str, object] | None
    speed: CaseSpeed | None = None
    reason_code: str | None = None


def write_transcript(root: Path, run_id: str, index: int, record: dict, *adapters: EngineAdapter | None) -> None:
    keys = sorted({adapter._api_key for adapter in adapters if isinstance(adapter, OpenAIAdapter) and adapter._api_key},
                  key=len, reverse=True)

    def redact(value: object) -> object:
        if isinstance(value, str):
            for key in keys:
                value = value.replace(key, "[redacted]")
        elif isinstance(value, dict):
            return {redact(name): redact(item) for name, item in value.items()}
        elif isinstance(value, list):
            return [redact(item) for item in value]
        return value

    destination = root / run_id / "transcripts"
    with privacy.open_directory(destination, create=True):
        _atomic_json(destination / f"case-{index:04d}.json", redact(record) if keys else record)


def run_suite(adapter: EngineAdapter, model: str, suite: str, *, cases_path: Path | None = None,
              private_cases: Path | None = None, scratch_dir: Path | None = None, private_base_url: str | None = None,
              min_count: int = privacy.DEFAULT_MIN_COUNT, runs_directory: Path | None = None, output_tokens: int = 256,
              artifacts: ArtifactDigests = ArtifactDigests(), retry_of: str | None = None,
              profile: HardwareProfile | None = None, sampling: Sampling | None = None,
              test_size: str | None = None, public_transcripts: bool = False, collect_speed: bool = False) -> SuiteRun:
    from modellab.suites import reasoning, tools

    if suite not in ("tools", "reasoning") or type(output_tokens) is not int or not 1 <= output_tokens <= 65536:
        raise CaseError("invalid suite settings")
    if type(min_count) is not int or min_count < 1:
        raise CaseError("minimum count must be positive")
    private = private_cases is not None
    if private != (scratch_dir is not None) or (private and cases_path is not None):
        raise CaseError("private cases and scratch directory must be supplied together")
    if private and not isinstance(adapter, LlamaCppAdapter):
        destination = privacy.local_endpoint(private_base_url)
        if not isinstance(adapter, OpenAIAdapter) or privacy.local_endpoint(adapter._base_url) != destination:
            raise CaseError("private cases require the configured loopback adapter")

    module = tools if suite == "tools" else reasoning
    builtin = privacy.WORKSPACE / "suites" / "data" / f"{suite}.json"
    path = privacy.case_path(private_cases or cases_path or builtin, private=private)
    scratch = privacy.scratch_path(scratch_dir) if scratch_dir is not None else None
    document, dataset_sha256 = read_json_document(path, private=private)
    cases = module.load_cases(document)
    if test_size is not None:
        if suite != "tools":
            raise CaseError("test size is only supported for tool cases")
        cases = tools.select_cases(cases, test_size)
    version = document["schema_version"]
    source = "private" if private else "synthetic_file" if cases_path is not None else "synthetic_builtin"
    malformed = {ErrorCode.MALFORMED_JSON, ErrorCode.MALFORMED_RESPONSE, ErrorCode.RESPONSE_TOO_LARGE}
    timings = CaseTimings() if collect_speed else None

    with ExitStack() as stack:
        replay = stack.enter_context(privacy.scratch_replay(scratch)) if scratch is not None else None
        journal = RunJournal(adapter, suite, runs_directory=runs_directory, retry_of=retry_of, artifacts=artifacts,
                             output_tokens=output_tokens, source=source, min_count=min_count if private else None,
                             profile=profile, suite_version=version, sampling=sampling, test_size=test_size)

        def work() -> str | None:
            if replay is not None:
                # The private replay record lives only for the lifetime of the attempt.
                json.dump({
                    "schema_version": 1, "attempt_id": journal.id, "dataset_sha256": dataset_sha256,
                    "cases_path": str(path),
                }, replay)
                replay.flush()
            observations: list[Evaluation | ErrorCode] = []
            reason = None
            try:
                for index, case in enumerate(cases, 1):
                    history = case.history if suite == "tools" else ()
                    request = GenerationRequest(model=model, messages=(*history, Message("user", case.prompt)), max_tokens=output_tokens,
                                                temperature=0, tools=case.tools if suite == "tools" else (),
                                                tool_choice="auto" if suite == "tools" else None, sampling=sampling)
                    try:
                        preflight = adapter.preflight(request)
                        response = adapter.generate(request) if preflight.ok else None
                    except Exception:
                        observations.append(ErrorCode.SERVER_ERROR)
                        continue
                    if response is None:
                        observations.append(ErrorCode.UNSUPPORTED_FEATURE if preflight.error == ErrorCode.UNSUPPORTED_FEATURE
                                            else ErrorCode.SERVER_ERROR)
                    elif response.error in malformed:
                        observations.append(Evaluation(False, True))
                    elif response.error is not None:
                        observations.append(ErrorCode.UNSUPPORTED_FEATURE if response.error == ErrorCode.UNSUPPORTED_FEATURE
                                            else ErrorCode.SERVER_ERROR)
                    else:
                        observations.append(module.evaluate(case, response))
                        if timings is not None:
                            timings.add(response)
                        if public_transcripts and not private:
                            write_transcript(privacy.output_root(privacy.WORKSPACE / "results"), journal.id, index,
                                             {"case_id": case.id, "messages": [asdict(item) for item in request.messages],
                                              "reply": response.text, "tool_calls": [asdict(item) for item in response.tool_calls]},
                                             adapter)
            except KeyboardInterrupt:
                reason = "interrupted"
            except Exception:
                reason = "runner_error"
            scores = [item for item in observations if isinstance(item, Evaluation)]
            evaluated = len(scores)
            if reason is None and evaluated < len(cases):
                reason = "incomplete_suite"

            settings = ExperimentSettings(context_tokens=1, output_tokens=output_tokens, concurrency=1,
                                          key_cache_type=CacheType.F16, value_cache_type=CacheType.F16, mtp_enabled=False,
                                          engine_options={"suite": f"{suite}-v{version}", "context_tokens": "unmeasured_schema_placeholder",
                                                          "cache_types": "uncontrolled_schema_placeholders", "mtp_mode": "uncontrolled"})
            suppressed = private and evaluated < min_count
            if suppressed:
                metrics = {}
            else:
                passed = sum(score.passed for score in scores)
                invalid = sum(score.invalid for score in scores)
                failures = observations.count(ErrorCode.SERVER_ERROR)
                unsupported = observations.count(ErrorCode.UNSUPPORTED_FEATURE)
                counts = (len(cases), evaluated, passed, evaluated - passed - invalid, invalid, failures, unsupported,
                          len(cases) - len(observations))
                metrics = {name: Metric(unit="count", value=count, uncertainty=None)
                           for name, count in zip(privacy.SUITE_COUNTS, counts)}
                metrics["pass_rate"] = Metric(unit="fraction", value=passed / evaluated if evaluated else None, uncertainty=None)
                if suite == "tools":
                    metrics.update({
                        name + "_passed": Metric(unit="count", value=sum(score.components.get(name, False) for score in scores),
                                                 uncertainty=None)
                        for name in privacy.TOOL_COMPONENTS
                    })
                    if version == 2:
                        metrics.update(tools.category_metrics(cases, observations, min_count=min_count if private else None))
            identifier = journal.id + "-aggregate"
            result = Result(schema_version=1, id=identifier, run_id=journal.id, case_group_id=suite + "-aggregate",
                            settings=settings, status=ResultStatus.PARTIAL if reason else ResultStatus.COMPLETE,
                            sample_count=0 if suppressed else evaluated, metrics=metrics, fit=None,
                            reason_code="group_suppressed" if suppressed else reason)
            journal.checkpoint(result)
            return reason

        journal.execute(work)
        return SuiteRun(journal.id, journal.status, next(iter(journal.results.values()), None), journal.directory,
                        journal.v100_preflight, timings.summary(min_count if private else 1) if timings is not None else None,
                        privacy.choice(journal.manifest["reason_code"], privacy.RUN_CODES))
