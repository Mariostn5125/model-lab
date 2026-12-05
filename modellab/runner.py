"""Minimal synthetic speed-run persistence; full private-data runner is future work.

Each JSON file is atomically replaced; results are checkpointed before manifest
updates. No prompts, responses, endpoint addresses, model aliases or exceptions
are persisted. A process kill can leave a running manifest with valid checkpoints.
"""

from collections.abc import Callable
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter_ns, time_ns
from uuid import uuid4

from modellab.benchmark import GENERATOR_VERSION, SpeedConfig, Tokenizer, run_speed_cell
from modellab.domain import Result, ResultStatus
from modellab.engines import EngineAdapter


@dataclass(frozen=True)
class SpeedRun:
    id: str
    status: str
    directory: Path
    results: tuple[Result, ...]


def _atomic_json(path: Path, value: object) -> None:
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".pending-", suffix=".json", delete=False) as handle:
            temporary = handle.name
            json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def run_speed(adapter: EngineAdapter, model: str, config: SpeedConfig, *,
              tokenizer: Tokenizer | None = None, runs_directory: Path | None = None,
              clock: Callable[[], int] = perf_counter_ns, wall_clock: Callable[[], int] = time_ns) -> SpeedRun:
    """Checkpoint aggregate cells/repeats; retain completed work on interruption.

    The caller owns and closes the adapter. Only synthetic prompts are accepted;
    there is deliberately no input-file or private-suite option in this runner.
    """
    workspace = Path(__file__).resolve().parents[1]
    root = (runs_directory if runs_directory is not None else workspace / "runs").resolve()
    if not root.is_relative_to(workspace):
        raise ValueError("speed results directory must be inside the workspace")
    root.mkdir(parents=True, exist_ok=True)
    run_id = "run-" + uuid4().hex
    directory = root / run_id
    directory.mkdir()  # Never overwrite an existing run, including through a symlink.
    started = wall_clock()
    manifest: dict[str, object] = {
        "schema_version": 1, "id": run_id, "suite": "speed-v1", "generator": GENERATOR_VERSION,
        "status": "running", "created_at_ns": started, "started_at_ns": started, "ended_at_ns": None,
        "settings": asdict(config), "capabilities": asdict(adapter.capabilities),
        "reproducibility": "partial_unverified_server_model_tokenizer_hardware",
        "prompt_cache": "uncontrolled_may_reuse_prefix", "concurrency": 1,
        "output_length": "max_tokens_cap_exact_usage_checked_when_available",
        "reason_code": None,
    }
    results: dict[str, Result] = {}

    def checkpoint(result: Result | None = None) -> None:
        updated = results if result is None else {**results, result.id: result}
        _atomic_json(directory / "results.json", [item.to_dict() for item in updated.values()])
        if result is not None:
            results[result.id] = result

    checkpoint()
    _atomic_json(directory / "manifest.json", manifest)
    try:
        for context in config.contexts:
            for mode in config.mtp_modes:
                cell = run_speed_cell(adapter, model, config, run_id=run_id, input_tokens=context, mtp_mode=mode,
                                      tokenizer=tokenizer, clock=clock, progress=checkpoint)
                checkpoint(cell)
        status = "complete" if all(result.status == ResultStatus.COMPLETE for result in results.values()) else "partial"
    except KeyboardInterrupt:
        status = "partial"
        manifest["reason_code"] = "interrupted"
    except Exception:
        # Never persist raw exceptions (which can contain URLs, prompts or keys).
        status = "partial"
        manifest["reason_code"] = "runner_error"
    manifest["status"] = status
    manifest["ended_at_ns"] = max(started, wall_clock())
    _atomic_json(directory / "manifest.json", manifest)
    return SpeedRun(run_id, status, directory, tuple(results.values()))
