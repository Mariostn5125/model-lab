"""Bounded sweeps of request settings against the registered test sets."""

import argparse
from collections.abc import Callable, Iterable, Sequence
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, dataclass, replace
import json
from math import isfinite, prod
import os
from pathlib import Path
from random import Random
from statistics import mean
from uuid import uuid4

from modellab import library, library_cli, privacy
from modellab.benchmark import CaseSpeed
from modellab.engines.openai import OpenAIAdapter
from modellab.report import _table, _write_text
from modellab.runner import _atomic_json
from modellab.sampling import SAMPLERS, Sampling, Scalar, sampler_values
from modellab.suites import SuiteRun, rp, run_suite
from modellab.suites.schema import _constant, _pairs


# These knobs are sent in the completion request and can be safely reported.
# Free-form strings and engine initialization settings are outside this list.
_NUMERIC_OPTIONS = {
    "typical_p": (0, 1), "top_a": (0, 1), "tfs_z": (0, 1),
    "epsilon_cutoff": (0, 1), "eta_cutoff": (0, 1),
    "xtc_probability": (0, 1), "xtc_threshold": (0, 1), "repeat_last_n": (-1, 2**31 - 1),
    "dry_multiplier": (0, 100), "dry_base": (1, 100),
    "dry_allowed_length": (0, 2**31 - 1), "dry_penalty_last_n": (-1, 2**31 - 1),
    "mirostat": (0, 2), "mirostat_tau": (0, 100), "mirostat_eta": (0, 1),
}
_INTEGER_OPTIONS = {"dry_allowed_length", "dry_penalty_last_n", "mirostat", "repeat_last_n"}
_ENUM_OPTIONS = {"reasoning_effort": ("none", "low", "medium", "high")}
_MAX_GRID_BYTES = 256 * 1024
SCORE_VERSION = "quality-speed-v1"


class TuneError(ValueError):
    """A static diagnostic safe to print on the command line."""


def _option_name(name: str) -> str:
    name = name.strip().replace("-", "_")
    if name.startswith("engine_options."):
        name = name.removeprefix("engine_options.")
        if name in SAMPLERS:
            raise TuneError("sampler settings must be top-level grid keys")
    if name not in SAMPLERS and name not in _NUMERIC_OPTIONS and name not in _ENUM_OPTIONS:
        raise TuneError("grid keys must be supported per-request sampler options")
    return name


def _option_value(key: str, value: object) -> Scalar:
    if key in SAMPLERS:
        try:
            return sampler_values({key: value})[key]
        except ValueError:
            raise TuneError("invalid sampler value in grid") from None
    if key in _ENUM_OPTIONS:
        if isinstance(value, str) and value in _ENUM_OPTIONS[key]:
            return value
    else:
        low, high = _NUMERIC_OPTIONS[key]
        if (type(value) in ((int,) if key in _INTEGER_OPTIONS else (int, float))
                and low <= value <= high):
            return value
    raise TuneError("invalid extra request option in grid")


def _parameter(raw: str) -> tuple[str, list[object]]:
    name, separator, values = raw.partition("=")
    if not separator:
        raise TuneError("expected --param name=value1,value2")
    axis = []
    for part in values.split(","):
        try:
            value = json.loads(part, parse_constant=_constant)
        except (ValueError, RecursionError):
            value = part.strip()
        axis.append(value)
    return name, axis


@dataclass(frozen=True)
class Grid:
    axes: tuple[tuple[str, tuple[Scalar, ...]], ...]

    @property
    def size(self) -> int:
        return prod(len(values) for _, values in self.axes)

    def combinations(self, indices: Iterable[int]) -> Iterable[tuple[int, dict[str, Scalar]]]:
        for index in indices:
            offset = index
            settings = {}
            for key, values in reversed(self.axes):
                offset, position = divmod(offset, len(values))
                settings[key] = values[position]
            yield index + 1, dict(reversed(settings.items()))


def read_grid(filename: Path | None, parameters: Sequence[str], max_combos: int = 24) -> Grid:
    if (filename is None) == (not parameters) or not 1 <= max_combos <= 2**63 - 1:
        raise TuneError("provide a grid file or parameters and a positive combination cap")
    if filename is not None:
        try:
            with privacy.open_case(privacy.case_path(filename, private=False)) as stream:
                raw = stream.read(_MAX_GRID_BYTES + 1)
            if len(raw) > _MAX_GRID_BYTES:
                raise ValueError
            document = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant)
        except (OSError, ValueError, RecursionError):
            raise TuneError("grid must be a readable JSON file inside the workspace") from None
        if not isinstance(document, dict):
            raise TuneError("JSON grid must map names to arrays")
        extras = document.pop("engine_options", {})
        if not isinstance(extras, dict):
            raise TuneError("engine_options grid must map names to arrays")
        entries = [*document.items(), *((f"engine_options.{name}", values) for name, values in extras.items())]
    else:
        entries = [_parameter(raw) for raw in parameters]
    axes: dict[str, tuple[Scalar, ...]] = {}
    for raw_name, values in entries:
        name = _option_name(raw_name)
        if name in axes or not isinstance(values, list) or not values:
            raise TuneError("grid axes must be unique nonempty arrays")
        checked = tuple(_option_value(name, value) for value in values)
        if len(set(checked)) != len(checked):
            raise TuneError("grid axis contains duplicate values")
        axes[name] = checked
    if not axes:
        raise TuneError("grid must include at least one parameter")
    grid = Grid(tuple(sorted(axes.items())))
    if grid.size > max_combos:
        raise TuneError(f"grid has {grid.size} combinations, above --max-combos {max_combos}")
    return grid


def choose_indices(grid: Grid, search: str, samples: int | None, seed: int) -> Sequence[int]:
    if search == "random":
        if samples is None or not 1 <= samples <= grid.size:
            raise TuneError("random search requires --samples between one and the grid size")
        return Random(seed).sample(range(grid.size), samples)
    if search != "grid" or samples is not None:
        raise TuneError("--samples requires random search")
    return range(grid.size)


@dataclass(frozen=True)
class Weights:
    quality: float
    speed: float


def read_weights(value: str) -> Weights:
    parts: dict[str, float] = {}
    try:
        for field in value.split(","):
            key, raw = field.split("=", 1)
            key = key.strip()
            weight = float(raw)
            if key in parts or not isfinite(weight) or weight < 0:
                raise ValueError
            parts[key] = weight
    except ValueError:
        raise TuneError("weights require finite nonnegative quality and speed values") from None
    if set(parts) != {"quality", "speed"} or not any(parts.values()):
        raise TuneError("weights require quality and speed with at least one positive value")
    scale = max(parts.values())
    quality, speed = parts["quality"] / scale, parts["speed"] / scale
    return Weights(quality / (quality + speed), speed / (quality + speed))


@dataclass(frozen=True)
class Observation:
    complete: bool
    base_pass_rate: float | None = None
    judge_score: float | None = None
    quality: float | None = None
    speed: CaseSpeed = CaseSpeed()


def observe(run: SuiteRun, *, judged: bool) -> Observation:
    result = run.result
    if result is None or result.reason_code == "group_suppressed":
        return Observation(False)

    def number(key: str, maximum: int, minimum: int = 0) -> float | None:
        metric = result.metrics.get(key)
        value = privacy.number(metric.value) if metric is not None else None
        return float(value) if value is not None and minimum <= value <= maximum else None

    pass_rate = number("pass_rate", 1)
    judge_score = None
    quality = pass_rate
    if judged:
        criteria = [number(name + "_score", 5, 1) for name in privacy.RP_JUDGE_CRITERIA]
        judge_score = mean(criteria) if all(value is not None for value in criteria) else None
        quality = (pass_rate + (judge_score - 1) / 4) / 2 if pass_rate is not None and judge_score is not None else None
    return Observation(run.status == "complete", pass_rate, judge_score, quality, run.speed or CaseSpeed())


@dataclass(frozen=True)
class Trial:
    combo: int
    settings: dict[str, Scalar]
    repeats: tuple[Observation, ...]


@dataclass(frozen=True)
class RankedTrial:
    combo: int
    settings: dict[str, Scalar]
    status: str
    quality: float | None
    base_pass_rate: float | None
    mean_judge_score: float | None
    mean_decode_tps: float | None
    mean_latency_ms: float | None
    speed: float | None
    combined: float | None
    combined_spread: float | None
    rank: int | None = None


def _mean(values: Iterable[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return mean(present) if present else None


def _case_mean(values: Iterable[tuple[float | None, int]]) -> float | None:
    present = [(value, count) for value, count in values if value is not None and count]
    return sum(value * count for value, count in present) / sum(count for _, count in present) if present else None


def rank_trials(trials: Sequence[Trial], weights: Weights) -> tuple[RankedTrial, ...]:
    eligible = {trial.combo for trial in trials if trial.repeats and
                all(repeat.complete and repeat.quality is not None for repeat in trial.repeats)}
    observations = [repeat for trial in trials if trial.combo in eligible for repeat in trial.repeats]
    decode_reference = (max(row.speed.decode_tps for row in observations)
                        if observations and all(row.speed.decode_tps is not None for row in observations) else None)
    latency_reference = (min(row.speed.latency_ns for row in observations)
                         if observations and all(row.speed.latency_ns is not None for row in observations) else None)

    def normalized_speed(row: Observation) -> float | None:
        ratios = []
        if decode_reference is not None:
            ratios.append(row.speed.decode_tps / decode_reference if decode_reference else 0.0)
        if latency_reference is not None:
            ratios.append(latency_reference / row.speed.latency_ns)
        return mean(ratios) if ratios else None

    rows = []
    for trial in trials:
        comparable = trial.combo in eligible
        speeds = [normalized_speed(repeat) for repeat in trial.repeats] if comparable else []
        speed = _mean(speeds)
        combined = ([weights.quality * row.quality + weights.speed * (repeat_speed or 0)
                     for row, repeat_speed in zip(trial.repeats, speeds, strict=True)]
                    if comparable and (speed is not None or not weights.speed) else [])
        latency = _case_mean((row.speed.latency_ns, row.speed.latency_samples) for row in trial.repeats)
        rows.append(RankedTrial(
            trial.combo, trial.settings, "complete" if combined else "unranked",
            _mean(row.quality for row in trial.repeats), _mean(row.base_pass_rate for row in trial.repeats),
            _mean(row.judge_score for row in trial.repeats),
            _case_mean((row.speed.decode_tps, row.speed.decode_samples) for row in trial.repeats),
            latency / 1_000_000 if latency is not None else None, speed, _mean(combined),
            max(combined) - min(combined) if combined else None,
        ))
    ranked = sorted((row for row in rows if row.combined is not None),
                    key=lambda row: (-row.combined, -row.quality, -(row.speed if row.speed is not None else -1), row.combo))
    return (*(replace(row, rank=index) for index, row in enumerate(ranked, 1)),
            *(row for row in rows if row.combined is None))


def sweep(grid: Grid, indices: Sequence[int], repeats: int, weights: Weights,
          evaluate: Callable[[dict[str, Scalar]], Observation]) -> tuple[tuple[RankedTrial, ...], bool]:
    trials = []
    try:
        for combo, settings in grid.combinations(indices):
            observations = tuple(evaluate(settings) for _ in range(repeats))
            trials.append(Trial(combo, settings, observations))
        return rank_trials(trials, weights), False
    except KeyboardInterrupt:
        return rank_trials(trials, weights), True


def _preset(settings: dict[str, Scalar]) -> dict[str, object]:
    return {**{key: value for key, value in settings.items() if key in SAMPLERS},
            "engine_options": {key: value for key, value in settings.items() if key not in SAMPLERS}}


def _row_values(row: RankedTrial) -> tuple:
    settings = ", ".join(f"{key}={value}" for key, value in row.settings.items())
    numbers = (row.quality, row.mean_judge_score, row.mean_decode_tps, row.mean_latency_ms,
               row.speed, row.combined, row.combined_spread)
    return (row.combo, settings, *(None if value is None else round(value, 6) for value in numbers), row.rank)


_HEADERS = ("Combo", "Settings", "Quality", "Judge mean", "Decode tok/s", "Latency ms", "Speed", "Combined", "Spread", "Rank")


def arguments(parser: argparse.ArgumentParser) -> None:
    library_cli.library_argument(parser)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--set", dest="test_set", choices=library.SETS, required=True)
    parser.add_argument("--judge-model-id")
    parser.add_argument("--judge-max-tokens", type=int, help=f"RP judge output budget (default: {privacy.RP_JUDGE_MAX_TOKENS}).")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--grid", type=Path, help="Workspace JSON file mapping settings to arrays.")
    source.add_argument("--param", action="append", default=[], metavar="NAME=VALUES")
    parser.add_argument("--max-combos", type=int, default=24)
    parser.add_argument("--search", choices=("grid", "random"), default="grid")
    parser.add_argument("--samples", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--weights", default="quality=0.8,speed=0.2")
    parser.add_argument("--save-best", metavar="PRESET")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--min-count", type=int, default=privacy.DEFAULT_MIN_COUNT)
    parser.add_argument("--private-endpoint-network", action="append", default=[], metavar="CIDR")


def command(args: argparse.Namespace) -> int:
    if args.repeats < 1 or args.min_count < 1 or not 0 <= args.seed <= 2**32 - 1:
        raise TuneError("invalid sweep repeats, minimum count or seed")
    if args.overwrite and not args.save_best:
        raise TuneError("--overwrite requires --save-best")
    grid = read_grid(args.grid, args.param, args.max_combos)
    indices = choose_indices(grid, args.search, args.samples, args.seed)
    weights = read_weights(args.weights)
    store = library.Library(getattr(args, "library", None))
    entry = store.get(args.model_id)
    suite, size = args.test_set.split(":")
    if args.save_best is not None:
        library.slug(args.save_best)
        if args.save_best in entry.presets and not args.overwrite:
            raise TuneError("preset already exists; use --overwrite to replace it")
    if suite != "rp" and (args.judge_model_id is not None or args.judge_max_tokens is not None):
        raise TuneError("only RP sweeps accept judge settings")
    judge_max_tokens = args.judge_max_tokens if args.judge_max_tokens is not None else privacy.RP_JUDGE_MAX_TOKENS
    if not 1 <= judge_max_tokens <= 65536:
        raise TuneError("RP judge token budget must be between 1 and 65536")
    judge_entry = store.get(args.judge_model_id) if args.judge_model_id is not None else None
    path = store.selections(entry.id).get(args.test_set)
    private_cases = Path(path) if path is not None else None
    if args.private_endpoint_network and private_cases is None:
        raise TuneError("private endpoint networks require a private test set")
    if private_cases is not None and suite == "rp" and judge_entry is None:
        raise TuneError("private RP sweeps require a judge endpoint")
    policy = (privacy.private_endpoint_policy(entry.base_url, args.private_endpoint_network, managed=False)
              if private_cases is not None else nullcontext())
    run_id = "run-" + uuid4().hex
    output = privacy.output_root(privacy.WORKSPACE / "results") / run_id
    scratch = store.root / "scratch" if private_cases is not None else None

    def adapter_for(model: library.ModelEntry) -> OpenAIAdapter:
        key = os.environ.get(model.api_key_env, "") if model.api_key_env else ""
        return OpenAIAdapter(model.base_url, key, timeout_seconds=args.timeout, engine_label=model.engine)

    with policy, ExitStack() as stack:
        if private_cases is not None and judge_entry is not None:
            privacy.local_endpoint(judge_entry.base_url)
        adapter = stack.enter_context(adapter_for(entry))
        judge = stack.enter_context(adapter_for(judge_entry)) if judge_entry is not None else None

        def evaluate(settings: dict[str, Scalar]) -> Observation:
            selected = library.preset(_preset(settings))
            output_tokens = selected.settings.get("max_tokens", 256 if suite == "tools" else 1024)
            sampling = Sampling({key: value for key, value in selected.settings.items() if key != "max_tokens"},
                                selected.extra)
            run_settings = dict(private_cases=private_cases, scratch_dir=scratch, min_count=args.min_count,
                                runs_directory=output / "runs", output_tokens=output_tokens, sampling=sampling,
                                test_size=size, collect_speed=True)
            if suite == "rp":
                run = rp.run_rp(adapter, entry.served_model_id, judge_adapter=judge,
                                judge_model=judge_entry.served_model_id if judge_entry is not None else None,
                                judge_max_tokens=judge_max_tokens, public_transcripts=False, **run_settings)
            else:
                run = run_suite(adapter, entry.served_model_id, "tools", private_base_url=entry.base_url, **run_settings)
            if run.reason_code == "interrupted":
                raise KeyboardInterrupt
            return observe(run, judged=judge is not None)

        rows, interrupted = sweep(grid, indices, args.repeats, weights, evaluate)

    partial = interrupted or any(row.rank is None for row in rows)
    status = "partial" if partial else "complete"
    judge_mode = (None if judge_entry is None else
                  "self_judged" if judge_entry.served_model_id == entry.served_model_id else "separate_judge")
    summary = {"schema_version": 1, "score_version": SCORE_VERSION, "run_id": run_id, "set": args.test_set,
               "status": status, "reason_code": "interrupted" if interrupted else "incomplete_suite" if partial else None,
               "search": args.search, "seed": args.seed, "grid_size": grid.size, "planned_combos": len(indices),
               "repeats": args.repeats, "weights": asdict(weights), "judge_mode": judge_mode,
               "combinations": [asdict(row) for row in rows]}
    if judge_mode is not None:
        summary["judge_max_tokens"] = judge_max_tokens

    def publish() -> None:
        store.write_history(entry.id, run_id, summary)
        report = [f"# Settings sweep {run_id}", "", f"{args.test_set} · {summary['status']}" +
                  (f" · {judge_mode}" if judge_mode else ""), ""]
        _table(report, _HEADERS, (_row_values(row) for row in rows))
        with privacy.open_directory(output, create=True):
            _atomic_json(output / "summary.json", summary)
            _write_text(output / "report.md", "\n".join(report) + "\n")

    try:
        publish()
    except KeyboardInterrupt:
        interrupted = partial = True
        status = "partial"
        summary.update(status=status, reason_code="interrupted")
        publish()

    print(f"{run_id}  {args.test_set}  {status}")
    values = [tuple("n/a" if item is None else str(item) for item in _row_values(row)) for row in rows]
    widths = [max(len(heading), *(len(row[index]) for row in values)) if values else len(heading)
              for index, heading in enumerate(_HEADERS)]
    for row in (_HEADERS, *values):
        print("  ".join(value.ljust(width) for value, width in zip(row, widths, strict=True)).rstrip())
    if not interrupted and args.save_best and rows and rows[0].rank == 1:
        try:
            store.change_preset(entry.id, args.save_best, _preset(rows[0].settings), overwrite=args.overwrite)
        except ValueError:
            raise TuneError("the top combination could not be saved as a preset") from None
        print(f"Saved preset {args.save_best}.")
    return 3 if partial else 0
