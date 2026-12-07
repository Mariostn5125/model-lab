"""Standard-library command-line entry point."""

import argparse
from collections.abc import Sequence
from contextlib import ExitStack, nullcontext
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

from modellab import privacy
from modellab import library, library_cli, tune
from modellab.cache import MetadataCache, ScoutError
from modellab.scout import DEFAULT_ENGINE_REPOS, GITHUB_BASE, HF_BASE, scout
from modellab.benchmark import DEFAULT_CONTEXTS, DEFAULT_TEMPLATE_MARGIN, SpeedConfig, SpeedEndpoint, prompt_cache_policy, run_speed
from modellab.engines import EngineAdapter, Support
from modellab.engines import LlamaCppAdapter, IkLlamaCppAdapter, ServerSettings, ServerError
from modellab.engines import StrataAdapter, OneCatVLLMAdapter, VLLMSettings
from modellab.engines.strata import load_fork_config
from modellab.privacy import DEFAULT_MIN_COUNT, private_endpoint_policy
from modellab.report import ReportError, write_reports
from modellab.runner import ArtifactDigests, RunJournal, _atomic_json
from modellab.engines.openai import DEFAULT_CAPABILITIES
from modellab.engines.openai import OpenAIAdapter
from modellab.errors import UserError
from modellab.suites import SuiteRun, coding, rp, run_suite, tools, writing
from modellab.suites.schema import read_json_document
from modellab.config import load_profile
from modellab.domain import CacheType, ExperimentSettings, HardwareProfile, Metric, Result, ResultStatus, ValidationError
from modellab.fit import MAX_BYTES, account_weights
from modellab.golden import extract_golden, extract_golden_shards
from modellab.metadata import UnresolvedMetadata, load_gguf, normalize_gguf
from modellab.metadata.gguf import GGUFError, gguf_shard_info, gguf_weight_inventory, reconcile_gguf_size
from modellab.placement import (
    Decision, DeviceAllowance, FitReport, HostAllowance, MTPSettings, PlacementPlan,
    estimate_fit, incomplete_fit, layer_range, storage_weights,
)


def _bytes(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected a nonnegative integer") from error
    if not 0 <= number <= MAX_BYTES:
        raise argparse.ArgumentTypeError("integer must be between 0 and 2^63-1")
    return number


def _scout_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--profile", required=True, help="Hardware TOML profile used to screen candidates.")
    parser.add_argument("--query", "--search", default="", help="Hugging Face model search text.")
    parser.add_argument("--hf-base-url", help="Hugging Face API root. Overrides MODELLAB_HF_BASE_URL.")
    parser.add_argument("--github-base-url", help="GitHub API root. Overrides MODELLAB_GITHUB_BASE_URL.")
    parser.add_argument("--engine-repo", action="append", metavar="OWNER/REPO",
                        help="Engine repository to check. Repeat to replace the default list.")
    parser.add_argument("--cache-dir", type=Path, help="Cache directory outside the checkout.")
    parser.add_argument("--ttl", type=_bytes, default=3600, help="Cache lifetime in seconds (default: 3600).")
    parser.add_argument("--timeout", type=float, default=15, help="Socket-operation timeout in seconds.")
    parser.add_argument("--max-pages", type=_bytes, default=3, help="Maximum pages per collection (1–20).")
    parser.add_argument("--limit", type=_bytes, default=20, help="Maximum Hugging Face model hits (1–100).")
    parser.add_argument("--context", type=_bytes, default=4096, help="Context used for KV screening when known.")
    parser.add_argument("--offline", action="store_true", help="Use cached metadata only, including stale entries.")
    parser.add_argument("--read-headers", action="store_true", help="Allow bounded GGUF header range requests.")
    parser.add_argument("--json", action="store_true", help="Emit structured scouting metadata and results.")


def _scout(args: argparse.Namespace) -> int:
    hf_token = os.environ.get("MODELLAB_HF_TOKEN", "")
    github_token = os.environ.get("MODELLAB_GITHUB_TOKEN", "")
    profile = load_profile(args.profile)
    cache = MetadataCache(args.cache_dir, ttl=args.ttl, offline=args.offline, timeout=args.timeout,
                          secrets=(hf_token, github_token))
    report = scout(cache, profile, query=args.query, hf_token=hf_token, github_token=github_token,
                   hf_base=args.hf_base_url or os.environ.get("MODELLAB_HF_BASE_URL", HF_BASE),
                   github_base=args.github_base_url or os.environ.get("MODELLAB_GITHUB_BASE_URL", GITHUB_BASE),
                   engine_repos=tuple(args.engine_repo) if args.engine_repo is not None else DEFAULT_ENGINE_REPOS,
                   max_pages=args.max_pages, limit=args.limit, context=args.context, read_headers=args.read_headers)
    encoded = json.dumps(report.to_dict(), sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False)
    cache.reject_credentials(encoded)
    if args.json:
        print(encoded)
    else:
        print(f"Profile {report.profile_id!r} | context {report.context_tokens} | excluded {report.excluded_over_budget}")
        print("Rank  Model / GGUF  Quant  File lower bound (B)  Weights (B)  Fit  Cache")
        for index, row in enumerate(report.candidates, 1):
            files = row.files[0] if len(row.files) == 1 else f"{row.files[0]} (+{len(row.files) - 1} shards)"
            age = f"{row.cache_age_seconds}s" + (" stale" if row.stale else "")
            print(f"{index}  {row.model} / {files}  {row.quantization or 'unknown'}  "
                  f"{row.file_size_lower_bound_bytes if row.file_size_lower_bound_bytes is not None else '-'}  "
                  f"{row.weights_bytes if row.weights_bytes is not None else '-'}  {row.fit} ({row.assessment})  {age}")
        for engine in report.engines:
            release = engine.releases[0]["tag"] if engine.releases else "unavailable"
            age = f"{engine.cache_age_seconds}s" + (" stale" if engine.stale else "")
            print(f"Engine {engine.repository} | release {release} | cache {age}")
        for issue in report.issues:
            print(f"{issue['source']} {issue['code']}")
        if report.truncated:
            print("Discovery stopped at a configured collection limit.")
    return 3 if report.issues else 0


def _golden_arguments(parser: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(dest="action", required=True)
    extract = actions.add_parser("extract", help="Extract a golden tensor inventory from a local GGUF prefix.")
    extract.add_argument("--header", action="append", type=Path, required=True,
                         help="Local GGUF prefix containing the full directory. Repeat for split artifacts.")
    extract.add_argument("--file-bytes", action="append", type=_bytes, required=True,
                         help="Full size in bytes for each --header, in the same order.")
    extract.add_argument("--fixture-id", required=True, help="Neutral identifier for the fixture.")
    extract.add_argument("--revision", required=True, help="Pinned revision containing the artifact.")
    extract.add_argument("--artifact-sha256", "--sha256", required=True, help="Published SHA-256 of the full artifact.")
    extract.add_argument("--out", type=Path, required=True, help="Destination JSON file in the workspace.")


def _golden(args: argparse.Namespace) -> None:
    if len(args.header) != len(args.file_bytes):
        raise ValidationError("provide one --file-bytes for each --header")
    headers = [privacy.case_path(path, private=False) for path in args.header]
    destination = privacy.output_root(args.out)
    if destination in headers or destination.suffix != ".json":
        raise ValidationError("golden output must be a separate JSON file")
    identity = {"fixture_id": args.fixture_id, "revision": args.revision, "artifact_sha256": args.artifact_sha256}
    with ExitStack() as stack:
        streams = [stack.enter_context(privacy.open_case(header)) for header in headers]
        if len(streams) == 1:
            record = extract_golden(streams[0], file_bytes=args.file_bytes[0], **identity)
        else:
            record = extract_golden_shards(list(zip(streams, args.file_bytes, strict=True)), **identity)
    with privacy.open_directory(destination.parent, create=True):
        pass
    _atomic_json(destination, record)
    print(f"Wrote golden fixture {record['fixture_id']}.")


def _fit_arguments(parser: argparse.ArgumentParser) -> None:
    parser.epilog = "Exit codes: 0 fits, 1 does not fit, 2 invalid input, 3 incomplete. Allowances are uncalibrated; omitted required amounts remain unknown."
    parser.add_argument("--profile", required=True, help="Hardware TOML profile.")
    library_cli.model_arguments(parser)
    parser.add_argument("--gguf", "--shard", action="append",
                        help="GGUF file or prefix. Repeat for split models.")
    parser.add_argument("--file-bytes", action="append", type=_bytes,
                        help="Declared full size in bytes. When given, supply one per GGUF in the same order.")
    parser.add_argument("--context", type=_bytes, help="Requested tokens per sequence.")
    parser.add_argument("--concurrency", type=_bytes)
    parser.add_argument("--kv-type", choices=("f16", "q8_0", "q4_0"), help="Key type and default value type.")
    parser.add_argument("--kv-value-type", choices=("f16", "q8_0", "q4_0"))
    parser.add_argument("--allocated-context", type=_bytes, help="Preallocated tokens per sequence before page rounding.")
    parser.add_argument("--page-size", type=_bytes, default=1, help="Token allocation block size.")
    parser.add_argument("--cache-alignment", type=_bytes, default=1, help="Bytes per cache-buffer alignment.")
    parser.add_argument("--reclaims-window", action="store_true", help="Assert that the engine reclaims sliding-window cache.")
    parser.add_argument("--device", help="Default/global GPU; defaults to the first profile GPU.")
    parser.add_argument("--layer-device", action="append", default=[], metavar="RANGE=DEVICE",
                        help="Inclusive N or N-M range mapped to GPU id or host; repeat and cover all layers.")
    parser.add_argument("--offload-experts", default="none", metavar="all|none|N-M", help="Offload routed expert weights only.")
    parser.add_argument("--storage-shard", action="append", type=_bytes, metavar="N",
                        help="Assume the engine mmaps this shard on storage. Repeat with 1-based positions in the --gguf list.")
    parser.add_argument("--storage-pattern", action="append", default=[], metavar="GLOB",
                        help="Assume matching tensor names stay mmap-backed on storage. Repeat for more patterns.")
    parser.add_argument("--share-tied", action="store_true", help="Assert that the engine shares compatible tied weights.")
    for name in ("workspace", "allocator", "gpu-staging", "gpu-loading"):
        parser.add_argument(f"--{name}-bytes", action="append", default=[], metavar="GPU=BYTES",
                            help="Uncalibrated byte allowance; repeat per GPU. Explicit zero is allowed.")
    parser.add_argument("--host-pinned-bytes", type=_bytes, help="Pinned staging; required when GPU experts are offloaded.")
    parser.add_argument("--host-engine-bytes", type=_bytes, help="Resident host engine state; omission means unknown.")
    parser.add_argument("--host-loading-bytes", type=_bytes, default=0, help="Additional peak host loading copies (default: 0).")
    parser.add_argument("--host-page-cache-bytes", type=_bytes, default=0,
                        help="Uncalibrated page-cache allowance charged to host RAM (default: 0).")
    parser.add_argument("--mtp", choices=("on", "off"))
    parser.add_argument("--speculative-tokens", type=_bytes, help="Defaults to 1 with MTP on, 0 with MTP off.")
    parser.add_argument("--mtp-device", help="Device for MTP heads and buffers; defaults to --device.")
    parser.add_argument("--mtp-tensor", action="append", default=[], help="Inventory tensor belonging to MTP; repeat as needed.")
    parser.add_argument("--mtp-weight-bytes", type=_bytes, help="All head weights, only if not in the inventory.")
    parser.add_argument("--mtp-head-kv-bytes", type=_bytes, help="All head KV bytes per sequence at this context.")
    parser.add_argument("--mtp-draft-bytes-per-token", type=_bytes, help="Draft bytes per speculative token per sequence.")
    parser.add_argument("--unload-mtp-heads", action="store_true", help="Assert engine unloads head weights when MTP is off.")
    parser.add_argument("--json", action="store_true", help="Emit a structured fit report with byte units.")


def _device_bytes(items: list[str], gpu_ids: set[str]) -> dict[str, int]:
    result: dict[str, int] = {}
    for item in items:
        device, separator, amount = item.partition("=")
        if not separator or device not in gpu_ids or device in result:
            raise ValidationError("byte allowances require unique profile GPU=BYTES entries")
        try:
            result[device] = _bytes(amount)
        except argparse.ArgumentTypeError as error:
            raise ValidationError(str(error)) from error
    return result


def _fit(args: argparse.Namespace) -> FitReport:
    if not args.concurrency or not args.page_size or not args.cache_alignment:
        raise ValidationError("concurrency, page-size and cache-alignment must be positive")
    profile = load_profile(args.profile)
    gpu_ids = {gpu.id for gpu in profile.gpus}
    workspace = _device_bytes(args.workspace_bytes, gpu_ids)
    allocator = _device_bytes(args.allocator_bytes, gpu_ids)
    staging = _device_bytes(args.gpu_staging_bytes, gpu_ids)
    loading = _device_bytes(args.gpu_loading_bytes, gpu_ids)
    allowances = {gpu: DeviceAllowance(workspace.get(gpu), allocator.get(gpu), staging.get(gpu), loading.get(gpu, 0))
                  for gpu in gpu_ids}
    mtp = MTPSettings(
        enabled=args.mtp == "on",
        speculative_tokens=args.speculative_tokens if args.speculative_tokens is not None else (1 if args.mtp == "on" else 0),
        device=args.mtp_device, head_tensor_names=tuple(args.mtp_tensor), head_weight_bytes=args.mtp_weight_bytes,
        head_kv_bytes_per_sequence=args.mtp_head_kv_bytes, draft_bytes_per_token=args.mtp_draft_bytes_per_token,
        unload_heads_when_disabled=args.unload_mtp_heads,
    )
    if mtp.enabled and mtp.speculative_tokens == 0:
        raise ValidationError("enabled MTP requires positive speculative-tokens")
    if args.file_bytes is not None and len(args.file_bytes) != len(args.gguf):
        raise ValidationError("provide one --file-bytes for each --gguf")
    if any(not 1 <= number <= len(args.gguf) for number in args.storage_shard):
        raise ValidationError("--storage-shard must be a 1-based position in the --gguf list")
    sizes = args.file_bytes if args.file_bytes is not None else [None] * len(args.gguf)
    shards = []
    for number, (path, file_size) in enumerate(zip(args.gguf, sizes, strict=True), 1):
        try:
            shard = load_gguf(path, declared_file_size=file_size)
            if file_size is not None:
                reconcile_gguf_size(shard)
        except GGUFError as error:
            raise GGUFError(f"GGUF input {number}: {error}") from error
        shards.append(shard)
    plan = PlacementPlan(storage_patterns=tuple(args.storage_pattern))
    try:
        plan = replace(plan, storage_shards=tuple(f"shard-{gguf_shard_info(shards[number - 1])[0]}"
                                                   for number in args.storage_shard))
        # Metadata-only reads cannot supply a full payload hash or pinned revision.
        # These explicit unverified sentinels are not fabricated artifact digests.
        model, quantization = normalize_gguf(
            shards, model_id="local-model", revision="unverified-local-revision",
            quantization_id="local-quantization", artifact_revision="unverified-local-revision",
            artifact_digest="unverified-local-artifact-set",
        )
    except UnresolvedMetadata as error:
        weights = None
        mapped = None
        if error.reason != "incomplete_shards":
            tensors, formats = gguf_weight_inventory(shards)
            inventory = account_weights(tensors, formats)
            weights = {shard_id: amount.stored_bytes for shard_id, amount in inventory.by_shard.items()} or None
            if plan.uses_storage:
                mapped = storage_weights(plan, tensors, formats)
        reason = error.reason if error.reason == "unsupported_architecture_kv" else str(error)
        return incomplete_fit(profile, context_tokens=args.context, concurrency=args.concurrency, mtp=mtp,
                              reason=reason, gguf_tensor_bytes_by_shard=weights, mapped_weights=mapped,
                              page_cache_bytes=args.host_page_cache_bytes)
    layer_devices: dict[int, str] = {}
    for item in args.layer_device:
        selected, separator, device = item.partition("=")
        if not separator or device not in gpu_ids | {"host"}:
            raise ValidationError("layer-device requires RANGE=profile-GPU-id or RANGE=host")
        indices = layer_range(selected, {layer.index for layer in model.layers})
        if indices & layer_devices.keys():
            raise ValidationError("layer-device ranges overlap")
        layer_devices.update({index: device for index in indices})
    plan = replace(plan, policy="per_layer" if args.layer_device else "single_gpu", default_device=args.device,
                   layer_devices=layer_devices, offload_experts=args.offload_experts, share_tied=args.share_tied)
    report = estimate_fit(
        model, quantization, profile, context_tokens=args.context, concurrency=args.concurrency,
        key_cache_type=args.kv_type, value_cache_type=args.kv_value_type or args.kv_type,
        plan=plan, device_allowances=allowances,
        host_allowance=HostAllowance(args.host_pinned_bytes, args.host_engine_bytes, args.host_loading_bytes,
                                     args.host_page_cache_bytes), mtp=mtp,
        allocated_context_tokens=args.allocated_context, page_size_tokens=args.page_size,
        cache_alignment_bytes=args.cache_alignment, reclaims_window=args.reclaims_window,
    )
    return replace(report, assumptions=[*report.assumptions,
                   "Artifact revision and full payload digests are unverified: this is an offline metadata-only estimate."])


def _print_fit(report: FitReport) -> None:
    print(f"Decision: {report.decision.value.replace('_', ' ')} ({report.calibration})")
    if report.gguf_tensor_bytes_by_shard is not None:
        for shard_id, stored_bytes in report.gguf_tensor_bytes_by_shard.items():
            print(f"GGUF {shard_id} stored tensor bytes: {stored_bytes}")
    print("All amounts are bytes; required = peak + reserved margin.")
    show_storage = "storage" in report.devices
    stored_heading = f"{'Stored':>14} " if show_storage else ""
    print(f"{'Device':<14} {stored_heading}{'Budget':>14} {'Persistent':>14} {'Peak':>14} {'Reserve':>14} {'Remaining':>14}  Decision")
    for device, result in report.devices.items():
        sizes = (
            result.budget_bytes, result.persistent_bytes, result.peak_bytes,
            result.reserved_margin_bytes, result.remaining_bytes,
        )
        missing = "n/a" if device == "storage" else "unknown"
        values = [str(value) if value is not None else missing for value in sizes]
        if show_storage:
            values.insert(0, str(result.components_bytes["weights_bytes"]) if device == "storage" else "n/a")
        decision = result.decision.value.replace("_", " ") if result.decision is not None else "n/a"
        print(f"{device:<14} " + " ".join(f"{value:>14}" for value in values) + f"  {decision}")
    page_cache = report.devices["host"].components_bytes["page_cache_bytes"]
    if show_storage or page_cache:
        allowance = "unknown" if page_cache is None else f"{page_cache} bytes"
        print(f"Host page-cache allowance: {allowance} (uncalibrated)")
    for reason in report.reasons:
        print(f"Reason: {reason}")
    for assumption in report.assumptions:
        print(f"Assumption: {assumption}")


def _speed_arguments(parser: argparse.ArgumentParser) -> None:
    _managed_arguments(parser)
    library_cli.model_arguments(parser)
    library_cli.sampler_arguments(parser)
    parser.add_argument("--base-url", help="Runtime endpoint, e.g. http://example.com; otherwise MODELLAB_OPENAI_BASE_URL.")
    parser.add_argument("--api-key", help="Runtime key; otherwise MODELLAB_OPENAI_API_KEY. Never persisted.")
    parser.add_argument("--model", help="Runtime alias for openai, local model path for managed engines; never persisted.")
    parser.add_argument("--engine-style", choices=("openai", "llamacpp"), default="openai",
                        help="llamacpp explicitly disables prompt caching; all speed samples use distinct prompts.")
    parser.add_argument("--model-context-limit", type=_bytes, help="Caller-asserted total input + output limit.")
    parser.add_argument("--contexts", nargs="+", type=_bytes, default=list(DEFAULT_CONTEXTS),
                        help="Input-token targets. Choose the top target as the limit minus output tokens "
                             f"and a template margin (normally {DEFAULT_TEMPLATE_MARGIN} tokens).")
    parser.add_argument("--output-tokens", "--max-tokens", type=_bytes)
    parser.add_argument("--warmups", type=_bytes, default=1,
                        help="Warmup count. Without a tokenizer, calibration can require up to three warmups.")
    parser.add_argument("--repeats", type=_bytes, default=3)
    parser.add_argument("--seed", type=_bytes, default=0)
    parser.add_argument("--mtp", nargs="+", choices=("on", "off", "uncontrolled"), default=["off", "on"],
                        help="Generic endpoints reject on/off control. uncontrolled measures the server default, labeled explicitly.")
    parser.add_argument("--non-streaming", action="store_true")
    parser.add_argument("--stream-usage", action="store_true", help="Declare endpoint support for stream_options.include_usage.")
    parser.add_argument("--timeout", type=float, default=30, help="Per socket-operation timeout in seconds.")
    parser.add_argument("--runs-dir", type=Path, help="Results directory inside this workspace (default: runs/).")
    parser.epilog = "Cache policy: disabled for llamacpp, distinct_prompts otherwise. Exit codes: 0 complete, 2 invalid settings, 3 partial/unsupported."


def _speed(args: argparse.Namespace) -> int:
    config = SpeedConfig(model_context_limit=args.model_context_limit, contexts=tuple(args.contexts),
                         mtp_modes=tuple(args.mtp), output_tokens=args.output_tokens, warmups=args.warmups,
                         repeats=args.repeats, seed=args.seed, stream=not args.non_streaming, sampling=args.sampling)
    capabilities = replace(DEFAULT_CAPABILITIES, usage_counts=Support.SUPPORTED if args.stream_usage else Support.UNKNOWN)
    artifacts = _artifacts(args)
    profile = load_profile(args.profile) if args.profile is not None else None
    managed = _managed_adapter(args, config, profile=profile)
    with (managed if managed is not None else SpeedEndpoint(
            args.base_url, args.api_key, capabilities=capabilities, seed=config.seed,
            timeout_seconds=args.timeout, max_request_bytes=8 * 1024 * 1024, engine_style=args.engine_style,
            engine_label=args.engine_label)) as adapter:
        run = run_speed(adapter, managed.model_id if managed is not None else args.model, config,
                        tokenizer=adapter.tokenize, runs_directory=args.runs_dir, artifacts=artifacts,
                        retry_of=args.retry_of, profile=profile)
    _print_v100_preflight(run.v100_preflight)
    print(f"{run.id}: {run.status}; {len(run.results)} cells; runs directory contains manifest.json and results.json")
    print(f"Prompt cache policy: {prompt_cache_policy(adapter)}.")
    for cell in run.results:
        options = cell.settings.engine_options
        details = f"; requested input tokens={options['input_tokens_requested']}; input verification={options['input_length_verification']}"
        if (count := cell.metrics["input_tokens"].value) is not None:
            details += f"; measured input tokens={count}"
        if (count := options.get("calibration_input_tokens")) is not None:
            details += f"; calibration input tokens={count}"
        if (count := cell.metrics["prefill_tokens"].value) is not None:
            details += f"; processed prompt tokens={count}"
        if (count := options.get("min_rejected_processed_tokens")) is not None:
            details += f"; min rejected processed tokens={count}"
        print(f"{cell.case_group_id}: {cell.status.value}; samples={cell.sample_count}; reason={cell.reason_code or 'none'}{details}")
    return 0 if run.status == "complete" else 3


def _suite_arguments(parser: argparse.ArgumentParser, suite: str) -> None:
    _managed_arguments(parser)
    library_cli.model_arguments(parser)
    library_cli.sampler_arguments(parser)
    parser.add_argument("--base-url", help="Runtime endpoint. Private cases require a permitted literal IP URL or a managed engine.")
    parser.add_argument("--api-key", help="Runtime key. Synthetic runs can also use MODELLAB_OPENAI_API_KEY.")
    parser.add_argument("--model", help="Runtime alias for openai, local model path for managed engines; never persisted.")
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument("--cases", type=Path, help="Synthetic JSON cases inside this workspace. Defaults to the built-in suite.")
    cases.add_argument("--private-cases", type=Path, help="Private JSON cases outside this workspace. Requires --scratch-dir.")
    parser.add_argument("--scratch-dir", type=Path, help="Scratch directory outside this workspace for private cases.")
    parser.add_argument("--private-endpoint-network", action="append", default=[], metavar="CIDR",
                        help="Allow a literal IP endpoint in this private or loopback CIDR. Repeat to add networks.")
    parser.add_argument("--min-count", type=_bytes, default=DEFAULT_MIN_COUNT,
                        help="Minimum evaluated cases for publishing a private aggregate (default: 5).")
    parser.add_argument("--output-tokens", "--max-tokens", type=_bytes)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--runs-dir", type=Path, help="Aggregate results directory inside this workspace.")
    if suite == "writing":
        parser.add_argument("--seed", type=_bytes, default=0, help="Seed for blind presentation order.")
        for role in ("judge", "baseline"):
            parser.add_argument(f"--{role}-model", help=f"Runtime {role} alias. Defaults to the candidate model.")
            parser.add_argument(f"--{role}-base-url", help=f"Explicit separate OpenAI-compatible {role} endpoint.")
            parser.add_argument(f"--{role}-api-key", help=f"Explicit runtime key for the separate {role} endpoint.")
            parser.add_argument(f"--{role}-sha256", help=f"Known SHA-256 of the {role} model artifact.")
    if suite == "rp":
        parser.add_argument("--judge-model-id", help="Use a registered judge endpoint and model.")
        parser.add_argument("--judge-model", help="Judge runtime model alias.")
        parser.add_argument("--judge-base-url", help="Explicit OpenAI-compatible judge endpoint.")
        parser.add_argument("--judge-api-key", help="Explicit judge endpoint credential.")
        parser.add_argument("--judge-max-tokens", type=_bytes, help=f"RP judge output budget (default: {privacy.RP_JUDGE_MAX_TOKENS}).")
        parser.add_argument("--private-transcripts", type=Path, help="Opt in to private transcripts outside the checkout.")
        parser.add_argument("--size", choices=rp.SIZES, help="Select a cumulative RP case size. Defaults to big.")
    parser.epilog = ("Public RP transcripts are stored separately from aggregates." if suite == "rp"
                     else "Only suite aggregates are saved.")


class _TaskJournal(RunJournal):
    """Use the shared task manifest and lifecycle with a versioned result schema."""

    def __init__(self, adapter: EngineAdapter, args: argparse.Namespace, *, artifacts: ArtifactDigests,
                 profile: HardwareProfile | None, source: str, experiment: dict[str, object]) -> None:
        self._task = args.suite
        self._experiment = experiment
        # The shared journal initializes its task manifest through the tools
        # route. Install the evaluator's schema before retry matching or writes.
        super().__init__(adapter, "tools", runs_directory=args.runs_dir, retry_of=args.retry_of,
                         artifacts=artifacts, output_tokens=args.output_tokens, profile=profile, source=source,
                         min_count=args.min_count if args.private_cases is not None else None, sampling=args.sampling)
        self._configure()

    def _configure(self) -> None:
        self.suite = self._task
        self.manifest["suite"] = self.suite + "-v1"
        self.manifest["settings"] = {**self.manifest["settings"], **self._experiment}
        self.manifest["normalization_contract"] = ("python-call-tests-v1" if self.suite == "coding"
                                                  else writing.TEMPLATE_VERSION)

    def _retry_group(self, root: Path, attempt: str) -> str:
        # Retry matching compares evaluator-specific settings as well.
        self._configure()
        return super()._retry_group(root, attempt)

    def checkpoint_summary(self, args: argparse.Namespace, summary: coding.CodingResult | writing.WritingResult) -> None:
        result = _task_result(self, args, summary)
        _atomic_json(self.directory / "results.json", [result.to_dict()])
        self.results = {result.id: result}

    def _finish(self, reason: str | None) -> None:
        if reason == "incomplete_suite" and any(result.reason_code == "isolation_unavailable"
                                               for result in self.results.values()):
            reason = "isolation_unavailable"
        super()._finish(reason)


_WRITING_METRICS = {
    "wins": "count", "ties": "count", "losses": "count", "abstentions": "count", "invalid_verdicts": "count",
    "generation_failures": "count", "order_comparisons": "count", "win_rate": "fraction", "tie_rate": "fraction",
    "loss_rate": "fraction", "order_bias": "fraction",
}
_CODING_METRICS = {"passed_count": "count", "failed_count": "count", "timeout_count": "count"}
_TASK_CODES = {"isolation_unavailable", "interrupted", "incomplete_suite"}


def _task_result(journal: _TaskJournal, args: argparse.Namespace,
                 summary: coding.CodingResult | writing.WritingResult) -> Result:
    public = summary.to_dict()
    options = {"suite": args.suite + "-v1", "context_tokens": "unmeasured_schema_placeholder",
               "cache_types": "uncontrolled_schema_placeholders", "mtp_mode": "uncontrolled"}
    if isinstance(summary, writing.WritingResult):
        units = _WRITING_METRICS
        samples = (summary.wins + summary.ties + summary.losses + summary.abstentions + summary.invalid_verdicts) // 2
        options["judge_mode"] = "self_judged" if summary.judge_mode == "self_judged" else "separate_judge"
    else:
        units = _CODING_METRICS
        samples = (summary.passed or 0) + (summary.failed or 0) + (summary.timeouts or 0)
    suppressed = args.private_cases is not None and samples < args.min_count and summary.status != ResultStatus.UNSUPPORTED
    metrics = {} if suppressed else {name: Metric(unit=unit, value=privacy.number(public[name]), uncertainty=None)
                                    for name, unit in units.items()}
    reason = summary.reason_code if summary.reason_code in _TASK_CODES or summary.reason_code is None else "runner_error"
    settings = ExperimentSettings(context_tokens=1, output_tokens=args.output_tokens, concurrency=1,
                                  key_cache_type=CacheType.F16, value_cache_type=CacheType.F16, mtp_enabled=False,
                                  engine_options=options)
    return Result(schema_version=1, id=journal.id + "-aggregate", run_id=journal.id, case_group_id=args.suite + "-aggregate",
                  settings=settings, status=summary.status, sample_count=0 if suppressed else samples, metrics=metrics, fit=None,
                  reason_code="group_suppressed" if suppressed else reason)


def _writing_services(args: argparse.Namespace, adapter: EngineAdapter, model: str,
                      stack: ExitStack) -> tuple[dict[str, object], dict[str, object]]:
    if not 0 <= args.seed <= 2**32 - 1:
        raise UserError("invalid writing seed")
    config: dict[str, object] = {"seed": args.seed}
    experiment: dict[str, object] = {
        "seed": args.seed, "rubric": writing.RUBRIC_VERSION, "judge_template": writing.TEMPLATE_VERSION,
        "judge_temperature": writing.TEMPERATURE, "judge_max_tokens": writing.JUDGE_MAX_TOKENS, "judgments_per_pair": 2,
    }
    for role in ("judge", "baseline"):
        endpoint = getattr(args, role + "_base_url")
        key = getattr(args, role + "_api_key")
        alias = getattr(args, role + "_model")
        digest = getattr(args, role + "_sha256")
        if ((key is not None and endpoint is None) or (alias is not None and not alias.strip())
                or (digest is not None and privacy.digest(digest) is None)):
            raise UserError("invalid writing service settings")
        if endpoint is not None and args.private_cases is not None:
            privacy.local_endpoint(endpoint)
        client = (stack.enter_context(OpenAIAdapter(endpoint, key or "", timeout_seconds=args.timeout))
                  if endpoint is not None else adapter)
        config.update({role + "_adapter": client, role + "_model": alias or model, role + "_sha256": digest})
        experiment[role + "_adapter"] = "separate_endpoint" if endpoint is not None else "candidate_endpoint"
        experiment[role + "_sha256"] = privacy.digest(digest)
    experiment["judge_mode"] = "self_judged" if config["judge_model"] == model else "separate_judge"
    return config, experiment


def _extended_suite(args: argparse.Namespace, adapter: EngineAdapter, model: str, *,
                    artifacts: ArtifactDigests, profile: HardwareProfile | None) -> SuiteRun:
    if not 1 <= args.output_tokens <= 65536 or args.min_count < 1:
        raise UserError("invalid suite settings")
    private = args.private_cases is not None
    builtin = privacy.WORKSPACE / "suites" / "data" / f"{args.suite}.json"
    path = privacy.case_path(args.private_cases or args.cases or builtin, private=private)
    scratch = privacy.scratch_path(args.scratch_dir) if private else None
    with ExitStack() as stack:
        if args.suite == "writing":
            config, experiment = _writing_services(args, adapter, model, stack)
            evaluator = writing.run_writing
            load = writing.load_cases
        else:
            config, experiment = {}, {"isolation_backend": "bubblewrap"}
            evaluator = coding.run_coding
            load = coding.load_cases
        document, dataset_sha256 = read_json_document(path, private=private)
        cases = load(document)
        source = "private" if private else "synthetic_file" if args.cases is not None else "synthetic_builtin"
        if source == "synthetic_builtin":
            experiment["suite_cases_sha256"] = dataset_sha256
        replay = stack.enter_context(privacy.scratch_replay(scratch)) if scratch is not None else None
        journal = _TaskJournal(adapter, args, artifacts=artifacts, profile=profile, source=source, experiment=experiment)

        def work() -> str | None:
            if replay is not None:
                json.dump({"schema_version": 1, "attempt_id": journal.id, "dataset_sha256": dataset_sha256,
                           "cases_path": str(path)}, replay)
                replay.flush()
            summary = evaluator(adapter, model, cases=cases, output_tokens=args.output_tokens, sampling=args.sampling, **config)
            journal.checkpoint_summary(args, summary)
            return "incomplete_suite" if summary.reason_code == "isolation_unavailable" else summary.reason_code

        journal.execute(work)
        return SuiteRun(journal.id, journal.status, next(iter(journal.results.values()), None), journal.directory,
                        journal.v100_preflight)


def _rp_suite(args: argparse.Namespace, adapter: EngineAdapter, model: str, *, artifacts: ArtifactDigests,
              profile: HardwareProfile | None, test_size: str) -> SuiteRun:
    endpoint = args.judge_base_url
    if (args.judge_api_key is not None and endpoint is None) or (args.judge_model is not None and not args.judge_model.strip()):
        raise UserError("invalid RP judge settings")
    judge_max_tokens = args.judge_max_tokens if args.judge_max_tokens is not None else privacy.RP_JUDGE_MAX_TOKENS
    with ExitStack() as stack:
        judge = (stack.enter_context(OpenAIAdapter(endpoint, args.judge_api_key or "", timeout_seconds=args.timeout))
                 if endpoint is not None else adapter if args.judge_model is not None else None)
        return rp.run_rp(adapter, model, judge_adapter=judge, judge_model=args.judge_model, judge_max_tokens=judge_max_tokens,
                         cases_path=args.cases, private_cases=args.private_cases, scratch_dir=args.scratch_dir,
                         private_transcripts=args.private_transcripts, min_count=args.min_count, test_size=test_size,
                         runs_directory=args.runs_dir, output_tokens=args.output_tokens, sampling=args.sampling,
                         artifacts=artifacts, retry_of=args.retry_of, profile=profile)


def _execute_suite(args: argparse.Namespace, *, test_size: str | None = None, public_transcripts: bool = False) -> SuiteRun:
    private = args.private_cases is not None
    if private != (args.scratch_dir is not None):
        raise UserError("private cases and scratch directory must be supplied together")
    if args.private_endpoint_network and not private:
        raise UserError("private endpoint networks require private cases")
    policy = (private_endpoint_policy(args.base_url, args.private_endpoint_network, managed=args.engine != "openai")
              if private else nullcontext())
    with policy:
        if private and args.suite == "rp":
            if args.engine != "openai":
                raise UserError("private RP requires explicit candidate and judge endpoints")
            privacy.local_endpoint(args.judge_base_url)
        artifacts = _artifacts(args)
        profile = load_profile(args.profile) if args.profile is not None else None
        managed = _managed_adapter(args, profile=profile)
        key = "" if private and args.api_key is None else args.api_key
        with (managed if managed is not None else OpenAIAdapter(
                args.base_url, key, timeout_seconds=args.timeout, engine_label=args.engine_label)) as adapter:
            model = managed.model_id if managed is not None else args.model
            if args.suite in ("coding", "writing"):
                run = _extended_suite(args, adapter, model, artifacts=artifacts, profile=profile)
            elif args.suite == "rp":
                run = _rp_suite(args, adapter, model, artifacts=artifacts, profile=profile, test_size=test_size or "big")
            else:
                run = run_suite(adapter, model, args.suite, cases_path=args.cases, private_cases=args.private_cases,
                                scratch_dir=args.scratch_dir, private_base_url=args.base_url, min_count=args.min_count,
                                runs_directory=args.runs_dir, output_tokens=args.output_tokens, artifacts=artifacts,
                                retry_of=args.retry_of, profile=profile, sampling=args.sampling,
                                test_size=test_size, public_transcripts=public_transcripts)
    return run


def _suite(args: argparse.Namespace) -> int:
    run = _execute_suite(args, test_size=getattr(args, "size", None))
    _print_v100_preflight(run.v100_preflight)
    if args.suite in ("coding", "writing", "rp") and run.result is not None:
        result = run.result
        details = [result.settings.engine_options.get("judge_mode"), result.reason_code]
        if result.metrics and result.status != ResultStatus.UNSUPPORTED:
            details.extend(f"{name}={metric.value}" for name, metric in result.metrics.items())
        print(f"{run.id}: {result.status.value}; " + "; ".join(detail for detail in details if detail))
    elif run.result is None or not run.result.metrics:
        print(f"{run.id}: {run.status}; aggregate unavailable")
    else:
        metrics = run.result.metrics
        print(f"{run.id}: {run.status}; pass rate={metrics['pass_rate'].value}; "
              f"evaluated={run.result.sample_count}; invalid={metrics['invalid_outputs'].value}")
    return 0 if run.status == "complete" else 3


def _managed_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--retry-of", help="Attempt ID to retry within the same results directory.")
    parser.add_argument("--model-sha256", help="Known SHA-256 of the model artifact or artifact set.")
    parser.add_argument("--quantization-sha256", help="Known SHA-256 of the quantization artifact.")
    parser.add_argument("--tokenizer-sha256", help="Known SHA-256 of the tokenizer artifact.")
    parser.add_argument("--engine", choices=library.ENGINES,
                        help="Managed engines require a local model path; openai uses a runtime model alias.")
    parser.add_argument("--binary", type=Path, help="Explicit local executable server binary.")
    parser.add_argument("--server-context", type=_bytes, help="Server context allocation; speed defaults to largest supported cell plus output.")
    parser.add_argument("--n-gpu-layers", type=int)
    parser.add_argument("--tensor-split", nargs="+", type=float)
    parser.add_argument("--expert-offload", default="none", help="none, all, or inclusive N-M; requires advertised CPU MoE/override flags.")
    parser.add_argument("--kv-type", choices=("f16", "q8_0", "q4_0"))
    parser.add_argument("--kv-value-type", choices=("f16", "q8_0", "q4_0"))
    parser.add_argument("--flash-attn", choices=("on", "off", "auto"))
    parser.add_argument("--speculative-tokens", type=_bytes, default=4)
    parser.add_argument("--ready-timeout", type=float, default=120)
    parser.add_argument("--probe-timeout", type=float, default=5)
    parser.add_argument("--fork-config", type=Path, help="Required pinned fork TOML for strata/onecat_vllm.")
    parser.add_argument("--profile", type=Path, help="Optional hardware profile to record and check during V100 fork preflight.")
    parser.add_argument("--nvidia-smi", type=Path, help="Explicit GPU probe executable; defaults to nvidia-smi on PATH.")
    parser.add_argument("--gpu-memory-utilization", type=float, help="1Cat-vLLM serve option; requires advertised support.")
    parser.add_argument("--tensor-parallel-size", type=int, help="1Cat-vLLM serve option; requires advertised support.")
    parser.add_argument("--kv-cache-dtype", help="1Cat-vLLM dtype spelling, validated against serve help.")
    parser.add_argument("--tool-call-parser", help="1Cat-vLLM parser spelling, validated against serve help.")


def _managed_adapter(args: argparse.Namespace, config: SpeedConfig | None = None, *,
                     profile: HardwareProfile | None = None) -> LlamaCppAdapter | None:
    fork = args.engine in ("strata", "onecat_vllm")
    if not fork and any(value is not None for value in (args.fork_config, args.nvidia_smi)):
        raise UserError("fork options require a V100 fork engine")
    if args.engine != "onecat_vllm" and any(value is not None for value in (
            args.gpu_memory_utilization, args.tensor_parallel_size, args.kv_cache_dtype, args.tool_call_parser)):
        raise UserError("serve options require onecat_vllm")
    if args.engine == "openai":
        if (any(value is not None for value in (args.binary, args.server_context, args.n_gpu_layers, args.tensor_split,
                                               args.kv_type, args.kv_value_type, args.flash_attn))
                or args.expert_offload != "none" or args.speculative_tokens != 4
                or args.ready_timeout != 120 or args.probe_timeout != 5):
            raise UserError("managed options require a managed engine")
        return None
    if args.binary is None or args.base_url is not None or args.api_key not in (None, ""):
        raise UserError("managed engines require binary and local model paths, without endpoint credentials")
    needed = max((value + config.output_tokens for value in config.contexts
                  if value + config.output_tokens <= config.model_context_limit), default=1) if config else args.output_tokens
    context = args.server_context if args.server_context is not None else needed if config else max(4096, needed)
    if context < needed:
        raise UserError("server context must cover requested input and output")
    settings = ServerSettings(context_size=context, n_gpu_layers=args.n_gpu_layers, tensor_split=tuple(args.tensor_split or ()),
                              expert_offload=args.expert_offload, key_cache_type=args.kv_type,
                              value_cache_type=args.kv_value_type, flash_attention=args.flash_attn,
                              speculative_tokens=args.speculative_tokens, seed=config.seed if config else 0)
    extras = {}
    if fork:
        if args.fork_config is None:
            raise UserError("V100 forks require pinned fork configuration")
        extras = {"fork_config": load_fork_config(args.fork_config), "nvidia_smi": args.nvidia_smi or "nvidia-smi",
                  "profile": profile}
    if args.engine == "onecat_vllm":
        extras["serve_settings"] = VLLMSettings(args.gpu_memory_utilization, args.tensor_parallel_size,
                                               args.kv_cache_dtype, args.tool_call_parser)
    cls = {"llamacpp": LlamaCppAdapter, "ik_llamacpp": IkLlamaCppAdapter,
           "strata": StrataAdapter, "onecat_vllm": OneCatVLLMAdapter}[args.engine]
    return cls(args.binary, Path(args.model), settings=settings, ready_timeout=args.ready_timeout,
               probe_timeout=args.probe_timeout, request_timeout=args.timeout,
               stream_usage=getattr(args, "stream_usage", False), **extras)


def _artifacts(args: argparse.Namespace) -> ArtifactDigests:
    return ArtifactDigests(args.model_sha256, args.quantization_sha256, args.tokenizer_sha256)


def _print_v100_preflight(check: dict[str, object] | None) -> None:
    if check is not None:
        print(f"V100 preflight: {check['status']}; reasons={','.join(check['reasons']) or 'none'}")


def _tests_arguments(parser: argparse.ArgumentParser) -> None:
    library_cli.library_argument(parser)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("list", "show", "add", "remove", "run"):
        command = actions.add_parser(action)
        if action == "run":
            _suite_arguments(command, "rp")
        else:
            library_cli.library_argument(command)
            command.add_argument("--model-id", required=True)
        if action != "list":
            command.add_argument("--set", dest="test_set", choices=library.SETS, required=True)
        if action == "add":
            command.add_argument("--private-cases", type=Path)


def _tests(args: argparse.Namespace) -> int:
    store = library.Library(getattr(args, "library", None))
    if args.action == "list":
        print(json.dumps({"available": library.SETS, "selected": store.selections(args.model_id)}, sort_keys=True, indent=2))
        return 0
    if args.action in ("add", "remove"):
        store.change_selection(args.model_id, args.test_set, getattr(args, "private_cases", None),
                               remove=args.action == "remove")
        return 0
    private_path = store.selections(args.model_id).get(args.test_set)
    suite, size = args.test_set.split(":")
    if args.action == "show":
        information = {"set": args.test_set, "private_cases": private_path}
        if private_path is None:
            module = tools if suite == "tools" else rp
            path = privacy.case_path(privacy.WORKSPACE / "suites" / "data" / f"{suite}.json", private=False)
            cases = module.select_cases(module.load_cases(read_json_document(path)[0]), size)
            information["cases"] = [case.id for case in cases]
        print(json.dumps(information, sort_keys=True, indent=2))
        return 0
    if args.size is not None or (suite != "rp" and any(option is not None for option in (
            args.judge_model_id, args.judge_model, args.judge_base_url, args.judge_api_key,
            args.judge_max_tokens, args.private_transcripts))):
        raise UserError("unsupported test set options")
    args.suite = suite
    if private_path is not None and args.private_cases is None and args.cases is None:
        args.private_cases = Path(private_path)
    if args.private_cases is not None and args.scratch_dir is None:
        args.scratch_dir = store.root / "scratch"
    library_cli.resolve_run(args)
    result = _execute_suite(args, test_size=size, public_transcripts=True)
    store.save_summary(args.model_id, result.id, args.test_set, result.status, result.result)
    print(f"{args.test_set}  {result.id}  {result.status}")
    print(f"{'Metric':<34} Value")
    if result.result is not None:
        for name, metric in result.result.metrics.items():
            print(f"{name:<34} {metric.value if metric.value is not None else 'n/a'}")
        if (judge_mode := result.result.settings.engine_options.get("judge_mode")) is not None:
            print(f"{'judge_mode':<34} {judge_mode}")
    return 0 if result.status == "complete" else 3


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch model discovery, fit estimates and evaluation runs."""
    parser = argparse.ArgumentParser(
        prog="modellab", description="A test bench for local language models."
    )
    library_cli.library_argument(parser)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("scout", "Discover models, quantizations, and engine forks."),
        ("fit", "Estimate model VRAM and host RAM requirements."),
        ("golden", "Extract public GGUF validation records."),
        ("run", "Measure speed and evaluate task suites."),
        ("report", "Write run reports and a results table."),
        ("registry", "Manage an external registry of model configurations."),
        ("tests", "Manage and run per-model test sets."),
        ("tune", "Sweep per-request sampler settings and rank the results."),
    ):
        command = commands.add_parser(name, help=description, description=description)
        if name == "fit":
            _fit_arguments(command)
        elif name == "golden":
            _golden_arguments(command)
        elif name == "scout":
            _scout_arguments(command)
        elif name == "registry":
            library_cli.registry_arguments(command)
        elif name == "tests":
            _tests_arguments(command)
        elif name == "tune":
            tune.arguments(command)
        elif name == "report":
            command.add_argument("--runs-dir", type=Path, required=True, help="Directory holding stored run attempts.")
            command.add_argument("--run", metavar="ID", help="Render Markdown only for this attempt.")
            command.add_argument("--csv", type=Path, help="Cross-run CSV path (default: results.csv in the output directory).")
            command.add_argument("--out", type=Path, help="Output directory (default: the runs directory).")
        elif name == "run":
            library_cli.library_argument(command)
            suites = command.add_subparsers(dest="suite", required=True)
            speed = suites.add_parser("speed", help="Run a synthetic speed matrix against an explicit endpoint.")
            _speed_arguments(speed)
            for name in ("tools", "reasoning", "coding", "writing", "rp"):
                suite = suites.add_parser(name, help=f"Evaluate the {name} suite and save aggregates only.")
                _suite_arguments(suite, name)
    args = parser.parse_args(argv)
    if args.command == "run":
        try:
            library_cli.resolve_run(args)
            return _speed(args) if args.suite == "speed" else _suite(args)
        except KeyboardInterrupt:
            print("Run interrupted.")
            return 3
        except (ServerError, UserError) as error:
            parser.error(str(error))
        except (OSError, ValueError):
            parser.error("invalid run settings, cases or unavailable results directory; no private data logged")
    if args.command == "scout":
        try:
            return _scout(args)
        except KeyboardInterrupt:
            return 3
        except ScoutError as error:
            if str(error).startswith("invalid_") or str(error) == "cache_directory_must_be_outside_checkout":
                parser.error(str(error))
            print(f"Scout unavailable ({error}).", file=sys.stderr)
            return 3
        except (OSError, ValueError):
            parser.error("invalid scouting settings, profile or cache")
    if args.command == "golden":
        try:
            _golden(args)
        except ValidationError as error:
            parser.error(str(error))
        except (OSError, ValueError):
            parser.error("invalid local golden input or output")
        return 0
    if args.command == "fit":
        try:
            library_cli.resolve_fit(args)
            report = _fit(args)
        except (OSError, ValidationError) as error:
            parser.error(str(error))
        except UserError as error:
            parser.error(str(error))
        except ValueError:
            parser.error("invalid fit model, preset or settings")
        if args.json:
            print(report.to_json())
        else:
            _print_fit(report)
        return {Decision.FITS: 0, Decision.DOES_NOT_FIT: 1, Decision.INCOMPLETE: 3}[report.decision]
    if args.command == "tune":
        try:
            return tune.command(args)
        except (UserError, tune.TuneError) as error:
            parser.error(str(error))
        except KeyboardInterrupt:
            print("Operation interrupted.")
            return 3
        except (OSError, ValueError, RecursionError):
            parser.error("invalid sweep, library record, private endpoint or output directory")
    if args.command in ("registry", "tests"):
        try:
            return library_cli.registry_command(args) if args.command == "registry" else _tests(args)
        except KeyboardInterrupt:
            print("Operation interrupted.")
            return 3
        except (ServerError, UserError) as error:
            parser.error(str(error))
        except Exception:
            parser.error("invalid library path, record, or command settings")
    try:
        reports, rows = write_reports(args.runs_dir, run_id=args.run, csv_path=args.csv, out_directory=args.out)
    except ReportError as error:
        parser.error(str(error))
    print(f"Wrote Markdown reports ({reports}) and CSV rows ({rows}).")
    return 0
