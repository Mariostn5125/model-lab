"""Standard-library command-line entry point."""

import argparse
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

from modellab.benchmark import DEFAULT_CONTEXTS, SpeedConfig, SpeedEndpoint, prompt_cache_policy, run_speed
from modellab.engines import Support
from modellab.engines import LlamaCppAdapter, IkLlamaCppAdapter, ServerSettings, ServerError
from modellab.engines import StrataAdapter, OneCatVLLMAdapter, VLLMSettings
from modellab.engines.strata import load_fork_config
from modellab.privacy import DEFAULT_MIN_COUNT, private_endpoint_policy
from modellab.runner import ArtifactDigests
from modellab.engines.openai import DEFAULT_CAPABILITIES
from modellab.engines.openai import OpenAIAdapter
from modellab.suites import run_suite
from modellab.config import load_profile
from modellab.domain import HardwareProfile, ValidationError
from modellab.fit import MAX_BYTES
from modellab.metadata import UnresolvedMetadata, load_gguf, normalize_gguf
from modellab.placement import (
    Decision, DeviceAllowance, FitReport, HostAllowance, MTPSettings, PlacementPlan,
    estimate_fit, incomplete_fit, layer_range,
)


def _bytes(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected a nonnegative integer") from error
    if not 0 <= number <= MAX_BYTES:
        raise argparse.ArgumentTypeError("integer must be between 0 and 2^63-1")
    return number


def _fit_arguments(parser: argparse.ArgumentParser) -> None:
    parser.epilog = "Exit codes: 0 fits, 1 does not fit, 2 invalid input, 3 incomplete. Allowances are uncalibrated; omitted required amounts remain unknown."
    parser.add_argument("--profile", required=True, help="Hardware TOML profile.")
    parser.add_argument("--gguf", required=True, help="GGUF file (first shard for split models).")
    parser.add_argument("--shard", action="append", default=[], help="Additional GGUF shard; repeat for each file.")
    parser.add_argument("--context", type=_bytes, required=True, help="Requested tokens per sequence.")
    parser.add_argument("--concurrency", type=_bytes, default=1)
    parser.add_argument("--kv-type", choices=("f16", "q8_0", "q4_0"), default="f16", help="Key type and default value type.")
    parser.add_argument("--kv-value-type", choices=("f16", "q8_0", "q4_0"))
    parser.add_argument("--allocated-context", type=_bytes, help="Preallocated tokens per sequence before page rounding.")
    parser.add_argument("--page-size", type=_bytes, default=1, help="Token allocation block size.")
    parser.add_argument("--cache-alignment", type=_bytes, default=1, help="Bytes per cache-buffer alignment.")
    parser.add_argument("--reclaims-window", action="store_true", help="Assert that the engine reclaims sliding-window cache.")
    parser.add_argument("--device", help="Default/global GPU; defaults to the first profile GPU.")
    parser.add_argument("--layer-device", action="append", default=[], metavar="RANGE=DEVICE",
                        help="Inclusive N or N-M range mapped to GPU id or host; repeat and cover all layers.")
    parser.add_argument("--offload-experts", default="none", metavar="all|none|N-M", help="Offload routed expert weights only.")
    parser.add_argument("--share-tied", action="store_true", help="Assert that the engine shares compatible tied weights.")
    for name in ("workspace", "allocator", "gpu-staging", "gpu-loading"):
        parser.add_argument(f"--{name}-bytes", action="append", default=[], metavar="GPU=BYTES",
                            help="Uncalibrated byte allowance; repeat per GPU. Explicit zero is allowed.")
    parser.add_argument("--host-pinned-bytes", type=_bytes, help="Pinned staging; required when GPU experts are offloaded.")
    parser.add_argument("--host-engine-bytes", type=_bytes, help="Resident host engine state; omission means unknown.")
    parser.add_argument("--host-loading-bytes", type=_bytes, default=0, help="Additional peak host loading copies (default: 0).")
    parser.add_argument("--mtp", choices=("on", "off"), default="off")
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
    shards = [load_gguf(path) for path in [args.gguf, *args.shard]]
    try:
        # Metadata-only reads cannot supply a full payload hash or pinned revision.
        # These explicit unverified sentinels are not fabricated artifact digests.
        model, quantization = normalize_gguf(
            shards, model_id="local-model", revision="unverified-local-revision",
            quantization_id="local-quantization", artifact_revision="unverified-local-revision",
            artifact_digest="unverified-local-artifact-set",
        )
    except UnresolvedMetadata as error:
        return incomplete_fit(profile, context_tokens=args.context, concurrency=args.concurrency, mtp=mtp, reason=str(error))
    layer_devices: dict[int, str] = {}
    for item in args.layer_device:
        selected, separator, device = item.partition("=")
        if not separator or device not in gpu_ids | {"host"}:
            raise ValidationError("layer-device requires RANGE=profile-GPU-id or RANGE=host")
        indices = layer_range(selected, {layer.index for layer in model.layers})
        if indices & layer_devices.keys():
            raise ValidationError("layer-device ranges overlap")
        layer_devices.update({index: device for index in indices})
    plan = PlacementPlan("per_layer" if args.layer_device else "single_gpu", args.device,
                         layer_devices, args.offload_experts, args.share_tied)
    report = estimate_fit(
        model, quantization, profile, context_tokens=args.context, concurrency=args.concurrency,
        key_cache_type=args.kv_type, value_cache_type=args.kv_value_type or args.kv_type,
        plan=plan, device_allowances=allowances,
        host_allowance=HostAllowance(args.host_pinned_bytes, args.host_engine_bytes, args.host_loading_bytes), mtp=mtp,
        allocated_context_tokens=args.allocated_context, page_size_tokens=args.page_size,
        cache_alignment_bytes=args.cache_alignment, reclaims_window=args.reclaims_window,
    )
    return replace(report, assumptions=[*report.assumptions,
                   "Artifact revision and full payload digests are unverified: this is an offline metadata-only estimate."])


def _print_fit(report: FitReport) -> None:
    print(f"Decision: {report.decision.value.replace('_', ' ')} ({report.calibration})")
    print("All amounts are bytes; required = peak + reserved margin.")
    print(f"{'Device':<14} {'Budget':>14} {'Persistent':>14} {'Peak':>14} {'Reserve':>14} {'Remaining':>14}  Decision")
    for device, result in report.devices.items():
        values = [str(value) if value is not None else "unknown" for value in (
            result.budget_bytes, result.persistent_bytes, result.peak_bytes,
            result.reserved_margin_bytes, result.remaining_bytes,
        )]
        print(f"{device:<14} " + " ".join(f"{value:>14}" for value in values) + f"  {result.decision.value.replace('_', ' ')}")
    for reason in report.reasons:
        print(f"Reason: {reason}")
    for assumption in report.assumptions:
        print(f"Assumption: {assumption}")


def _speed_arguments(parser: argparse.ArgumentParser) -> None:
    _managed_arguments(parser)
    parser.add_argument("--base-url", help="Runtime endpoint, e.g. http://example.com; otherwise MODELLAB_OPENAI_BASE_URL.")
    parser.add_argument("--api-key", help="Runtime key; otherwise MODELLAB_OPENAI_API_KEY. Never persisted.")
    parser.add_argument("--model", required=True, help="Runtime alias for openai, local model path for managed engines; never persisted.")
    parser.add_argument("--engine-style", choices=("openai", "llamacpp"), default="openai",
                        help="llamacpp explicitly disables prompt caching; all speed samples use distinct prompts.")
    parser.add_argument("--model-context-limit", required=True, type=_bytes, help="Caller-asserted total input + output limit.")
    parser.add_argument("--contexts", nargs="+", type=_bytes, default=list(DEFAULT_CONTEXTS), help="Input-token targets.")
    parser.add_argument("--output-tokens", type=_bytes, default=128)
    parser.add_argument("--warmups", type=_bytes, default=1)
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
                         repeats=args.repeats, seed=args.seed, stream=not args.non_streaming)
    capabilities = replace(DEFAULT_CAPABILITIES, usage_counts=Support.SUPPORTED if args.stream_usage else Support.UNKNOWN)
    artifacts = _artifacts(args)
    profile = load_profile(args.profile) if args.profile is not None else None
    managed = _managed_adapter(args, config, profile=profile)
    with (managed if managed is not None else SpeedEndpoint(
            args.base_url, args.api_key, capabilities=capabilities, seed=config.seed,
            timeout_seconds=args.timeout, max_request_bytes=8 * 1024 * 1024, engine_style=args.engine_style)) as adapter:
        run = run_speed(adapter, managed.model_id if managed is not None else args.model, config,
                        tokenizer=adapter.tokenize, runs_directory=args.runs_dir, artifacts=artifacts,
                        retry_of=args.retry_of, profile=profile)
    _print_v100_preflight(run.v100_preflight)
    print(f"{run.id}: {run.status}; {len(run.results)} cells; runs directory contains manifest.json and results.json")
    print(f"Prompt cache policy: {prompt_cache_policy(adapter)}.")
    for cell in run.results:
        print(f"{cell.case_group_id}: {cell.status.value}; samples={cell.sample_count}; reason={cell.reason_code or 'none'}")
    return 0 if run.status == "complete" else 3


def _suite_arguments(parser: argparse.ArgumentParser) -> None:
    _managed_arguments(parser)
    parser.add_argument("--base-url", help="Runtime endpoint. Private cases require a permitted literal IP URL or a managed engine.")
    parser.add_argument("--api-key", help="Runtime key. Synthetic runs can also use MODELLAB_OPENAI_API_KEY.")
    parser.add_argument("--model", required=True, help="Runtime alias for openai, local model path for managed engines; never persisted.")
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument("--cases", type=Path, help="Synthetic JSON cases inside this workspace. Defaults to the built-in suite.")
    cases.add_argument("--private-cases", type=Path, help="Private JSON cases outside this workspace. Requires --scratch-dir.")
    parser.add_argument("--scratch-dir", type=Path, help="Scratch directory outside this workspace for private cases.")
    parser.add_argument("--private-endpoint-network", action="append", default=[], metavar="CIDR",
                        help="Allow a literal IP endpoint in this private or loopback CIDR. Repeat to add networks.")
    parser.add_argument("--min-count", type=_bytes, default=DEFAULT_MIN_COUNT,
                        help="Minimum evaluated cases for publishing a private aggregate (default: 5).")
    parser.add_argument("--output-tokens", type=_bytes, default=256)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--runs-dir", type=Path, help="Aggregate results directory inside this workspace.")
    parser.epilog = "No tools are executed. Only suite aggregates are saved; no prompts, responses or case identifiers."


def _suite(args: argparse.Namespace) -> int:
    private = args.private_cases is not None
    if private != (args.scratch_dir is not None):
        raise ValueError("private cases and scratch directory must be supplied together")
    if args.private_endpoint_network and not private:
        raise ValueError("private endpoint networks require private cases")
    policy = (private_endpoint_policy(args.base_url, args.private_endpoint_network, managed=args.engine != "openai")
              if private else nullcontext())
    with policy:
        artifacts = _artifacts(args)
        profile = load_profile(args.profile) if args.profile is not None else None
        managed = _managed_adapter(args, profile=profile)
        key = "" if private and args.api_key is None else args.api_key
        with (managed if managed is not None else OpenAIAdapter(args.base_url, key, timeout_seconds=args.timeout)) as adapter:
            run = run_suite(adapter, managed.model_id if managed is not None else args.model, args.suite, cases_path=args.cases,
                            private_cases=args.private_cases, scratch_dir=args.scratch_dir, private_base_url=args.base_url,
                            min_count=args.min_count, runs_directory=args.runs_dir, output_tokens=args.output_tokens,
                            artifacts=artifacts, retry_of=args.retry_of, profile=profile)
    _print_v100_preflight(run.v100_preflight)
    if run.result is None or not run.result.metrics:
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
    parser.add_argument("--engine", choices=("openai", "llamacpp", "ik_llamacpp", "strata", "onecat_vllm"), default="openai",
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
        raise ValueError("fork options require a V100 fork engine")
    if args.engine != "onecat_vllm" and any(value is not None for value in (
            args.gpu_memory_utilization, args.tensor_parallel_size, args.kv_cache_dtype, args.tool_call_parser)):
        raise ValueError("serve options require onecat_vllm")
    if args.engine == "openai":
        if (any(value is not None for value in (args.binary, args.server_context, args.n_gpu_layers, args.tensor_split,
                                               args.kv_type, args.kv_value_type, args.flash_attn))
                or args.expert_offload != "none" or args.speculative_tokens != 4
                or args.ready_timeout != 120 or args.probe_timeout != 5):
            raise ValueError("managed options require a managed engine")
        return None
    if args.binary is None or args.base_url is not None or args.api_key not in (None, ""):
        raise ValueError("managed engines require binary and local model paths, without endpoint credentials")
    needed = max((value + config.output_tokens for value in config.contexts
                  if value + config.output_tokens <= config.model_context_limit), default=1) if config else args.output_tokens
    context = args.server_context if args.server_context is not None else needed if config else max(4096, needed)
    if context < needed:
        raise ValueError("server context must cover requested input and output")
    settings = ServerSettings(context_size=context, n_gpu_layers=args.n_gpu_layers, tensor_split=tuple(args.tensor_split or ()),
                              expert_offload=args.expert_offload, key_cache_type=args.kv_type,
                              value_cache_type=args.kv_value_type, flash_attention=args.flash_attn,
                              speculative_tokens=args.speculative_tokens, seed=config.seed if config else 0)
    extras = {}
    if fork:
        if args.fork_config is None:
            raise ValueError("V100 forks require pinned fork configuration")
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


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch offline fit and synthetic endpoint speed runs."""
    parser = argparse.ArgumentParser(
        prog="modellab", description="A test bench for local language models."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("scout", "Discover models, quantizations, and engine forks."),
        ("fit", "Estimate model VRAM and host RAM requirements."),
        ("run", "Measure speed and evaluate task suites."),
        ("report", "Write run reports and a results table."),
    ):
        command = commands.add_parser(name, help=description, description=description)
        if name == "fit":
            _fit_arguments(command)
        elif name == "run":
            suites = command.add_subparsers(dest="suite", required=True)
            speed = suites.add_parser("speed", help="Run a synthetic speed matrix against an explicit endpoint.")
            _speed_arguments(speed)
            for name in ("tools", "reasoning"):
                _suite_arguments(suites.add_parser(name, help=f"Evaluate the {name} suite and save aggregates only."))
    args = parser.parse_args(argv)
    if args.command == "run":
        try:
            return _speed(args) if args.suite == "speed" else _suite(args)
        except KeyboardInterrupt:
            print("Run interrupted.")
            return 3
        except ServerError as error:
            parser.error(str(error))
        except (OSError, ValueError):
            parser.error("invalid run settings, cases or unavailable results directory; no private data logged")
    if args.command == "fit":
        try:
            report = _fit(args)
        except (OSError, ValidationError) as error:
            parser.error(str(error))
        if args.json:
            print(report.to_json())
        else:
            _print_fit(report)
        return {Decision.FITS: 0, Decision.DOES_NOT_FIT: 1, Decision.INCOMPLETE: 3}[report.decision]
    parser.error(f"{args.command} is not implemented yet; see docs/DESIGN.md")
