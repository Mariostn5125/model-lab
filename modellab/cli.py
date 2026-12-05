"""Standard-library command-line entry point."""

import argparse
from collections.abc import Sequence
from dataclasses import replace

from modellab.config import load_profile
from modellab.domain import ValidationError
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


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch offline fit; other subcommands remain explicit stubs."""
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
    args = parser.parse_args(argv)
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
