"""Pure, conditional memory fit from explicit placement and engine allowances.

No engine capabilities or measured overhead are inferred. None means unknown;
zero is an explicit caller assertion. All allowances remain uncalibrated. Peak
memory conservatively adds workspace and loading transients to resident memory.
"""

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from fnmatch import fnmatchcase
import json
from math import prod
import re

from modellab.domain import CacheType, HardwareProfile, Model, Quantization, Tensor, TensorStorage, ValidationError
from modellab.fit import MAX_BYTES, UnsupportedCacheError, account_kv, account_weights, tensor_weight


STORAGE_ASSUMPTION = "engine_mmap_storage_assumed"
STORAGE_EXPLANATION = "Storage totals cover tensor bytes on disk. The host page-cache allowance is uncalibrated."


class Decision(StrEnum):
    FITS = "fits"
    DOES_NOT_FIT = "does_not_fit"
    INCOMPLETE = "incomplete"


@dataclass(frozen=True)
class PlacementPlan:
    policy: str = "single_gpu"
    default_device: str | None = None
    layer_devices: dict[int, str] = field(default_factory=dict)
    offload_experts: str = "none"  # none, all, or inclusive zero-based N-M.
    share_tied: bool = False
    storage_shards: tuple[str, ...] = ()
    storage_patterns: tuple[str, ...] = ()
    storage_roles: tuple[str, ...] = ()

    @property
    def uses_storage(self) -> bool:
        return bool(self.storage_shards or self.storage_patterns or self.storage_roles)


@dataclass(frozen=True)
class DeviceAllowance:
    workspace_bytes: int | None = None
    allocator_bytes: int | None = None
    staging_bytes: int | None = None  # Required only on GPUs feeding offloaded experts.
    loading_bytes: int | None = 0


@dataclass(frozen=True)
class HostAllowance:
    pinned_staging_bytes: int | None = None  # Not needed without expert offload.
    engine_state_bytes: int | None = None
    loading_bytes: int | None = 0
    page_cache_bytes: int | None = 0


@dataclass(frozen=True)
class MTPSettings:
    enabled: bool = False
    speculative_tokens: int = 0
    device: str | None = None
    head_tensor_names: tuple[str, ...] = ()  # Supplements tensors with role mtp/mtp_head.
    head_weight_bytes: int | None = None  # Fallback only when absent from inventory.
    head_kv_bytes_per_sequence: int | None = None  # All head caches at this context.
    draft_bytes_per_token: int | None = None  # Per speculative token and sequence.
    unload_heads_when_disabled: bool = False  # Explicit assertion of engine behavior.


@dataclass(frozen=True)
class TensorAssignment:
    name: str
    device: str
    layer_index: int | None
    resident_bytes: int
    shared_with: str | None
    unloaded: bool
    storage_bytes: int = 0


@dataclass(frozen=True)
class DeviceFit:
    budget_bytes: int | None  # Storage has no configured budget.
    reserved_margin_bytes: int | None
    components_bytes: dict[str, int | None]
    persistent_bytes: int | None
    peak_bytes: int | None
    required_bytes: int | None  # Peak plus reserved margin, counted exactly once.
    remaining_bytes: int | None
    decision: Decision | None
    reasons: list[str]


@dataclass(frozen=True)
class FitReport:
    model_id: str | None
    profile_id: str
    context_tokens: int
    kv_context_tokens: int
    concurrency: int
    devices: dict[str, DeviceFit]  # GPU/host budgets and optional storage usage.
    assignments: tuple[TensorAssignment, ...]
    layer_devices: dict[int, str]
    mtp: MTPSettings
    decision: Decision
    assumptions: list[str]
    reasons: list[str]
    calibration: str = "uncalibrated"
    schema_version: int = 1
    gguf_tensor_bytes_by_shard: dict[str, int] | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, indent=2, allow_nan=False)


def _integer(value: int | None, name: str, *, minimum: int = 0) -> None:
    if value is not None and (type(value) is not int or not minimum <= value <= MAX_BYTES):
        raise ValidationError(f"{name}: expected an integer in [{minimum}, {MAX_BYTES}] or null")


def _sum(*values: int) -> int:
    result = sum(values)
    if result > MAX_BYTES:
        raise ValidationError("fit byte/token count overflow")
    return result


def _scale(value: int | None, factor: int) -> int | None:
    if value is None:
        return None
    if value and factor > MAX_BYTES // value:
        raise ValidationError("fit byte count overflow")
    return value * factor


def layer_range(text: str, indices: set[int]) -> set[int]:
    """Parse one inclusive layer range; never silently ignore nonexistent layers."""
    if not isinstance(text, str) or re.fullmatch(r"\d+(?:-\d+)?", text) is None:
        raise ValidationError("layer range must be N or inclusive N-M")
    parts = text.split("-")
    try:
        start, end = int(parts[0]), int(parts[-1])
    except ValueError as error:
        raise ValidationError("layer range indices are too large") from error
    if start > end or end - start + 1 > len(indices):
        raise ValidationError("layer range is reversed or references absent layers")
    selected = set(range(start, end + 1))
    if not selected <= indices:
        raise ValidationError("layer range references absent layers")
    return selected


def _tensor_layer(name: str) -> int | None:
    match = re.match(r"(?:blk\.|model\.layers\.)(\d+)\.", name)
    return int(match[1]) if match else None


def storage_weights(plan: PlacementPlan, tensors: list[Tensor], storage: list[TensorStorage]) -> dict[str, int]:
    """Select physical tensor bytes by shard ID, case-sensitive glob, or exact role."""
    for selectors in (plan.storage_shards, plan.storage_patterns, plan.storage_roles):
        if not isinstance(selectors, tuple) or any(not isinstance(item, str) or not item for item in selectors):
            raise ValidationError("storage selectors must be tuples of nonempty strings")
    if not plan.uses_storage:
        return {}
    formats = {entry.tensor_name: entry for entry in storage}
    shard_ids = set(plan.storage_shards)
    if shard_ids - {entry.shard_id for entry in storage}:
        raise ValidationError("storage placement references an unknown shard ID")
    roles = set(plan.storage_roles)
    selected = {}
    for tensor in tensors:
        entry = formats.get(tensor.name)
        if entry is None:
            raise ValidationError("missing storage entry in tensor inventory")
        if (entry.shard_id in shard_ids or tensor.role in roles
                or any(fnmatchcase(tensor.name, pattern) for pattern in plan.storage_patterns)):
            # Runtime tied sharing does not change the bytes in the file.
            selected[tensor.name] = tensor_weight(tensor, entry).bytes.stored_bytes
    return selected


def _storage_result(weights: dict[str, int]) -> DeviceFit:
    return DeviceFit(None, None, {"weights_bytes": _sum(*weights.values())}, None, None, None, None, None, [])


def _gpu_ids(profile: HardwareProfile) -> set[str]:
    ids = {gpu.id for gpu in profile.gpus}
    if ids & {"host", "storage"}:
        raise ValidationError("GPU IDs 'host' and 'storage' are reserved placement targets")
    return ids


def _device_result(budget: int, margin: int, components: dict[str, int | None],
                   reasons: list[str]) -> DeviceFit:
    _integer(budget, "budget_bytes")
    _integer(margin, "reserved_margin_bytes")
    missing = [f"unknown allowance/component: {name}" for name, value in components.items() if value is None]
    reasons = list(dict.fromkeys([*reasons, *missing]))
    if reasons:
        return DeviceFit(budget, margin, components, None, None, None, None, Decision.INCOMPLETE, reasons)
    known = {name: value for name, value in components.items() if value is not None}
    peak = _sum(*known.values())
    persistent = _sum(*(value for name, value in known.items() if name not in ("workspace_bytes", "loading_bytes")))
    required = _sum(peak, margin)
    remaining = budget - required
    return DeviceFit(budget, margin, components, persistent, peak, required, remaining,
                     Decision.FITS if remaining >= 0 else Decision.DOES_NOT_FIT, [])


def _overall(devices: dict[str, DeviceFit]) -> Decision:
    if any(item.decision == Decision.INCOMPLETE for item in devices.values()):
        return Decision.INCOMPLETE
    if any(item.decision == Decision.DOES_NOT_FIT for item in devices.values()):
        return Decision.DOES_NOT_FIT
    return Decision.FITS


def incomplete_fit(profile: HardwareProfile, *, context_tokens: int, concurrency: int,
                   mtp: MTPSettings, reason: str,
                   gguf_tensor_bytes_by_shard: dict[str, int] | None = None,
                   mapped_weights: dict[str, int] | None = None, page_cache_bytes: int | None = 0) -> FitReport:
    """An unresolved metadata reader must not turn into a plausible zero estimate."""
    profile.__post_init__()
    _gpu_ids(profile)
    if context_tokens is None or concurrency is None:
        raise ValidationError("context_tokens and concurrency are required")
    _integer(context_tokens, "context_tokens")
    _integer(concurrency, "concurrency", minimum=1)
    _integer(page_cache_bytes, "page_cache_bytes")
    devices = {gpu.id: _device_result(gpu.usable_vram_bytes, gpu.reserved_margin_bytes,
                                     {"weights_bytes": None, "kv_bytes": None}, [reason]) for gpu in profile.gpus}
    devices["host"] = _device_result(profile.host_ram_budget_bytes, 0,
                                     {"engine_state_bytes": None, "page_cache_bytes": page_cache_bytes}, [reason])
    assumptions = ["Model metadata is unresolved; no complete memory total is available."]
    if gguf_tensor_bytes_by_shard is not None:
        assumptions.append("GGUF stored tensor bytes exclude padding and do not determine runtime placement or KV/state.")
    assignments = ()
    if mapped_weights is not None:
        devices["storage"] = _storage_result(mapped_weights)
        assumptions.extend((STORAGE_ASSUMPTION, STORAGE_EXPLANATION))
        assignments = tuple(TensorAssignment(name, "storage", None, 0, None, False, size)
                            for name, size in sorted(mapped_weights.items()))
    return FitReport(None, profile.id, context_tokens, context_tokens, concurrency, devices, assignments, {}, mtp,
                     Decision.INCOMPLETE, assumptions, [reason], gguf_tensor_bytes_by_shard=gguf_tensor_bytes_by_shard)


def estimate_fit(model: Model, quantization: Quantization, profile: HardwareProfile, *,
                 context_tokens: int, concurrency: int = 1,
                 key_cache_type: CacheType | str = CacheType.F16,
                 value_cache_type: CacheType | str = CacheType.F16,
                 plan: PlacementPlan | None = None,
                 device_allowances: dict[str, DeviceAllowance] | None = None,
                 host_allowance: HostAllowance | None = None, mtp: MTPSettings | None = None,
                 allocated_context_tokens: int | None = None, page_size_tokens: int = 1,
                 cache_alignment_bytes: int = 1, reclaims_window: bool = False) -> FitReport:
    """Place every tensor once and decide fit per physical budget, never pooled.

    Tensor layer membership uses GGUF blk.N.* or config model.layers.N.* names;
    other tensors are global and go to default_device. Explicit per_layer maps
    must cover all layers. Only routed expert weights offload, never routers or
    shared experts; their layer KV remains on the layer's assigned device.
    Storage selectors override weight placement only. The caller asserts that
    selected tensors stay on disk, with host page cache budgeted separately.

    MTP inventory weights take precedence over a supplied fallback. Head KV is a
    caller-supplied all-head byte amount per sequence at this context; draft bytes
    scale by speculative tokens and concurrency. Base KV reserves speculative
    slots too. Disabled MTP retains head weights unless the engine unload flag is
    asserted, and shared storage still used by a base tensor stays resident.
    """
    model.__post_init__()
    quantization.__post_init__()
    profile.__post_init__()
    if quantization.model_id != model.id:
        raise ValidationError("quantization model_id does not match model")
    if context_tokens is None or concurrency is None:
        raise ValidationError("context_tokens and concurrency are required")
    _integer(context_tokens, "context_tokens")
    _integer(concurrency, "concurrency", minimum=1)
    plan, mtp = plan or PlacementPlan(), mtp or MTPSettings()
    host_allowance = host_allowance or HostAllowance()
    allowances = dict(device_allowances or {})
    gpu_ids = _gpu_ids(profile)
    destinations = gpu_ids | {"host"}
    default = plan.default_device if plan.default_device is not None else profile.gpus[0].id
    if default not in gpu_ids:
        raise ValidationError("default_device must identify a GPU in the profile")
    if allowances.keys() - gpu_ids:
        raise ValidationError("device allowances reference an unknown GPU")
    for allowance in [*allowances.values(), host_allowance]:
        for name, value in asdict(allowance).items():
            _integer(value, name)
    for name in ("enabled", "unload_heads_when_disabled"):
        if type(getattr(mtp, name)) is not bool:
            raise ValidationError(f"MTP {name}: expected a boolean")
    if mtp.speculative_tokens is None:
        raise ValidationError("speculative_tokens is required")
    _integer(mtp.speculative_tokens, "speculative_tokens", minimum=1 if mtp.enabled else 0)
    for name in ("head_weight_bytes", "head_kv_bytes_per_sequence", "draft_bytes_per_token"):
        _integer(getattr(mtp, name), name)
    mtp_device = mtp.device if mtp.device is not None else default
    if mtp_device not in destinations:
        raise ValidationError("MTP device is absent from profile")
    indices = {layer.index for layer in model.layers}
    if plan.policy == "single_gpu":
        if plan.layer_devices:
            raise ValidationError("single_gpu policy cannot include a layer split")
        layer_devices = {index: default for index in indices}
    elif plan.policy == "per_layer":
        if any(type(index) is not int for index in plan.layer_devices) or set(plan.layer_devices) != indices:
            raise ValidationError("per_layer placement must cover every model layer exactly once")
        layer_devices = dict(plan.layer_devices)
        if any(device not in destinations for device in layer_devices.values()):
            raise ValidationError("layer placement references an unknown device")
    else:
        raise ValidationError("placement policy must be single_gpu or per_layer")
    if plan.offload_experts == "all":
        offloaded_layers = indices
    elif plan.offload_experts == "none":
        offloaded_layers = set()
    else:
        offloaded_layers = layer_range(plan.offload_experts, indices)
    weights = account_weights(model.tensors, quantization.tensors, share_tied=plan.share_tied)
    mapped = storage_weights(plan, model.tensors, quantization.tensors)
    tensors = {tensor.name: tensor for tensor in model.tensors}
    if len(set(mtp.head_tensor_names)) != len(mtp.head_tensor_names) or set(mtp.head_tensor_names) - tensors.keys():
        raise ValidationError("MTP head tensor names must be unique inventory entries")
    heads = {tensor.name for tensor in model.tensors if tensor.role in ("mtp", "mtp_head")} | set(mtp.head_tensor_names)
    placement: dict[str, str] = {}
    tensor_layers: dict[str, int | None] = {}
    staging_devices: set[str] = set()
    for tensor in model.tensors:
        index = _tensor_layer(tensor.name)
        if tensor.name not in heads and index is not None and index not in indices:
            raise ValidationError(f"tensor {tensor.name} references an absent layer")
        tensor_layers[tensor.name] = index
        device = layer_devices[index] if index in layer_devices else default
        if tensor.name in mapped:
            device = "storage"
        elif tensor.name in heads:
            device = mtp_device
        elif tensor.role == "expert":
            if index is None:
                raise ValidationError("expert tensor needs a blk.N.* or model.layers.N.* layer name")
            if index in offloaded_layers:
                if device != "host":
                    staging_devices.add(device)
                device = "host"
        placement[tensor.name] = device
    for weight in weights.tensors:
        if weight.shared_with is not None and placement[weight.tensor_name] != placement[weight.shared_with]:
            raise ValidationError("tied storage cannot be shared across different devices")
    components: dict[str, dict[str, int | None]] = {
        device: {"weights_bytes": 0, "mtp_inventory_weights_bytes": 0, "mtp_extra_weights_bytes": 0,
                 "kv_bytes": 0, "mtp_head_kv_bytes": 0, "mtp_draft_bytes": 0}
        for device in sorted(destinations)
    }
    reasons: dict[str, list[str]] = {device: [] for device in destinations}
    active = set(layer_devices.values()) | (set(placement.values()) & destinations)
    if not model.tensors:
        reasons[default].append("missing tensor inventory")
    elif sum(prod(tensor.shape) for tensor in model.tensors) < model.total_parameters:
        reasons[default].append("tensor inventory accounts for fewer parameters than declared")
    assignments: list[TensorAssignment] = []
    base_owners = {weight.shared_with or weight.tensor_name for weight in weights.tensors if weight.tensor_name not in heads}
    for weight in weights.tensors:
        name, device = weight.tensor_name, placement[weight.tensor_name]
        owner = weight.shared_with or name
        unloaded = name in heads and not mtp.enabled and mtp.unload_heads_when_disabled and owner not in base_owners
        if device == "storage":
            assignments.append(TensorAssignment(name, device, tensor_layers[name], 0, weight.shared_with, unloaded, mapped[name]))
            continue
        resident = 0 if unloaded else weight.bytes.allocated_bytes
        component = "mtp_inventory_weights_bytes" if name in heads else "weights_bytes"
        previous = components[device][component]
        assert previous is not None
        components[device][component] = _sum(previous, resident)
        assignments.append(TensorAssignment(name, device, tensor_layers[name], resident, weight.shared_with, unloaded))
    head_weights_expected = bool(heads) or model.mtp_head_count > 0 or mtp.enabled or mtp.head_weight_bytes is not None
    if head_weights_expected:
        active.add(mtp_device)
        if not heads and (mtp.enabled or not mtp.unload_heads_when_disabled):
            components[mtp_device]["mtp_extra_weights_bytes"] = mtp.head_weight_bytes
    kv_context = _sum(context_tokens, mtp.speculative_tokens if mtp.enabled else 0)
    # Validate context/page/type settings even for an empty or unsupported layer map.
    account_kv([], requested_context_tokens=kv_context, allocated_context_tokens=allocated_context_tokens,
               concurrency=concurrency, key_cache_type=key_cache_type, value_cache_type=value_cache_type,
               page_size_tokens=page_size_tokens, alignment_bytes=cache_alignment_bytes, reclaims_window=reclaims_window)
    if not model.layers:
        reasons[default].append("missing layer inventory")
    kv_assumptions: list[str] = []
    for layer in model.layers:
        device = layer_devices[layer.index]
        try:
            kv = account_kv([layer], requested_context_tokens=kv_context, allocated_context_tokens=allocated_context_tokens,
                            concurrency=concurrency, key_cache_type=key_cache_type, value_cache_type=value_cache_type,
                            page_size_tokens=page_size_tokens, alignment_bytes=cache_alignment_bytes, reclaims_window=reclaims_window)
            kv_assumptions = kv.assumptions
            amount = kv.total_bytes
            reasons[device].extend(kv.reasons)
        except UnsupportedCacheError as error:
            amount = None
            reasons[device].append(str(error))
        previous = components[device]["kv_bytes"]
        components[device]["kv_bytes"] = None if previous is None or amount is None else _sum(previous, amount)
    if mtp.enabled:
        components[mtp_device]["mtp_head_kv_bytes"] = _scale(mtp.head_kv_bytes_per_sequence, concurrency)
        components[mtp_device]["mtp_draft_bytes"] = _scale(_scale(mtp.draft_bytes_per_token, mtp.speculative_tokens), concurrency)
    for gpu in profile.gpus:
        allowance = allowances.get(gpu.id, DeviceAllowance())
        used = gpu.id in active
        components[gpu.id].update(
            workspace_bytes=allowance.workspace_bytes if used else 0,
            allocator_bytes=allowance.allocator_bytes if used else 0,
            staging_bytes=allowance.staging_bytes if gpu.id in staging_devices else (allowance.staging_bytes or 0),
            loading_bytes=allowance.loading_bytes if used else 0,
        )
    components["host"].update(
        pinned_staging_bytes=host_allowance.pinned_staging_bytes if staging_devices else (host_allowance.pinned_staging_bytes or 0),
        engine_state_bytes=host_allowance.engine_state_bytes, loading_bytes=host_allowance.loading_bytes,
        page_cache_bytes=host_allowance.page_cache_bytes,
    )
    if model.context_limit_tokens == 0 or max(kv_context, allocated_context_tokens or 0) > model.context_limit_tokens:
        for device in active | {"host"}:
            reasons[device].append("context limit is unknown or exceeded; fit is unvalidated")
    devices = {gpu.id: _device_result(gpu.usable_vram_bytes, gpu.reserved_margin_bytes,
                                     components[gpu.id], reasons[gpu.id]) for gpu in profile.gpus}
    devices["host"] = _device_result(profile.host_ram_budget_bytes, 0, components["host"], reasons["host"])
    assumptions = [
        f"Placement policy is {plan.policy}; global tensors use {default}; explicit policy overrides the profile's placement suggestion.",
        f"Expert offload selection is {plan.offload_experts}; engine tied sharing is {plan.share_tied}.",
        "Layer membership uses blk.N.* or model.layers.N.* names; other tensor names are global unless declared MTP heads.",
        "Only routed expert weights offload; KV follows its layer device. No GPU budgets are pooled.",
        "Engine support for placement, offload, cache types, MTP and tied sharing is assumed, not probed.",
        "All engine allowances are uncalibrated; explicit zero asserts no extra allocation. Unknown amounts prevent a pass.",
        "Weight allocations include per-tensor alignment; reserved margins are added once to peak usage.",
        "Peak conservatively adds workspace and loading transients to persistent allocations; loading_bytes must cover retained copies or conversion peaks.",
        "Host expert weights are fully resident, not treated as free mmap backing; pinned and GPU staging buffers are additional.",
        "MTP inventory weights override a supplied fallback. Off retains heads unless engine unloading is explicitly asserted; base-used tied storage stays resident.",
        "Enabled MTP reserves speculative slots in base KV. Head-KV bytes are all-head totals per sequence at this context; draft bytes scale per speculative token and sequence.",
        *(f"KV calculation: {assumption}" for assumption in kv_assumptions),
    ]
    report_reasons = [f"{device}: {reason}" for device, result in devices.items() for reason in result.reasons]
    decision = _overall(devices)
    if plan.uses_storage:
        devices["storage"] = _storage_result(mapped)
        assumptions.extend((STORAGE_ASSUMPTION, STORAGE_EXPLANATION))
    return FitReport(model.id, profile.id, context_tokens, kv_context, concurrency, devices, tuple(assignments),
                     layer_devices, mtp, decision, assumptions, report_reasons)
