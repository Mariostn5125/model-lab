"""Version 1 domain contracts; all counts, byte sizes and times are nonnegative.

IDs are caller-supplied stable references, never generated during serialization.
Required nullable fields must still be present in serialized records. Unknown
fields are rejected so a misspelling cannot silently change an experiment.
"""

from dataclasses import asdict, dataclass, fields
from enum import StrEnum
from functools import cache
import json
import math
from types import UnionType
from typing import Self, get_args, get_origin, get_type_hints


SCHEMA_VERSION = 1
MAX_RECORD_JSON_SIZE = 64 * 1024**2  # Characters for text inputs, bytes for binary inputs.


class ValidationError(ValueError):
    """A record does not satisfy its versioned contract."""


@cache
def _hints(cls: type) -> dict[str, object]:
    return get_type_hints(cls)


def _value(value: object, expected: object, path: str, *, decode: bool) -> object:
    """Validate typed fields, optionally constructing nested records from JSON."""
    origin = get_origin(expected)
    args = get_args(expected)
    if origin is UnionType:
        if value is None and type(None) in args:
            return None
        choices = [item for item in args if item is not type(None)]
        if len(choices) == 1:
            return _value(value, choices[0], path, decode=decode)
        # Numeric unions preserve integers, particularly byte and ns values.
        for choice in choices:
            if type(value) is choice:
                return _value(value, choice, path, decode=decode)
        raise ValidationError(f"{path}: unexpected value type")
    if origin is list:
        if not isinstance(value, list):
            raise ValidationError(f"{path}: expected an array")
        return [
            _value(item, args[0], f"{path}[{index}]", decode=decode)
            for index, item in enumerate(value)
        ]
    if origin is dict:
        if not isinstance(value, dict):
            raise ValidationError(f"{path}: expected an object")
        return {
            _value(key, args[0], f"{path}.key", decode=decode):
            _value(item, args[1], f"{path}.{key}", decode=decode)
            for key, item in value.items()
        }
    if isinstance(expected, type) and issubclass(expected, Data):
        if isinstance(value, expected):
            value.__post_init__()
            return value
        if decode:
            return expected.from_dict(value, _path=path)
        raise ValidationError(f"{path}: expected {expected.__name__}")
    if isinstance(expected, type) and issubclass(expected, StrEnum):
        if isinstance(value, expected):
            return value
        if decode and type(value) is str:
            try:
                return expected(value)
            except ValueError:
                pass
        raise ValidationError(f"{path}: expected one of {', '.join(expected)}")
    if expected is int:
        if type(value) is not int or value < 0:
            raise ValidationError(f"{path}: expected a nonnegative integer")
    elif expected is float:
        if type(value) not in (int, float):
            raise ValidationError(f"{path}: expected a finite number")
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            raise ValidationError(f"{path}: expected a finite number")
    elif expected is str:
        if not isinstance(value, str) or not value.strip():
            raise ValidationError(f"{path}: expected a nonempty string")
    elif expected is bool:
        if type(value) is not bool:
            raise ValidationError(f"{path}: expected a boolean")
    else:
        raise TypeError(f"Unsupported field annotation: {expected}")
    return value


def _object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValidationError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _constant(value: str) -> object:
    raise ValidationError(f"non-finite JSON number: {value}")


def _unique(values: list[object], path: str) -> None:
    if len(set(values)) != len(values):
        raise ValidationError(f"{path}: duplicate identifiers")


@dataclass(frozen=True, kw_only=True)
class Data:
    """Shared strict conversion for records and their nested value objects."""

    def __post_init__(self) -> None:
        for name, expected in _hints(type(self)).items():
            _value(getattr(self, name), expected, f"{type(self).__name__}.{name}", decode=False)

    @classmethod
    def from_dict(cls, data: object, *, _path: str | None = None) -> Self:
        path = _path or cls.__name__
        if not isinstance(data, dict):
            raise ValidationError(f"{path}: expected an object")
        names = {field.name for field in fields(cls)}
        missing = names - data.keys()
        extra = data.keys() - names
        if missing:
            raise ValidationError(f"{path}: missing fields: {', '.join(sorted(missing))}")
        if extra:
            raise ValidationError(f"{path}: unknown fields: {', '.join(sorted(map(str, extra)))}")
        return cls(**{
            name: _value(data[name], expected, f"{path}.{name}", decode=True)
            for name, expected in _hints(cls).items()
        })

    def to_dict(self) -> dict[str, object]:
        # Revalidate mutable containers even though the dataclass is frozen.
        self.__post_init__()
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2, allow_nan=False)

    @classmethod
    def from_json(cls, text: str | bytes | bytearray) -> Self:
        if not isinstance(text, (str, bytes, bytearray)):
            raise ValidationError(f"{cls.__name__}: expected JSON text or bytes")
        if len(text) > MAX_RECORD_JSON_SIZE:
            raise ValidationError(f"{cls.__name__}: JSON exceeds size limit")
        try:
            data = json.loads(text, object_pairs_hook=_object, parse_constant=_constant)
        except json.JSONDecodeError as error:
            raise ValidationError(f"{cls.__name__}: invalid JSON: {error.msg}") from error
        except ValidationError:
            raise
        except (ValueError, RecursionError):
            raise ValidationError(f"{cls.__name__}: invalid JSON encoding, number or nesting") from None
        return cls.from_dict(data)


@dataclass(frozen=True, kw_only=True)
class Record(Data):
    schema_version: int
    id: str

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.schema_version != SCHEMA_VERSION:
            raise ValidationError(f"{type(self).__name__}.schema_version: unsupported schema version; expected 1")


class LayerKind(StrEnum):
    FULL_ATTENTION = "full_attention"
    SLIDING_ATTENTION = "sliding_attention"
    LATENT_ATTENTION = "latent_attention"
    RECURRENT = "recurrent"


class CacheType(StrEnum):
    F16 = "f16"
    Q8_0 = "q8_0"
    Q4_0 = "q4_0"


class EngineFamily(StrEnum):
    LLAMA_CPP = "llama.cpp"
    IK_LLAMA_CPP = "ik_llama.cpp"
    STRATA = "strata"
    VLLM = "vllm"
    OPENAI_COMPATIBLE = "openai_compatible"


class RunStatus(StrEnum):
    PLANNED = "planned"
    RUNNING = "running"
    COMPLETE = "complete"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ResultStatus(StrEnum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    FAILED = "failed"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True, kw_only=True)
class Tensor(Data):
    name: str
    shape: list[int]
    role: str
    tied_to: str | None

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.shape or any(size == 0 for size in self.shape):
            raise ValidationError("Tensor.shape: dimensions must be positive")


@dataclass(frozen=True, kw_only=True)
class Layer(Data):
    index: int
    kind: LayerKind
    kv_heads: int | None
    key_dimension: int | None
    value_dimension: int | None
    sliding_window_tokens: int | None
    latent_dimension: int | None
    recurrent_state_bytes: int | None
    expert_count: int
    active_experts: int

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.active_experts > self.expert_count:
            raise ValidationError("Layer.active_experts: exceeds expert_count")


@dataclass(frozen=True, kw_only=True)
class Model(Record):
    architecture: str
    revision: str
    metadata_digest: str
    tensors: list[Tensor]
    total_parameters: int
    active_parameters: int
    layers: list[Layer]
    context_limit_tokens: int
    mtp_head_count: int

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.active_parameters > self.total_parameters:
            raise ValidationError("Model.active_parameters: exceeds total_parameters")
        _unique([tensor.name for tensor in self.tensors], "Model.tensors")
        _unique([layer.index for layer in self.layers], "Model.layers")
        names = {tensor.name for tensor in self.tensors}
        for tensor in self.tensors:
            if tensor.tied_to is not None and (
                tensor.tied_to not in names or tensor.tied_to == tensor.name
            ):
                raise ValidationError("Model.tensors.tied_to: expected another tensor in this model")


@dataclass(frozen=True, kw_only=True)
class TensorStorage(Data):
    tensor_name: str
    storage_type: str
    block_elements: int
    block_bytes: int  # Payload bytes per block, excluding overhead_bytes.
    overhead_bytes: int  # Scale/zero-point bytes per block.
    alignment_bytes: int
    shard_id: str
    unquantized: bool

    def __post_init__(self) -> None:
        super().__post_init__()
        if min(self.block_elements, self.block_bytes, self.alignment_bytes) == 0:
            raise ValidationError("TensorStorage: block_elements, block_bytes and alignment_bytes must be positive")


@dataclass(frozen=True, kw_only=True)
class Quantization(Record):
    model_id: str
    artifact_digest: str
    revision: str
    tensors: list[TensorStorage]
    published_tensor_bytes: int | None
    published_file_bytes: int | None

    def __post_init__(self) -> None:
        super().__post_init__()
        _unique([tensor.tensor_name for tensor in self.tensors], "Quantization.tensors")
        if (self.published_tensor_bytes is not None and self.published_file_bytes is not None
                and self.published_tensor_bytes > self.published_file_bytes):
            raise ValidationError("Quantization.published_tensor_bytes: exceeds published_file_bytes")


@dataclass(frozen=True, kw_only=True)
class Engine(Record):
    family: EngineFamily
    revision: str
    build_revision: str
    binary_digest: str | None
    server_fingerprint: str | None
    backend: str
    build_options: dict[str, str]
    device_constraints: list[str]
    supported_architectures: list[str]
    quantizations: list[str]
    cache_types: list[CacheType]
    supports_expert_offload: bool
    supports_mtp: bool
    mtp_controls: dict[str, str]

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.binary_digest is None and self.server_fingerprint is None:
            raise ValidationError("Engine: binary_digest or server_fingerprint is required")


@dataclass(frozen=True, kw_only=True)
class GPU(Data):
    """IDs are logical profile slots, not hardware serials or machine IDs.

    usable_vram_bytes is the configured ceiling BEFORE reserving the margin.
    workload_budget_bytes is the remaining capacity available to workloads.
    """

    id: str
    model: str
    usable_vram_bytes: int
    reserved_margin_bytes: int
    architecture_constraints: list[str]
    cuda_target: str | None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.usable_vram_bytes == 0:
            raise ValidationError("GPU.usable_vram_bytes: must be positive")
        if self.reserved_margin_bytes >= self.usable_vram_bytes:
            raise ValidationError("GPU.reserved_margin_bytes: must be less than usable_vram_bytes")

    @property
    def workload_budget_bytes(self) -> int:
        return self.usable_vram_bytes - self.reserved_margin_bytes


@dataclass(frozen=True, kw_only=True)
class HardwareProfile(Record):
    host_ram_budget_bytes: int
    os_requirements: list[str]
    backend_requirements: list[str]
    interconnect: str
    placement_policy: str
    gpus: list[GPU]

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.host_ram_budget_bytes == 0:
            raise ValidationError("HardwareProfile.host_ram_budget_bytes: must be positive")
        if not self.gpus:
            raise ValidationError("HardwareProfile.gpus: at least one GPU is required")
        _unique([gpu.id for gpu in self.gpus], "HardwareProfile.gpus (GPU ids)")


@dataclass(frozen=True, kw_only=True)
class ExperimentSettings(Data):
    context_tokens: int
    output_tokens: int
    concurrency: int
    key_cache_type: CacheType
    value_cache_type: CacheType
    mtp_enabled: bool
    engine_options: dict[str, str]

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.context_tokens == 0 or self.concurrency == 0:
            raise ValidationError("ExperimentSettings: context_tokens and concurrency must be positive")


@dataclass(frozen=True, kw_only=True)
class Run(Record):
    model_id: str
    quantization_id: str
    engine_id: str
    hardware_profile_id: str
    settings: ExperimentSettings
    seed: int
    suite_version: str
    repeat_count: int
    created_at_ns: int
    started_at_ns: int | None
    ended_at_ns: int | None
    status: RunStatus
    manifest_id: str

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.repeat_count == 0:
            raise ValidationError("Run.repeat_count: must be positive")
        times = [self.created_at_ns]
        times.extend(time for time in (self.started_at_ns, self.ended_at_ns) if time is not None)
        if times != sorted(times):
            raise ValidationError("Run: lifecycle timestamps must be chronological")


@dataclass(frozen=True, kw_only=True)
class Metric(Data):
    """An aggregate; uncertainty is in the same unit as value, never a raw sample."""

    unit: str
    value: int | float | None
    uncertainty: int | float | None

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in ("value", "uncertainty"):
            value = getattr(self, name)
            if value is not None and self.unit in ("bytes", "ns", "count"):
                if type(value) is not int or value < 0:
                    raise ValidationError(f"Metric.{name}: {self.unit} requires a nonnegative integer")
        if self.uncertainty is not None and self.uncertainty < 0:
            raise ValidationError("Metric.uncertainty: must be nonnegative")
        if self.value is None and self.uncertainty is not None:
            raise ValidationError("Metric.uncertainty: unavailable value requires null uncertainty")


@dataclass(frozen=True, kw_only=True)
class MemoryUsage(Data):
    persistent_bytes: int
    peak_bytes: int
    components_bytes: dict[str, int]

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.peak_bytes < self.persistent_bytes:
            raise ValidationError("MemoryUsage.peak_bytes: must cover persistent_bytes")


@dataclass(frozen=True, kw_only=True)
class FitBreakdown(Data):
    gpus: dict[str, MemoryUsage]
    host: MemoryUsage


@dataclass(frozen=True, kw_only=True)
class Result(Record):
    run_id: str
    case_group_id: str
    settings: ExperimentSettings
    status: ResultStatus
    sample_count: int
    metrics: dict[str, Metric]
    fit: FitBreakdown | None
    reason_code: str | None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.status in (ResultStatus.FAILED, ResultStatus.UNSUPPORTED):
            if self.reason_code is None:
                raise ValidationError("Result.reason_code: required for failed or unsupported results")
            if any(metric.value is not None for metric in self.metrics.values()):
                raise ValidationError("Result.metrics: failed or unsupported values must be null")
