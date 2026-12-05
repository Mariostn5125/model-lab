"""Unknown Strata builds: explicit identity/configuration plus V100 gating."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import tomllib

from modellab.domain import HardwareProfile
from modellab.engines.base import ErrorCode, Feature, GenerationRequest, PreflightResult
from modellab.engines.gpu_probe import (
    Verification, V100Check, check_v100, command_output, cuda_version, probe_gpus,
)
from modellab.engines.llama_cpp import LlamaCppAdapter, LaunchCode, ServerError, _digest, _local_file


@dataclass(frozen=True)
class ForkConfig:
    fork_id: str
    expected_binary_sha256: str | None = None
    build_architectures: tuple[str, ...] | None = None
    build_cuda_target: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.fork_id, str) or re.fullmatch(r"[A-Za-z0-9_-]{1,64}@[0-9a-f]{7,64}", self.fork_id) is None:
            raise ValueError("fork_id_requires_neutral_name_and_pinned_hex_revision")
        if self.expected_binary_sha256 is not None and (not isinstance(self.expected_binary_sha256, str)
                or re.fullmatch(r"[0-9a-f]{64}", self.expected_binary_sha256) is None):
            raise ValueError("invalid_expected_binary_sha256")
        if self.build_architectures is not None:
            if (not isinstance(self.build_architectures, tuple) or not self.build_architectures
                    or any(not isinstance(arch, str) or re.fullmatch(r"sm_[0-9]{2,3}", arch) is None for arch in self.build_architectures)):
                raise ValueError("invalid_build_architectures")
        if self.build_cuda_target is not None:
            cuda_version(self.build_cuda_target)
        if (self.build_architectures is not None or self.build_cuda_target is not None) and self.expected_binary_sha256 is None:
            raise ValueError("build_assertions_require_binary_digest_pin")


def load_fork_config(path: Path) -> ForkConfig:
    try:
        with path.open("rb") as handle:
            raw = handle.read(65537)
        if len(raw) > 65536:
            raise ValueError
        values = tomllib.loads(raw.decode("utf-8"))
        allowed = {"schema_version", "fork_id", "expected_binary_sha256", "build_architectures", "build_cuda_target"}
        if values.keys() - allowed or type(values.get("schema_version")) is not int or values["schema_version"] != 1:
            raise ValueError
        del values["schema_version"]
        if "build_architectures" in values:
            if not isinstance(values["build_architectures"], list):
                raise ValueError
            values["build_architectures"] = tuple(values["build_architectures"])
        return ForkConfig(**values)
    except (OSError, ValueError, TypeError):
        raise ValueError("invalid_fork_configuration") from None


def help_blocks(text: str) -> dict[str, str]:
    blocks: dict[str, str] = {}
    current: list[str] = []
    for line in text.splitlines():
        if line.lstrip().startswith("-"):
            current = re.findall(r"(?:^|,\s*)(--?[A-Za-z][A-Za-z0-9-]*)(?=[\s,=]|$)", line.strip())
            for name in current:
                blocks[name] = line
        elif line[:1].isspace():
            for name in current:
                blocks[name] += " " + line.strip()
        else:
            current = []
    return blocks


def inspect_build(binary: Path, config: ForkConfig, timeout: float) -> dict[str, object]:
    digest = _digest(binary)
    output = command_output([str(binary), "--version"], timeout)
    labels: dict[str, str] = {}
    conflicts = False
    for line in output.splitlines():
        match = re.fullmatch(r"\s*(fork[_-]id|build_architectures|architectures|build_cuda_target|cuda_target)\s*:\s*(.*?)\s*", line)
        if match:
            label = {"fork-id": "fork_id", "architectures": "build_architectures", "cuda_target": "build_cuda_target"}.get(match[1], match[1])
            if label in labels and labels[label] != match[2]:
                conflicts = True
            labels[label] = match[2]
    reasons: list[str] = []
    state = Verification.VERIFIED
    observed = labels.get("fork_id")
    if conflicts:
        reasons.append("conflicting_build_metadata")
        state = Verification.REJECTED
    if observed is not None and observed != config.fork_id:
        reasons.append("pinned_fork_id_mismatch")
        state = Verification.REJECTED
    if config.expected_binary_sha256 is not None and digest != config.expected_binary_sha256:
        reasons.append("pinned_binary_digest_mismatch")
        state = Verification.REJECTED
    if observed is None and config.expected_binary_sha256 is None and state != Verification.REJECTED:
        reasons.append("fork_identity_unverified")
        state = Verification.UNVERIFIED
    arches = None
    if "build_architectures" in labels:
        candidates = tuple(re.split(r"[,\s]+", labels["build_architectures"]))
        if candidates and all(re.fullmatch(r"sm_[0-9]{2,3}", value) for value in candidates):
            arches = candidates
        else:
            reasons.append("invalid_reported_build_architectures")
            if state != Verification.REJECTED:
                state = Verification.UNVERIFIED
    target = labels.get("build_cuda_target")
    if target is not None:
        try:
            cuda_version(target)
        except ValueError:
            target = None
            reasons.append("invalid_reported_build_cuda_target")
            if state != Verification.REJECTED:
                state = Verification.UNVERIFIED
    if config.expected_binary_sha256 == digest:
        if arches is not None and config.build_architectures is not None and not set(config.build_architectures) <= set(arches):
            reasons.append("build_architecture_configuration_mismatch")
            state = Verification.REJECTED
        if target is not None and config.build_cuda_target is not None and target != config.build_cuda_target:
            reasons.append("build_cuda_configuration_mismatch")
            state = Verification.REJECTED
        arches = arches if arches is not None else config.build_architectures
        target = target if target is not None else config.build_cuda_target
    version = re.search(r"(?m)^\s*version:\s*(b?[0-9]+(?:\.[0-9]+){0,3})(?:\s*\(([0-9a-f]{7,40})\))?\s*$", output)
    return {"status": state, "reasons": tuple(reasons), "fork_id": config.fork_id,
            "binary_sha256": digest, "version_output_sha256": hashlib.sha256(output.encode()).hexdigest(),
            "version": version[1] if version else None, "revision": version[2] if version else None,
            "build_architectures": arches, "build_cuda_target": target,
            "build_evidence": "digest_pinned_configuration" if config.expected_binary_sha256 == digest else "reported_build_metadata"}


@dataclass(frozen=True)
class ForkPreflight(PreflightResult):
    verification: Verification = Verification.UNVERIFIED
    reason_codes: tuple[str, ...] = ()


class ForkGuard:
    """Shared gate: incompatible or unknown hardware/builds cannot launch."""

    def _init_guard(self, binary: Path, fork_config: ForkConfig, nvidia_smi: Path | str,
                    profile: HardwareProfile | None, timeout: float) -> None:
        if not isinstance(fork_config, ForkConfig):
            raise ValueError("fork_configuration_required")
        self.fork_config = fork_config
        self.build_info = inspect_build(binary, fork_config, timeout)
        self.nvidia_smi = nvidia_smi
        self.profile = profile
        self.gpu_timeout = timeout
        self.v100_check: V100Check | None = None

    def verify_v100(self) -> V100Check:
        if self.v100_check is None:
            check = check_v100(probe_gpus(self.nvidia_smi, timeout=self.gpu_timeout),
                               build_architectures=self.build_info["build_architectures"],
                               build_cuda_target=self.build_info["build_cuda_target"], profile=self.profile)
            status = (Verification.REJECTED if Verification.REJECTED in (check.status, self.build_info["status"])
                      else Verification.UNVERIFIED if Verification.UNVERIFIED in (check.status, self.build_info["status"])
                      else Verification.VERIFIED)
            self.v100_check = V100Check(status, tuple(self.build_info["reasons"]) + check.reasons, check.inventory)
        return self.v100_check

    def _prepare(self, request: GenerationRequest) -> tuple[ErrorCode | None, tuple[Feature, ...]]:
        if self._closed:
            return ErrorCode.CLOSED, ()
        check = self.verify_v100()
        if not check.ok:
            return (ErrorCode.UNSUPPORTED_FEATURE if check.status == Verification.REJECTED else ErrorCode.MISSING_METRICS), ()
        return super()._prepare(request)

    def preflight(self, request: GenerationRequest) -> ForkPreflight:
        result = super().preflight(request)
        check = self.verify_v100()
        return ForkPreflight(**result.__dict__, verification=check.status, reason_codes=check.reasons)

    def start(self, **kwargs) -> None:
        if not self.verify_v100().ok:
            raise ServerError(LaunchCode.UNSUPPORTED_OPTION, "v100_preflight_not_verified")
        super().start(**kwargs)

    def provenance(self) -> dict[str, object]:
        result = super().provenance()
        result["fork_build"] = self.build_info
        result["v100_preflight"] = self.verify_v100().public()
        return result


class StrataAdapter(ForkGuard, LlamaCppAdapter):
    family = "strata"
    # This is an independent candidate map; each spelling must appear in help.
    option_names = {
        "model": ("--model", "-m"), "context": ("--ctx-size", "-c"), "gpu_layers": ("--n-gpu-layers", "-ngl"),
        "tensor_split": ("--tensor-split", "-ts"), "override_tensor": ("--override-tensor", "-ot"),
        "cpu_moe": ("--cpu-moe",), "key_cache": ("--cache-type-k", "-ctk"),
        "value_cache": ("--cache-type-v", "-ctv"), "flash": ("--flash-attn", "-fa"),
        "spec_type": ("--spec-type",), "draft_max": ("--spec-draft-n-max", "--draft-max"),
        "host": ("--host",), "port": ("--port",), "alias": ("--alias",), "jinja": ("--jinja",),
    }

    def __init__(self, binary: Path, model: Path, *, fork_config: ForkConfig, nvidia_smi: Path | str = "nvidia-smi",
                 profile: HardwareProfile | None = None, **kwargs) -> None:
        binary = _local_file(binary)
        self._init_guard(binary, fork_config, nvidia_smi, profile, kwargs.get("probe_timeout", 5))
        super().__init__(binary, model, **kwargs)
        if self.binary_sha256 != self.build_info["binary_sha256"]:
            raise ServerError(LaunchCode.BINARY_CHANGED)
        self.version, self.revision = self.build_info["version"], self.build_info["revision"]
