"""Bounded, read-only NVIDIA capability probes and V100 compatibility checks.

Only logical device ordinals are queried, never UUIDs, serials or processes.
The CUDA value reported by nvidia-smi is a driver compatibility ceiling, not an
installed toolkit/runtime measurement. Raw command output stays in memory.
"""

from dataclasses import asdict, dataclass, field
from enum import StrEnum
import csv
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
from threading import Event, Thread
from time import monotonic, sleep
import math

from modellab.domain import HardwareProfile
from modellab.engines.llama_cpp import _environment, _stop


class Verification(StrEnum):
    VERIFIED = "verified"
    REJECTED = "rejected"
    UNVERIFIED = "unverified"


class ProbeError(ValueError):
    pass


def command_output(argv: list[str], timeout: float = 5, limit: int = 262144) -> str:
    """Run an argument array with bounded output, deadline and process cleanup."""
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 3600:
        raise ProbeError("invalid_probe_timeout")
    try:
        process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, shell=False, start_new_session=True, env=_environment())
    except OSError:
        raise ProbeError("probe_unavailable") from None
    output: list[bytes] = []
    done = Event()

    def read() -> None:
        try:
            output.append(process.stdout.read(limit + 1))
        finally:
            done.set()

    reader = Thread(target=read, daemon=True)
    reader.start()
    deadline = monotonic() + timeout
    try:
        while not done.is_set() or process.poll() is None:
            if output and len(output[0]) > limit:
                raise ProbeError("probe_output_limit")
            if monotonic() >= deadline:
                raise ProbeError("probe_timeout")
            sleep(min(0.01, max(0, deadline - monotonic())))
        if not output or len(output[0]) > limit:
            raise ProbeError("probe_output_limit")
        if process.returncode != 0:
            raise ProbeError("probe_nonzero_exit")
        return output[0].decode("utf-8", errors="strict")
    except UnicodeError:
        raise ProbeError("probe_invalid_encoding") from None
    finally:
        _stop(process)
        reader.join(timeout=1)
        process.stdout.close()


def cuda_version(value: str) -> tuple[int, int]:
    if not isinstance(value, str) or re.fullmatch(r"[0-9]{1,3}\.[0-9]{1,3}", value) is None:
        raise ValueError("invalid_cuda_version")
    major, minor = value.split(".")
    return int(major), int(minor)


@dataclass(frozen=True)
class GPU:
    index: int
    name: str = field(repr=False)
    architecture: str
    memory_total_bytes: int
    driver_version: str

    def public(self) -> dict[str, object]:
        # Product names are useful in memory but need not enter a public manifest.
        values = asdict(self)
        del values["name"]
        return values


@dataclass(frozen=True)
class Inventory:
    status: Verification
    reasons: tuple[str, ...]
    devices: tuple[GPU, ...] = ()
    driver_cuda_ceiling: str | None = None

    def public(self) -> dict[str, object]:
        return {"status": self.status, "reasons": self.reasons,
                "devices": [device.public() for device in self.devices],
                "driver_cuda_ceiling": self.driver_cuda_ceiling}


def probe_gpus(nvidia_smi: Path | str = "nvidia-smi", *, timeout: float = 5) -> Inventory:
    executable = shutil.which(str(nvidia_smi))
    if executable is None:
        return Inventory(Verification.UNVERIFIED, ("nvidia_smi_missing",))
    try:
        raw = command_output([executable, "--query-gpu=index,name,compute_cap,memory.total,driver_version",
                              "--format=csv,noheader,nounits"], timeout)
        rows = list(csv.reader(io.StringIO(raw)))
        if not rows or len(rows) > 64:
            raise ValueError
        devices = []
        for row in rows:
            if len(row) != 5:
                raise ValueError
            index, name, capability, memory, driver = (item.strip() for item in row)
            if (re.fullmatch(r"[0-9]{1,4}", index) is None or not name or len(name) > 256
                    or re.fullmatch(r"[0-9]{1,2}\.[0-9]", capability) is None
                    or re.fullmatch(r"[0-9]{1,12}", memory) is None or int(memory) <= 0
                    or re.fullmatch(r"[0-9]{1,4}(?:\.[0-9]{1,4}){1,3}", driver) is None):
                raise ValueError
            devices.append(GPU(int(index), name, "sm_" + capability.replace(".", ""), int(memory) * 1024**2, driver))
        if len({gpu.index for gpu in devices}) != len(devices):
            raise ValueError
        # Preserve numeric CUDA_VISIBLE_DEVICES ordering. UUID/MIG masks are not
        # resolved by this privacy-limited query and never receive a verified pass.
        mask = os.environ.get("CUDA_VISIBLE_DEVICES")
        if mask is not None:
            if mask in ("", "-1"):
                devices = []
            elif re.fullmatch(r"[0-9]+(?:,[0-9]+)*", mask):
                indices = [int(item) for item in mask.split(",")]
                by_index = {gpu.index: gpu for gpu in devices}
                if len(set(indices)) != len(indices) or any(index not in by_index for index in indices):
                    raise ValueError
                devices = [by_index[index] for index in indices]
            else:
                return Inventory(Verification.UNVERIFIED, ("gpu_visibility_unresolved",))
        version = command_output([executable, "--version"], timeout)
        values = re.findall(r"(?im)^\s*CUDA\s+(?:Version|version)\s*:\s*([0-9]+\.[0-9]+)\s*$", version)
        if len(set(values)) != 1:
            return Inventory(Verification.UNVERIFIED, ("driver_cuda_ceiling_unknown",), tuple(devices))
        cuda_version(values[0])
        return Inventory(Verification.VERIFIED, (), tuple(devices), values[0])
    except ProbeError as error:
        return Inventory(Verification.UNVERIFIED, ("nvidia_smi_" + str(error),))
    except (ValueError, csv.Error):
        return Inventory(Verification.UNVERIFIED, ("nvidia_smi_invalid_output",))


@dataclass(frozen=True)
class V100Check:
    status: Verification
    reasons: tuple[str, ...]
    inventory: Inventory

    @property
    def ok(self) -> bool:
        return self.status == Verification.VERIFIED

    def public(self) -> dict[str, object]:
        return {"status": self.status, "reasons": self.reasons, "inventory": self.inventory.public(),
                "required_architecture": "sm_70", "cuda_target": "12.9",
                "scope": "declared_build_and_visible_hardware_not_runtime_calibration"}


def check_v100(inventory: Inventory, *, build_architectures: tuple[str, ...] | None,
               build_cuda_target: str | None, profile: HardwareProfile | None = None) -> V100Check:
    rejected: list[str] = []
    unknown: list[str] = list(inventory.reasons)
    required_cuda = "12.9"
    if profile is not None:
        targets = [gpu for gpu in profile.gpus if "sm_70" in gpu.architecture_constraints]
        if not targets:
            rejected.append("profile_missing_sm70")
        elif any(gpu.cuda_target != required_cuda for gpu in targets):
            rejected.append("profile_cuda_target_mismatch")
    if build_architectures is None:
        unknown.append("build_architectures_unknown")
    elif "sm_70" not in build_architectures:
        rejected.append("build_missing_sm70")
    if build_cuda_target is None:
        unknown.append("build_cuda_target_unknown")
    elif build_cuda_target != required_cuda:
        rejected.append("build_cuda_target_mismatch")
    if inventory.status == Verification.VERIFIED:
        if not any(gpu.architecture == "sm_70" for gpu in inventory.devices):
            rejected.append("device_sm70_absent")
        if cuda_version(inventory.driver_cuda_ceiling) < cuda_version(required_cuda):
            rejected.append("driver_cuda_too_old")
    elif not unknown:
        unknown.append("gpu_probe_unverified")
    state = Verification.REJECTED if rejected else Verification.UNVERIFIED if unknown else Verification.VERIFIED
    return V100Check(state, tuple(rejected + unknown), inventory)
