"""Execute Python function tests inside a probed bubblewrap sandbox."""

from dataclasses import dataclass, field
from enum import StrEnum
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import sysconfig

MAX_SOURCE_BYTES = 64 * 1024
_MAX_INPUT_BYTES = 256 * 1024
_MAX_OUTPUT_BYTES = 256 * 1024
_READY = b"ready\n"

# The trusted bootstrap sets hard limits before loading any submitted code. The
# host keeps expected values and compares only the bounded output protocol.
_BOOTSTRAP = r"""
import json
import os
import resource
import sys

cpu, memory, processes, file_size = map(int, sys.argv[1:])
resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
resource.setrlimit(resource.RLIMIT_NPROC, (processes, processes))
resource.setrlimit(resource.RLIMIT_FSIZE, (file_size, file_size))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

emit = os.write
protocol_fd = os.dup(1)
os.dup2(2, 1)
emit(protocol_fd, b"ready\n")
payload = json.load(sys.stdin)
namespace = {"__name__": "solution"}
exec(compile(payload["source"], "<solution>", "exec"), namespace)
function = namespace[payload["function"]]
outputs = [function(*arguments) for arguments in payload["calls"]]
response = json.dumps(outputs, allow_nan=False, separators=(",", ":")).encode("ascii")
emit(protocol_fd, response)
"""


class ExecutionStatus(StrEnum):
    COMPLETE = "complete"
    FAILED = "failed"
    TIMEOUT = "timeout"
    UNAVAILABLE = "isolation_unavailable"


@dataclass(frozen=True)
class Execution:
    status: ExecutionStatus
    outputs: list[object] | None = field(default=None, repr=False)


@dataclass(frozen=True)
class Limits:
    wall_seconds: float = 4
    cpu_seconds: int = 2
    memory_bytes: int = 256 * 1024 * 1024
    processes: int = 16
    file_bytes: int = 1024 * 1024

    def __post_init__(self) -> None:
        if (type(self.wall_seconds) not in (int, float) or not 0 < self.wall_seconds <= 60
                or any(type(value) is not int or value <= 0 for value in
                       (self.cpu_seconds, self.memory_bytes, self.processes, self.file_bytes))):
            raise ValueError("invalid sandbox resource limits")


class Bubblewrap:
    """A Linux-only executor that becomes available after a trusted self-test."""

    def __init__(self, binary: str, limits: Limits) -> None:
        self._binary = binary
        self.limits = limits
        self._ready = False

    @classmethod
    def probe(cls, limits: Limits = Limits()) -> "Bubblewrap | None":
        if sys.platform != "linux" or (binary := shutil.which("bwrap", path=os.defpath)) is None:
            return None
        executor = cls(binary, limits)
        check = executor._execute("def probe(): return 42", "probe", ((),))
        if check.status != ExecutionStatus.COMPLETE or check.outputs != [42]:
            return None
        executor._ready = True
        return executor

    def _command(self) -> list[str]:
        stdlib = Path(sysconfig.get_path("stdlib"))
        version = f"python{sys.version_info.major}.{sys.version_info.minor}"
        command = [
            self._binary, "--unshare-user", "--unshare-pid", "--unshare-net", "--unshare-ipc", "--unshare-uts",
            "--disable-userns", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
            "--clearenv", "--setenv", "TMPDIR", "/work", "--setenv", "HOME", "/work",
            "--ro-bind", str(Path(sys.executable).resolve()), "/runtime/bin/python3",
            "--ro-bind", str(stdlib), f"/runtime/lib/{version}",
            "--ro-bind-try", "/lib", "/lib", "--ro-bind-try", "/lib64", "/lib64",
            "--ro-bind-try", "/usr/lib", "/usr/lib",
        ]
        libdir, library = sysconfig.get_config_var("LIBDIR"), sysconfig.get_config_var("INSTSONAME")
        if libdir and library:
            library_path = str(Path(libdir) / library)
            command += ["--ro-bind-try", library_path, f"/runtime/lib/{library}",
                        "--setenv", "LD_LIBRARY_PATH", "/runtime/lib"]
        return command + [
            "--size", str(16 * 1024 * 1024), "--tmpfs", "/work", "--chdir", "/work", "--remount-ro", "/",
            "--", "/runtime/bin/python3", "-I", "-S", "-B", "-c", _BOOTSTRAP,
            str(self.limits.cpu_seconds), str(self.limits.memory_bytes),
            str(self.limits.processes), str(self.limits.file_bytes),
        ]

    def execute(self, source: str, function: str, calls: tuple[tuple[object, ...], ...]) -> Execution:
        if not self._ready:
            return Execution(ExecutionStatus.UNAVAILABLE)
        return self._execute(source, function, calls)

    def _execute(self, source: str, function: str, calls: tuple[tuple[object, ...], ...]) -> Execution:
        try:
            if len(source.encode("utf-8")) > MAX_SOURCE_BYTES:
                return Execution(ExecutionStatus.FAILED)
            payload = json.dumps({"source": source, "function": function, "calls": calls}, allow_nan=False).encode("ascii")
        except (ValueError, TypeError, RecursionError):
            return Execution(ExecutionStatus.FAILED)
        if len(payload) > _MAX_INPUT_BYTES:
            return Execution(ExecutionStatus.FAILED)
        try:
            fd = os.memfd_create("modellab-output", os.MFD_CLOEXEC)
            with os.fdopen(fd, "rb") as output:
                with subprocess.Popen(self._command(), stdin=subprocess.PIPE, stdout=fd, stderr=subprocess.DEVNULL,
                                      env={}, shell=False, start_new_session=True) as process:
                    timed_out = False
                    try:
                        process.communicate(payload, timeout=self.limits.wall_seconds)
                    except (KeyboardInterrupt, subprocess.TimeoutExpired) as error:
                        process.kill()
                        process.wait()
                        if isinstance(error, KeyboardInterrupt):
                            raise
                        timed_out = True
                output.seek(0)
                data = output.read(_MAX_OUTPUT_BYTES + 1)
        except (OSError, AttributeError):
            return Execution(ExecutionStatus.UNAVAILABLE)
        if not data.startswith(_READY):
            return Execution(ExecutionStatus.UNAVAILABLE)
        if timed_out or process.returncode in (-signal.SIGXCPU, 128 + signal.SIGXCPU):
            return Execution(ExecutionStatus.TIMEOUT)
        if process.returncode or len(data) > _MAX_OUTPUT_BYTES:
            return Execution(ExecutionStatus.FAILED)
        try:
            results = json.loads(data[len(_READY):])
        except (ValueError, RecursionError):
            return Execution(ExecutionStatus.FAILED)
        if not isinstance(results, list) or len(results) != len(calls):
            return Execution(ExecutionStatus.FAILED)
        return Execution(ExecutionStatus.COMPLETE, results)
