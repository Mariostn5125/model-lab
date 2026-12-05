"""Managed llama-server processes with help-gated arguments and no shell.

This supports a conservative, explicit subset of build interfaces. Unknown help
syntax is unsupported rather than inferred. Raw help/version output, process
logs, local paths and loopback addresses never enter provenance or errors.
"""

from dataclasses import asdict, dataclass, fields, replace
from enum import StrEnum
import hashlib
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
from threading import Event, Thread
from threading import current_thread, main_thread
from time import monotonic, sleep

from modellab.engines.base import (
    EngineAdapter, ErrorCode, Feature, GenerationRequest, GenerationResponse, PreflightResult, Support,
)
from modellab.engines.openai import DEFAULT_CAPABILITIES, EndpointCapabilities


LOOPBACK = "127.0.0.1"
MODEL_ID = "modellab-local"
MAX_PROBE_BYTES = 262144


class LaunchCode(StrEnum):
    INVALID_SETTINGS = "invalid_server_settings"
    UNSUPPORTED_OPTION = "unsupported_server_option"
    PROBE_FAILED = "binary_probe_failed"
    PROBE_TIMEOUT = "binary_probe_timeout"
    PROBE_TOO_LARGE = "binary_probe_too_large"
    BINARY_CHANGED = "binary_changed_after_probe"
    PORT_UNAVAILABLE = "loopback_port_unavailable"
    START_FAILED = "server_start_failed"
    STOP_FAILED = "server_stop_failed"
    SERVER_EXITED = "server_exited_before_ready"
    READY_TIMEOUT = "server_readiness_timeout"
    CLOSED = "server_adapter_closed"


class ServerError(ValueError):
    def __init__(self, code: LaunchCode, option: str | None = None) -> None:
        self.code = code
        self.option = option
        # option is always one of our internal setting names, never user input.
        super().__init__(code.value + (":" + option if option else ""))


@dataclass(frozen=True)
class ServerSettings:
    context_size: int = 4096
    n_gpu_layers: int | None = None
    tensor_split: tuple[float, ...] = ()
    expert_offload: str = "none"  # none, all, or inclusive N-M
    key_cache_type: str | None = None
    value_cache_type: str | None = None
    flash_attention: str | None = None  # on, off, auto
    speculative_tokens: int = 4
    seed: int = 0

    def __post_init__(self) -> None:
        for value, low, high in ((self.context_size, 1, 2**31 - 1), (self.speculative_tokens, 1, 1024),
                                 (self.seed, 0, 2**32 - 1)):
            if type(value) is not int or not low <= value <= high:
                raise ServerError(LaunchCode.INVALID_SETTINGS)
        if self.n_gpu_layers is not None and (type(self.n_gpu_layers) is not int or not -1 <= self.n_gpu_layers <= 100000):
            raise ServerError(LaunchCode.INVALID_SETTINGS)
        if (not isinstance(self.tensor_split, tuple) or len(self.tensor_split) > 64
                or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in self.tensor_split)
                or (self.tensor_split and not any(self.tensor_split))):
            raise ServerError(LaunchCode.INVALID_SETTINGS)
        for value in (self.key_cache_type, self.value_cache_type):
            if value not in (None, "f16", "q8_0", "q4_0"):
                raise ServerError(LaunchCode.INVALID_SETTINGS)
        if self.flash_attention not in (None, "on", "off", "auto"):
            raise ServerError(LaunchCode.INVALID_SETTINGS)
        expert_pattern(self.expert_offload)


def expert_pattern(selection: str) -> str | None:
    if selection == "none":
        return None
    if selection == "all":
        layer = r"[0-9]+"
    elif isinstance(selection, str) and re.fullmatch(r"[0-9]{1,5}-[0-9]{1,5}", selection):
        first, last = map(int, selection.split("-"))
        if not first <= last <= 100000 or last - first > 1024:
            raise ServerError(LaunchCode.INVALID_SETTINGS)
        layer = "(" + "|".join(str(index) for index in range(first, last + 1)) + ")"
    else:
        raise ServerError(LaunchCode.INVALID_SETTINGS)
    # Match routed GGUF expert tensors only, not routers/shared experts.
    return rf"^blk\.{layer}\.ffn_(gate|up|down)_exps\..*=CPU"


@dataclass(frozen=True)
class ServerCapabilities(EndpointCapabilities):
    gpu_layers: Support = Support.UNSUPPORTED
    tensor_split: Support = Support.UNSUPPORTED
    expert_offload: Support = Support.UNSUPPORTED
    flash_attention: Support = Support.UNSUPPORTED
    speculative_tokens: Support = Support.UNSUPPORTED


def _environment() -> dict[str, str]:
    # Exclude API credentials and LLAMA_ARG_* settings that could override args.
    allowed = ("PATH", "SYSTEMROOT", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES",
               "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
    return {key: os.environ[key] for key in allowed if key in os.environ}


def _stop(process: subprocess.Popen, grace: float = 1.0) -> None:
    """Terminate the entire owned session, then kill and reap after a deadline."""
    def send(sig: int) -> None:
        try:
            if os.name == "posix":
                os.killpg(process.pid, sig)
            elif process.poll() is None:
                process.terminate() if sig == signal.SIGTERM else process.kill()
        except ProcessLookupError:
            pass
    send(signal.SIGTERM)
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        send(signal.SIGKILL)
        try:
            process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            raise ServerError(LaunchCode.STOP_FAILED) from None
    finally:
        # Also remove descendants if the leader exited before them.
        if os.name == "posix":
            send(signal.SIGKILL)


def _probe(binary: Path, option: str, timeout: float) -> str:
    output: list[bytes] = []
    done = Event()
    try:
        process = subprocess.Popen([str(binary), option], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, shell=False, start_new_session=True, env=_environment())
    except OSError:
        raise ServerError(LaunchCode.PROBE_FAILED) from None

    def read() -> None:
        try:
            output.append(process.stdout.read(MAX_PROBE_BYTES + 1))
        finally:
            done.set()

    reader = Thread(target=read, daemon=True)
    reader.start()
    deadline = monotonic() + timeout
    try:
        while not done.is_set() or process.poll() is None:
            if output and len(output[0]) > MAX_PROBE_BYTES:
                raise ServerError(LaunchCode.PROBE_TOO_LARGE)
            if monotonic() >= deadline:
                raise ServerError(LaunchCode.PROBE_TIMEOUT)
            sleep(min(0.01, max(0, deadline - monotonic())))
        if len(output[0]) > MAX_PROBE_BYTES:
            raise ServerError(LaunchCode.PROBE_TOO_LARGE)
        if process.returncode != 0:
            raise ServerError(LaunchCode.PROBE_FAILED)
        return output[0].decode("utf-8", errors="replace")
    finally:
        _stop(process)
        reader.join(timeout=1)
        process.stdout.close()


def _local_file(path: Path) -> Path:
    try:
        resolved = Path(path).resolve(strict=True)
        if not resolved.is_file():
            raise ValueError
        return resolved
    except (OSError, ValueError, RuntimeError):
        raise ServerError(LaunchCode.INVALID_SETTINGS) from None


def _digest(path: Path) -> str:
    try:
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()
    except OSError:
        raise ServerError(LaunchCode.PROBE_FAILED) from None


class LlamaCppAdapter(EngineAdapter):
    family = "llama.cpp"
    # Only aliases explicitly listed for this family are candidates; help must
    # advertise the selected spelling. ik_llama.cpp supplies its own table.
    option_names = {
        "model": ("--model", "-m"), "context": ("--ctx-size", "-c"), "gpu_layers": ("--n-gpu-layers", "-ngl"),
        "tensor_split": ("--tensor-split", "-ts"), "override_tensor": ("--override-tensor", "-ot"),
        "cpu_moe": ("--cpu-moe",), "key_cache": ("--cache-type-k", "-ctk"),
        "value_cache": ("--cache-type-v", "-ctv"), "flash": ("--flash-attn", "-fa"),
        "spec_type": ("--spec-type",), "draft_max": ("--spec-draft-n-max", "--draft-max"),
        "host": ("--host",), "port": ("--port",), "alias": ("--alias",), "jinja": ("--jinja",),
    }

    def __init__(self, binary: Path, model: Path, *, settings: ServerSettings = ServerSettings(),
                 probe_timeout: float = 5, ready_timeout: float = 120, request_timeout: float = 30,
                 stream_usage: bool = False) -> None:
        if not isinstance(settings, ServerSettings) or type(stream_usage) is not bool:
            raise ServerError(LaunchCode.INVALID_SETTINGS)
        for timeout in (probe_timeout, ready_timeout, request_timeout):
            if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 3600:
                raise ServerError(LaunchCode.INVALID_SETTINGS)
        self.binary, self.model = _local_file(binary), _local_file(model)
        self.settings = settings
        self.seed = settings.seed
        self.model_id = MODEL_ID
        self.ready_timeout, self.request_timeout = ready_timeout, request_timeout
        self._process: subprocess.Popen | None = None
        self._client = None
        self._active: tuple | None = None
        self._closed = False
        self.last_error: LaunchCode | None = None
        self._launch_count = 0
        self._signal_handler = None
        self.binary_sha256 = _digest(self.binary)
        version = _probe(self.binary, "--version", probe_timeout)
        parsed = re.search(r"(?m)^\s*(?:llama-server\s+)?version:\s*(b?[0-9]{1,12})(?:\s*\(([0-9a-fA-F]{7,40})\))?\s*$", version)
        self.version = parsed.group(1) if parsed else None
        self.revision = parsed.group(2).lower() if parsed and parsed.group(2) else None
        help_text = _probe(self.binary, "--help", probe_timeout)
        self._help: dict[str, str] = {}
        current: list[str] = []
        for line in help_text.splitlines():
            if line.lstrip().startswith("-"):
                current = re.findall(r"(?:^|,\s*)(--?[a-zA-Z][a-zA-Z0-9-]*)(?=[\s,=]|$)", line.strip())
                for name in current:
                    self._help[name] = line
            elif line[:1].isspace():
                for name in current:
                    self._help[name] += " " + line.strip()
            else:
                current = []
        self._flags = {key: next((name for name in names if name in self._help), None)
                       for key, names in self.option_names.items()}
        known = lambda key: Support.SUPPORTED if self._flags.get(key) else Support.UNSUPPORTED
        self._capabilities = ServerCapabilities(
            **{item.name: getattr(DEFAULT_CAPABILITIES, item.name) for item in fields(DEFAULT_CAPABILITIES)
               if item.name not in ("mtp_control", "cache_type_control", "tool_calls", "usage_counts")},
            usage_counts=Support.SUPPORTED if stream_usage else Support.UNKNOWN,
            mtp_control=Support.SUPPORTED if self._mtp_supported() else Support.UNSUPPORTED,
            cache_type_control=Support.SUPPORTED if self._flags["key_cache"] and self._flags["value_cache"] else Support.UNSUPPORTED,
            tool_calls=known("jinja"), disable_prompt_cache=Support.SUPPORTED,
            gpu_layers=known("gpu_layers"), tensor_split=known("tensor_split"),
            expert_offload=Support.SUPPORTED if self._flags["cpu_moe"] or self._flags["override_tensor"] else Support.UNSUPPORTED,
            flash_attention=known("flash"), speculative_tokens=known("draft_max"),
        )
        self.build_arguments(1)  # Reject unsupported configured options before launch.
        self._modes_used: set[str] = set()

    @property
    def capabilities(self) -> ServerCapabilities:
        return self._capabilities

    def _flag(self, name: str) -> str:
        flag = self._flags.get(name)
        if flag is None:
            raise ServerError(LaunchCode.UNSUPPORTED_OPTION, name)
        return flag

    def _advertises(self, name: str, value: str) -> bool:
        flag = self._flags.get(name)
        return bool(flag and re.search(r"(?<![\w-])" + re.escape(value) + r"(?![\w-])", self._help[flag]))

    def _mtp_supported(self) -> bool:
        return bool(self._flags.get("draft_max")) and self._advertises("spec_type", "mtp") and self._advertises("spec_type", "none")

    def _speculation_args(self, enabled: bool | None, tokens: int) -> list[str]:
        if enabled is None:
            return []
        if not self._mtp_supported():
            raise ServerError(LaunchCode.UNSUPPORTED_OPTION, "mtp_control")
        args = [self._flag("spec_type"), "mtp" if enabled else "none"]
        if enabled:
            args += [self._flag("draft_max"), str(tokens)]
        return args

    def _flash_args(self) -> list[str]:
        mode = self.settings.flash_attention
        if mode is None:
            return []
        if not self._advertises("flash", mode):
            raise ServerError(LaunchCode.UNSUPPORTED_OPTION, "flash_attention_mode")
        return [self._flag("flash"), mode]

    def build_arguments(self, port: int, *, mtp_enabled: bool | None = None,
                        speculative_tokens: int | None = None) -> list[str]:
        if type(port) is not int or not 1 <= port <= 65535:
            raise ServerError(LaunchCode.INVALID_SETTINGS)
        if mtp_enabled is not None and type(mtp_enabled) is not bool:
            raise ServerError(LaunchCode.INVALID_SETTINGS)
        if speculative_tokens is not None and (type(speculative_tokens) is not int or not 1 <= speculative_tokens <= 1024):
            raise ServerError(LaunchCode.INVALID_SETTINGS)
        args = [str(self.binary), self._flag("model"), str(self.model), self._flag("context"), str(self.settings.context_size),
                self._flag("host"), LOOPBACK, self._flag("port"), str(port), self._flag("alias"), MODEL_ID]
        if self._flags["jinja"]:
            args += [self._flags["jinja"]]
        for key, value in (("gpu_layers", self.settings.n_gpu_layers), ("key_cache", self.settings.key_cache_type),
                           ("value_cache", self.settings.value_cache_type)):
            if value is not None:
                if key.endswith("cache") and not self._advertises(key, value):
                    raise ServerError(LaunchCode.UNSUPPORTED_OPTION, key)
                args += [self._flag(key), str(value)]
        if self.settings.tensor_split:
            args += [self._flag("tensor_split"), ",".join(str(value) for value in self.settings.tensor_split)]
        if self.settings.expert_offload != "none":
            if self.settings.expert_offload == "all" and self._flags["cpu_moe"]:
                args += [self._flags["cpu_moe"]]
            else:
                args += [self._flag("override_tensor"), expert_pattern(self.settings.expert_offload)]
        args += self._flash_args()
        args += self._speculation_args(mtp_enabled, speculative_tokens or self.settings.speculative_tokens)
        return args

    def _free_port(self) -> int:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
                listener.bind((LOOPBACK, 0))
                return listener.getsockname()[1]
        except OSError:
            raise ServerError(LaunchCode.PORT_UNAVAILABLE) from None

    def _health(self, port: int, timeout: float) -> bool:
        # /health uses HTTP 200 for readiness and 503 while loading. Read only
        # the bounded status line, with one absolute deadline across recv calls.
        # Unlike a per-read urllib timeout, trickling bytes cannot extend it.
        deadline = monotonic() + timeout
        try:
            with socket.create_connection((LOOPBACK, port), timeout=timeout) as connection:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    return False
                connection.settimeout(remaining)
                connection.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
                status = b""
                while b"\r\n" not in status and len(status) < 1024:
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        return False
                    connection.settimeout(remaining)
                    chunk = connection.recv(1024 - len(status))
                    if not chunk:
                        return False
                    status += chunk
                return re.fullmatch(rb"HTTP/1\.[01] 200(?: [^\r\n]*)?", status.partition(b"\r\n")[0]) is not None and b"\r\n" in status
        except (OSError, ValueError):
            pass
        return False

    def _shutdown(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
        if self._process is not None:
            _stop(self._process)
            self._process = None
        self._active = None

    def start(self, *, mtp_enabled: bool | None = None, speculative_tokens: int | None = None) -> None:
        if self._closed:
            raise ServerError(LaunchCode.CLOSED)
        active = (mtp_enabled, speculative_tokens or self.settings.speculative_tokens)
        if self._process is not None and self._process.poll() is None and self._active == active:
            return
        self._shutdown()
        if _digest(self.binary) != self.binary_sha256:
            raise ServerError(LaunchCode.BINARY_CHANGED)
        port = self._free_port()
        argv = self.build_arguments(port, mtp_enabled=mtp_enabled, speculative_tokens=speculative_tokens)
        try:
            self._process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                             stderr=subprocess.DEVNULL, shell=False, start_new_session=True, env=_environment())
            self._launch_count += 1
            deadline = monotonic() + self.ready_timeout
            while True:
                if self._process.poll() is not None:
                    raise ServerError(LaunchCode.SERVER_EXITED)
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise ServerError(LaunchCode.READY_TIMEOUT)
                if self._health(port, min(remaining, 0.25)) and self._process.poll() is None:
                    break
                sleep(min(0.05, max(0, deadline - monotonic())))
            # Imported lazily to avoid the public engine package/benchmark cycle.
            from modellab.benchmark import SpeedEndpoint
            self._client = SpeedEndpoint(f"http://{LOOPBACK}:{port}", "", seed=self.seed,
                                         engine_style="llamacpp", timeout_seconds=self.request_timeout,
                                         capabilities=replace(DEFAULT_CAPABILITIES, usage_counts=self.capabilities.usage_counts),
                                         max_request_bytes=8 * 1024 * 1024)
            self._active = active
            self._modes_used.add("uncontrolled" if mtp_enabled is None else "on" if mtp_enabled else "off")
        except BaseException as error:
            self._shutdown()
            if isinstance(error, OSError):
                raise ServerError(LaunchCode.START_FAILED) from None
            raise

    def _prepare(self, request: GenerationRequest) -> tuple[ErrorCode | None, tuple[Feature, ...]]:
        if self._closed:
            return ErrorCode.CLOSED, ()
        try:
            request.validate()
        except (ValueError, TypeError):
            return ErrorCode.INVALID_REQUEST, ()
        unsupported = request.unsupported_features(self.capabilities)
        if unsupported:
            return ErrorCode.UNSUPPORTED_FEATURE, unsupported
        if request.model != MODEL_ID:
            return ErrorCode.MODEL_NOT_FOUND, ()
        for requested, configured in ((request.key_cache_type, self.settings.key_cache_type),
                                       (request.value_cache_type, self.settings.value_cache_type)):
            if requested is not None and requested != configured:
                return ErrorCode.INVALID_REQUEST, ()
        if request.speculative_tokens is not None and (request.mtp_enabled is not True or request.speculative_tokens == 0):
            return ErrorCode.INVALID_REQUEST, ()
        try:
            self.start(mtp_enabled=request.mtp_enabled, speculative_tokens=request.speculative_tokens)
        except ServerError as error:
            self.last_error = error.code
            code = ErrorCode.UNSUPPORTED_FEATURE if error.code == LaunchCode.UNSUPPORTED_OPTION else (
                ErrorCode.TIMEOUT if error.code == LaunchCode.READY_TIMEOUT else ErrorCode.SERVER_ERROR)
            return code, ()
        return None, ()

    @staticmethod
    def _translated(request: GenerationRequest) -> GenerationRequest:
        # These controls have been checked/applied to the managed process, not
        # silently dropped or translated to speculative OpenAI request fields.
        return replace(request, mtp_enabled=None, speculative_tokens=None, key_cache_type=None, value_cache_type=None)

    def preflight(self, request: GenerationRequest) -> PreflightResult:
        error, unsupported = self._prepare(request)
        if error is not None:
            return PreflightResult(self.capabilities, error=error, unsupported_features=unsupported)
        result = self._client.preflight(self._translated(request))
        return replace(result, capabilities=self.capabilities)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        error, unsupported = self._prepare(request)
        if error is not None:
            return GenerationResponse(error=error, unsupported_features=unsupported)
        return self._client.generate(self._translated(request))

    def tokenize(self, text: str):
        return self._client.tokenize(text) if self._client is not None else None

    def provenance(self) -> dict[str, object]:
        return {"family": self.family, "binary_sha256": self.binary_sha256, "version": self.version,
                "revision": self.revision, "version_status": "parsed" if self.version else "unrecognized",
                "settings": asdict(self.settings), "capabilities": asdict(self.capabilities),
                "mtp_modes_started": sorted(self._modes_used), "last_error": self.last_error,
                "launch_count": self._launch_count,
                "model_artifact": "unverified", "seed_policy": "requested_server_compliance_unverified"}

    def close(self) -> None:
        self._closed = True
        try:
            self._shutdown()
        finally:
            if self._signal_handler is not None and current_thread() is main_thread():
                signal.signal(signal.SIGTERM, self._signal_handler)
                self._signal_handler = None

    def __enter__(self):
        if self._closed:
            raise ServerError(LaunchCode.CLOSED)
        if current_thread() is main_thread():
            self._signal_handler = signal.getsignal(signal.SIGTERM)

            def cancel(signum, frame):
                raise KeyboardInterrupt

            signal.signal(signal.SIGTERM, cancel)
        return self
