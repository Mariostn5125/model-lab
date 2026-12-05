"""Managed 1Cat-vLLM launcher; only advertised serve options are emitted."""

from dataclasses import asdict, dataclass, fields, replace
import json
import math
from pathlib import Path
import re
import subprocess
from time import monotonic, sleep

from modellab.domain import HardwareProfile
from modellab.engines.base import Support
from modellab.engines.llama_cpp import (
    LlamaCppAdapter, ServerSettings, ServerError, LaunchCode, MODEL_ID, LOOPBACK,
    _digest, _environment, _local_file,
)
from modellab.engines.openai import DEFAULT_CAPABILITIES, EndpointCapabilities
from modellab.engines.gpu_probe import command_output
from modellab.engines.strata import ForkConfig, ForkGuard, help_blocks


@dataclass(frozen=True)
class VLLMSettings:
    gpu_memory_utilization: float | None = None
    tensor_parallel_size: int | None = None
    kv_cache_dtype: str | None = None
    tool_call_parser: str | None = None

    def __post_init__(self) -> None:
        value = self.gpu_memory_utilization
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1):
            raise ValueError("invalid_gpu_memory_utilization")
        value = self.tensor_parallel_size
        if value is not None and (type(value) is not int or not 1 <= value <= 64):
            raise ValueError("invalid_tensor_parallel_size")
        for value in (self.kv_cache_dtype, self.tool_call_parser):
            if value is not None and (not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value) is None):
                raise ValueError("invalid_serve_option_value")


@dataclass(frozen=True)
class VLLMCapabilities(EndpointCapabilities):
    gpu_memory_utilization: Support = Support.UNSUPPORTED
    tensor_parallel_size: Support = Support.UNSUPPORTED
    kv_cache_dtype: Support = Support.UNSUPPORTED


class OneCatVLLMAdapter(ForkGuard, LlamaCppAdapter):
    family = "onecat_vllm"
    option_names = {
        "model": ("--model",), "context": ("--max-model-len",), "host": ("--host",), "port": ("--port",),
        "alias": ("--served-model-name",), "gpu_memory": ("--gpu-memory-utilization",),
        "tensor_parallel": ("--tensor-parallel-size",), "kv_dtype": ("--kv-cache-dtype",),
        "spec_config": ("--speculative-config",), "tool_parser": ("--tool-call-parser",),
        "auto_tools": ("--enable-auto-tool-choice",),
    }

    def __init__(self, binary: Path, model: Path, *, fork_config: ForkConfig, settings: ServerSettings = ServerSettings(),
                 serve_settings: VLLMSettings = VLLMSettings(), nvidia_smi: Path | str = "nvidia-smi",
                 profile: HardwareProfile | None = None,
                 probe_timeout: float = 5, ready_timeout: float = 120, request_timeout: float = 30,
                 stream_usage: bool = False) -> None:
        if not isinstance(settings, ServerSettings) or not isinstance(serve_settings, VLLMSettings) or type(stream_usage) is not bool:
            raise ServerError(LaunchCode.INVALID_SETTINGS)
        for timeout in (probe_timeout, ready_timeout, request_timeout):
            if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 3600:
                raise ServerError(LaunchCode.INVALID_SETTINGS)
        if (settings.n_gpu_layers is not None or settings.tensor_split or settings.expert_offload != "none"
                or settings.key_cache_type is not None or settings.value_cache_type is not None or settings.flash_attention is not None):
            raise ServerError(LaunchCode.UNSUPPORTED_OPTION, "llama_only_settings")
        self.binary = _local_file(binary)
        try:
            self.model = Path(model).resolve(strict=True)
            if not self.model.is_file() and not self.model.is_dir():
                raise ValueError
        except (OSError, ValueError, RuntimeError):
            raise ServerError(LaunchCode.INVALID_SETTINGS) from None
        self.settings, self.serve_settings = settings, serve_settings
        self.seed, self.model_id = settings.seed, MODEL_ID
        self.ready_timeout, self.request_timeout = ready_timeout, request_timeout
        self._closed, self._signal_handler, self.last_error = False, None, None
        self._process, self._client, self._active = None, None, None
        self._launch_count, self._modes_used = 0, set()
        self._init_guard(self.binary, fork_config, nvidia_smi, profile, probe_timeout)
        self.binary_sha256 = self.build_info["binary_sha256"]
        self.version, self.revision = self.build_info["version"], self.build_info["revision"]
        root_help = command_output([str(self.binary), "--help"], probe_timeout)
        if re.search(r"\bserve\b", root_help) is None:
            raise ServerError(LaunchCode.UNSUPPORTED_OPTION, "serve_subcommand")
        serve_help = command_output([str(self.binary), "serve", "--help"], probe_timeout)
        self._help = help_blocks(serve_help)
        self._flags = {key: next((name for name in candidates if name in self._help), None)
                       for key, candidates in self.option_names.items()}
        # Positional model is accepted only with an explicit argument declaration.
        self._positional_model = bool(re.search(r"(?m)^\s+(?:model_tag|model)\s{2,}\S", serve_help))
        supported = lambda name: Support.SUPPORTED if self._flags[name] else Support.UNSUPPORTED
        self._capabilities = VLLMCapabilities(
            **{item.name: getattr(DEFAULT_CAPABILITIES, item.name) for item in fields(DEFAULT_CAPABILITIES)
               if item.name not in ("mtp_control", "tool_calls", "usage_counts")},
            mtp_control=Support.SUPPORTED if self._mtp_supported() else Support.UNSUPPORTED,
            tool_calls=Support.SUPPORTED if serve_settings.tool_call_parser and self._flags["auto_tools"] else Support.UNSUPPORTED,
            usage_counts=Support.SUPPORTED if stream_usage else Support.UNKNOWN,
            disable_prompt_cache=Support.UNSUPPORTED, gpu_memory_utilization=supported("gpu_memory"),
            tensor_parallel_size=supported("tensor_parallel"), kv_cache_dtype=supported("kv_dtype"),
        )
        self.build_arguments(1)

    def _mtp_supported(self) -> bool:
        return all(self._advertises("spec_config", word) for word in ("method", "mtp", "num_speculative_tokens", "null"))

    def build_arguments(self, port: int, *, mtp_enabled: bool | None = None, speculative_tokens: int | None = None) -> list[str]:
        if type(port) is not int or not 1 <= port <= 65535 or (mtp_enabled is not None and type(mtp_enabled) is not bool):
            raise ServerError(LaunchCode.INVALID_SETTINGS)
        if speculative_tokens is not None and (type(speculative_tokens) is not int or not 1 <= speculative_tokens <= 1024):
            raise ServerError(LaunchCode.INVALID_SETTINGS)
        args = [str(self.binary), "serve"]
        args += [str(self.model)] if self._positional_model else [self._flag("model"), str(self.model)]
        args += [self._flag("context"), str(self.settings.context_size), self._flag("host"), LOOPBACK,
                 self._flag("port"), str(port), self._flag("alias"), MODEL_ID]
        for flag, value in (("gpu_memory", self.serve_settings.gpu_memory_utilization),
                            ("tensor_parallel", self.serve_settings.tensor_parallel_size), ("kv_dtype", self.serve_settings.kv_cache_dtype)):
            if value is not None:
                if flag == "kv_dtype" and not self._advertises(flag, value):
                    raise ServerError(LaunchCode.UNSUPPORTED_OPTION, "kv_cache_dtype_value")
                args += [self._flag(flag), str(value)]
        if self.serve_settings.tool_call_parser is not None:
            if not self._advertises("tool_parser", self.serve_settings.tool_call_parser):
                raise ServerError(LaunchCode.UNSUPPORTED_OPTION, "tool_parser_value")
            args += [self._flag("auto_tools"), self._flag("tool_parser"), self.serve_settings.tool_call_parser]
        if mtp_enabled is not None:
            if not self._mtp_supported():
                raise ServerError(LaunchCode.UNSUPPORTED_OPTION, "mtp_config_schema")
            value = {"method": "mtp", "num_speculative_tokens": speculative_tokens or self.settings.speculative_tokens} if mtp_enabled else None
            args += [self._flag("spec_config"), json.dumps(value, separators=(",", ":"))]
        return args

    def start(self, *, mtp_enabled: bool | None = None, speculative_tokens: int | None = None) -> None:
        if self._closed:
            raise ServerError(LaunchCode.CLOSED)
        if not self.verify_v100().ok:
            raise ServerError(LaunchCode.UNSUPPORTED_OPTION, "v100_preflight_not_verified")
        if (self.serve_settings.tensor_parallel_size is not None
                and self.serve_settings.tensor_parallel_size > len(self.v100_check.inventory.devices)):
            raise ServerError(LaunchCode.UNSUPPORTED_OPTION, "tensor_parallel_exceeds_visible_devices")
        active = (mtp_enabled, speculative_tokens or self.settings.speculative_tokens)
        if self._process is not None and self._process.poll() is None and self._active == active:
            return
        self._shutdown()
        if _digest(self.binary) != self.binary_sha256:
            raise ServerError(LaunchCode.BINARY_CHANGED)
        port = self._free_port()
        argv = self.build_arguments(port, mtp_enabled=mtp_enabled, speculative_tokens=speculative_tokens)
        environment = {**_environment(), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        try:
            self._process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                             stderr=subprocess.DEVNULL, shell=False, start_new_session=True, env=environment)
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
            from modellab.benchmark import SpeedEndpoint
            self._client = SpeedEndpoint(f"http://{LOOPBACK}:{port}", "", seed=self.seed, engine_style="openai",
                                         timeout_seconds=self.request_timeout, max_request_bytes=8 * 1024 * 1024,
                                         capabilities=replace(DEFAULT_CAPABILITIES, usage_counts=self.capabilities.usage_counts))
            self._active = active
            self._modes_used.add("uncontrolled" if mtp_enabled is None else "on" if mtp_enabled else "off")
        except BaseException as error:
            self._shutdown()
            if isinstance(error, OSError):
                raise ServerError(LaunchCode.START_FAILED) from None
            raise

    def tokenize(self, text: str) -> int | None:
        # No llama.cpp-specific tokenizer request is substituted on an unknown
        # vLLM build. The benchmark labels input length unverified.
        return None

    def provenance(self) -> dict[str, object]:
        values = super().provenance()
        values["serve_settings"] = asdict(self.serve_settings)
        values["downloads"] = "offline_environment_requested"
        return values
