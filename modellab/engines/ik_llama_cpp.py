"""ik_llama.cpp's explicitly enumerated server option dialect.

Flags are chosen from this table only. In particular its unary flash-attention
switch must never receive llama.cpp's on/off/auto argument. New fork spellings
require a reviewed rule; a similar upstream flag is not an implicit fallback.
"""

from modellab.engines.llama_cpp import LlamaCppAdapter, LaunchCode, ServerError


class IkLlamaCppAdapter(LlamaCppAdapter):
    family = "ik_llama.cpp"
    option_names = {
        "model": ("-m", "--model"), "context": ("-c", "--ctx-size"),
        "gpu_layers": ("-ngl", "--n-gpu-layers"), "tensor_split": ("-ts", "--tensor-split"),
        "override_tensor": ("-ot", "--override-tensor"), "cpu_moe": ("--cpu-moe",),
        "key_cache": ("-ctk", "--cache-type-k"), "value_cache": ("-ctv", "--cache-type-v"),
        "flash": ("-fa", "--flash-attn"), "no_flash": ("--no-flash-attn",),
        "spec_type": ("--spec-type",), "draft_max": ("--draft-max",),
        "host": ("--host",), "port": ("--port",), "alias": ("--alias",), "jinja": ("--jinja",),
    }

    def _flash_args(self) -> list[str]:
        mode = self.settings.flash_attention
        if mode is None:
            return []
        flag = self._flag("flash")
        # Reject the upstream value-taking dialect even if a fork happens to
        # publish it under a familiar flag; it needs its own explicit rule.
        if any(self._advertises("flash", value) for value in ("on", "off", "auto")):
            raise ServerError(LaunchCode.UNSUPPORTED_OPTION, "flash_attention_dialect")
        if mode == "on":
            return [flag]
        if mode == "off" and self._flags["no_flash"]:
            return [self._flags["no_flash"]]
        raise ServerError(LaunchCode.UNSUPPORTED_OPTION, "flash_attention_mode")
