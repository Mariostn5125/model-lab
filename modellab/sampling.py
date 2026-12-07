"""Validated, explicitly supplied sampling settings for generation requests."""

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
import re
from modellab.errors import UserError


Scalar = str | int | float
SAMPLERS = ("temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty", "frequency_penalty",
            "max_tokens")
# Extra options can tune the engine request. Transport, input, and scoring
# fields are controlled separately by the runner.
_RESERVED = {
    *SAMPLERS, "model", "messages", "stream", "stream_options", "n", "tools",
    "tool_choice", "cache_prompt", "seed", "response_format", "api_key",
    "authorization", "base_url", "endpoint", "headers", "url",
    "api_token", "auth_token", "access_token", "bearer_token", "token",
}


def _bounded(value: object, low: float, high: float, *, integer: bool = False) -> bool:
    return type(value) in ((int,) if integer else (int, float)) and low <= value <= high


def engine_options(value: object) -> dict[str, Scalar]:
    if not isinstance(value, dict) or len(value) > 64:
        raise UserError("invalid extra engine options")
    for key, item in value.items():
        if (not isinstance(key, str) or re.fullmatch(r"[a-z][a-z0-9_]{0,63}", key) is None
                or key in _RESERVED or any(part in key for part in ("secret", "password", "credential", "api_key"))
                or not (isinstance(item, str) and len(item) <= 1024
                        or type(item) is int and abs(item) <= 2**63 - 1
                        or type(item) is float and math.isfinite(item))):
            raise UserError("invalid extra engine option")
    return dict(value)


def sampler_values(value: Mapping[str, object]) -> dict[str, int | float]:
    bounds = {"temperature": (0, 2), "top_p": (0, 1), "min_p": (0, 1),
              "top_k": (0, 2**31 - 1), "repeat_penalty": (0, 100), "max_tokens": (1, 65536),
              "presence_penalty": (-2, 2), "frequency_penalty": (-2, 2)}
    if any(key not in bounds or not _bounded(item, *bounds[key], integer=key in ("top_k", "max_tokens"))
           or key == "repeat_penalty" and item == 0 for key, item in value.items()):
        raise UserError("invalid sampler setting")
    return dict(value)


@dataclass(frozen=True)
class Sampling:
    settings: dict[str, int | float] = field(default_factory=dict)
    extra: dict[str, Scalar] = field(default_factory=dict, repr=False)

    def validate(self) -> None:
        sampler_values(self.settings)
        engine_options(self.extra)

    def payload(self) -> dict[str, Scalar]:
        # The runner handles the output cap separately before it budgets context.
        return {**self.extra, **{key: value for key, value in self.settings.items() if key != "max_tokens"}}
