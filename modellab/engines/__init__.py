"""Engine adapters with explicit capabilities and sanitized error results."""

from modellab.engines.base import (
    Capabilities, EngineAdapter, ErrorCode, Feature, FinishReason, GenerationRequest,
    GenerationResponse, Message, PreflightResult, Support, Timings, TokenCounts,
    ToolCall, ToolDefinition,
)
from modellab.engines.openai import OpenAIAdapter

__all__ = [
    "Capabilities", "EngineAdapter", "ErrorCode", "Feature", "FinishReason",
    "GenerationRequest", "GenerationResponse", "Message", "PreflightResult",
    "Support", "Timings", "TokenCounts", "ToolCall", "ToolDefinition", "OpenAIAdapter",
]
