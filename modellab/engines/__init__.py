"""Engine adapters with explicit capabilities and sanitized error results."""

from modellab.engines.base import (
    Capabilities, EngineAdapter, ErrorCode, Feature, FinishReason, GenerationRequest,
    GenerationResponse, Message, PreflightResult, Support, Timings, TokenCounts,
    ToolCall, ToolDefinition,
)
from modellab.engines.openai import OpenAIAdapter
from modellab.engines.llama_cpp import LlamaCppAdapter, ServerSettings, ServerError
from modellab.engines.ik_llama_cpp import IkLlamaCppAdapter

__all__ = [
    "Capabilities", "EngineAdapter", "ErrorCode", "Feature", "FinishReason",
    "GenerationRequest", "GenerationResponse", "Message", "PreflightResult",
    "Support", "Timings", "TokenCounts", "ToolCall", "ToolDefinition", "OpenAIAdapter",
    "LlamaCppAdapter", "IkLlamaCppAdapter", "ServerSettings", "ServerError",
]
