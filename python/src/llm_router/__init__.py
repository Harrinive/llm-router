"""Multi-provider LLM gateway (Cursor, OpenAI, Anthropic, Gemini, DeepSeek, OpenRouter, OpenAI-compatible)."""
from llm_router.audio import TranscriptionRequest, TranscriptionResult
from llm_router.chat_client import (
    ChatCompletionClient,
    ProviderChatClient,
    complete_chat_turn,
    create_chat_client,
    stream_chat,
)
from llm_router.json_client import call_llm_json, make_json_payload_prompt, resolve_api_key
from llm_router.messages import (
    ChatMessage,
    ChatResult,
    DoneEvent,
    ReasoningDeltaEvent,
    StreamEvent,
    TextDeltaEvent,
    ToolCall,
    ToolCallEvent,
    ToolDefinition,
)
from llm_router.model import (
    ModelSpec,
    Provider,
    format_model,
    format_model_log,
    normalize_backend,
    parse_model,
)
from llm_router.prompts import DEFAULT_JSON_SYSTEM_PROMPT
from llm_router.schema import validate_items_output
from llm_router.transcription import transcribe_audio

__all__ = [
    "ChatCompletionClient",
    "ChatMessage",
    "ChatResult",
    "DEFAULT_JSON_SYSTEM_PROMPT",
    "DoneEvent",
    "ModelSpec",
    "Provider",
    "ProviderChatClient",
    "ReasoningDeltaEvent",
    "StreamEvent",
    "TextDeltaEvent",
    "ToolCall",
    "ToolCallEvent",
    "ToolDefinition",
    "TranscriptionRequest",
    "TranscriptionResult",
    "call_llm_json",
    "complete_chat_turn",
    "create_chat_client",
    "format_model",
    "format_model_log",
    "make_json_payload_prompt",
    "normalize_backend",
    "parse_model",
    "resolve_api_key",
    "stream_chat",
    "transcribe_audio",
    "validate_items_output",
]
