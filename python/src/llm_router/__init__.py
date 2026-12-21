"""Multi-provider LLM gateway (Cursor, OpenAI, Anthropic).

Node sibling: create-playlist-web ``apps/api/src/llm-router/`` — same model
slugs and env vars; see that package's README and toolbox ``packages/llm-router/README.md``.
"""
from llm_router.chat_client import ChatCompletionClient, ProviderChatClient, create_chat_client
from llm_router.audio import TranscriptionRequest, TranscriptionResult
from llm_router.messages import ChatMessage
from llm_router.json_client import call_llm_json, make_json_payload_prompt, resolve_api_key
from llm_router.model import ModelSpec, format_model, format_model_log, normalize_backend, parse_model
from llm_router.prompts import DEFAULT_JSON_SYSTEM_PROMPT
from llm_router.schema import validate_items_output
from llm_router.transcription import transcribe_audio

__all__ = [
    "ChatCompletionClient",
    "ChatMessage",
    "ProviderChatClient",
    "TranscriptionRequest",
    "TranscriptionResult",
    "DEFAULT_JSON_SYSTEM_PROMPT",
    "ModelSpec",
    "call_llm_json",
    "create_chat_client",
    "format_model",
    "format_model_log",
    "make_json_payload_prompt",
    "normalize_backend",
    "parse_model",
    "resolve_api_key",
    "transcribe_audio",
    "validate_items_output",
]
