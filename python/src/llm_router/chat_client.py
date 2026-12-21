from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence

from llm_router.json_client import resolve_api_key
from llm_router.messages import ChatMessage, ChatResult, StreamEvent, ToolDefinition
from llm_router.model import ModelSpec, normalize_backend, parse_model
from llm_router.providers import get_provider
from llm_router.providers.base import LLMProvider


def _parse_model_params(raw: str | None) -> list[dict[str, str]]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    params: list[dict[str, str]] = []
    for item in parsed:
        if isinstance(item, dict) and "id" in item and "value" in item:
            params.append({"id": str(item["id"]), "value": str(item["value"])})
    return params


class ChatCompletionClient(ABC):
    @abstractmethod
    def complete(self, messages: Sequence[ChatMessage], *, max_tokens: int) -> str:
        """Generate assistant text from chat messages."""


class ProviderChatClient(ChatCompletionClient):
    def __init__(self, provider: LLMProvider) -> None:
        self._provider = provider

    def complete(self, messages: Sequence[ChatMessage], *, max_tokens: int) -> str:
        return self._provider.complete_chat(messages, max_tokens=max_tokens)

    def complete_turn(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int = 2048,
        tools: Sequence[ToolDefinition] = (),
        temperature: float | None = None,
    ) -> ChatResult:
        return self._provider.complete_chat_turn(
            messages,
            max_tokens=max_tokens,
            tools=tools,
            temperature=temperature,
        )

    def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int = 2048,
        tools: Sequence[ToolDefinition] = (),
        temperature: float | None = None,
    ) -> Iterator[StreamEvent]:
        return self._provider.stream_chat(
            messages,
            max_tokens=max_tokens,
            tools=tools,
            temperature=temperature,
        )


def complete_chat_turn(
    model: str,
    messages: Sequence[ChatMessage],
    *,
    max_tokens: int = 2048,
    tools: Sequence[ToolDefinition] = (),
    temperature: float | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> ChatResult:
    spec = parse_model(model)
    provider = get_provider(spec, base_url=base_url, api_key=api_key)
    return provider.complete_chat_turn(
        messages,
        max_tokens=max_tokens,
        tools=tools,
        temperature=temperature,
    )


def stream_chat(
    model: str,
    messages: Sequence[ChatMessage],
    *,
    max_tokens: int = 2048,
    tools: Sequence[ToolDefinition] = (),
    temperature: float | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> Iterator[StreamEvent]:
    spec = parse_model(model)
    provider = get_provider(spec, base_url=base_url, api_key=api_key)
    return provider.stream_chat(
        messages,
        max_tokens=max_tokens,
        tools=tools,
        temperature=temperature,
    )


def create_chat_client(
    *,
    backend: str | None = None,
    model: str | None = None,
    model_params: Sequence[Mapping[str, str]] | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> ProviderChatClient | None:
    """Build a chat client for the configured backend, or None if API key missing."""
    resolved_backend = normalize_backend(backend or os.environ.get("AI_BACKEND", "cursor"))
    if resolved_backend is None:
        return None

    resolved_model = model or os.environ.get("AI_MODEL", "composer-2.5")
    resolved_params = list(model_params or _parse_model_params(os.environ.get("AI_MODEL_PARAMS")))

    if not (api_key or resolve_api_key(resolved_backend)):
        return None

    spec = ModelSpec(provider=resolved_backend, model_id=resolved_model)
    provider = get_provider(
        spec,
        model_params=resolved_params,
        base_url=base_url,
        api_key=api_key,
    )
    return ProviderChatClient(provider)
