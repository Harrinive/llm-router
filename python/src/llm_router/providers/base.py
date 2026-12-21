from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Protocol, runtime_checkable

from llm_router.audio import TranscriptionRequest, TranscriptionResult
from llm_router.messages import ChatMessage, ChatResult, StreamEvent, ToolDefinition


class LLMProvider(Protocol):
    def complete_chat(self, messages: Sequence[ChatMessage], *, max_tokens: int) -> str: ...

    def complete_chat_turn(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int = 2048,
        tools: Sequence[ToolDefinition] = (),
        temperature: float | None = None,
    ) -> ChatResult: ...

    def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int = 2048,
        tools: Sequence[ToolDefinition] = (),
        temperature: float | None = None,
    ) -> Iterator[StreamEvent]: ...

    def complete_json(self, user_parts: Sequence[str], *, system_prompt: str) -> str: ...


@runtime_checkable
class AudioTranscriptionProvider(Protocol):
    """Optional provider capability for file-based speech-to-text."""

    def transcribe_audio(self, request: TranscriptionRequest) -> TranscriptionResult: ...
