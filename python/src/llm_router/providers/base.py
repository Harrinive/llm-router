from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from llm_router.audio import TranscriptionRequest, TranscriptionResult
from llm_router.messages import ChatMessage


class LLMProvider(Protocol):
    def complete_chat(self, messages: Sequence[ChatMessage], *, max_tokens: int) -> str: ...

    def complete_json(self, user_parts: Sequence[str], *, system_prompt: str) -> str: ...


@runtime_checkable
class AudioTranscriptionProvider(Protocol):
    """Optional provider capability for file-based speech-to-text."""

    def transcribe_audio(self, request: TranscriptionRequest) -> TranscriptionResult: ...
