from __future__ import annotations

from pathlib import Path

from llm_router.audio import (
    AudioResponseFormat,
    ChunkingStrategy,
    TimestampGranularity,
    TranscriptionResult,
    build_transcription_request,
)
from llm_router.model import parse_model
from llm_router.providers import get_provider
from llm_router.providers.base import AudioTranscriptionProvider


def transcribe_audio(
    model: str,
    audio_path: str | Path,
    *,
    language: str | None = None,
    prompt: str | None = None,
    response_format: AudioResponseFormat | None = None,
    timestamp_granularities: tuple[TimestampGranularity, ...] = (),
    chunking_strategy: ChunkingStrategy | None = None,
    temperature: float | None = None,
) -> TranscriptionResult:
    """Route a local audio file to a provider that supports transcription.

    The model string follows the same ``provider:model`` convention as chat and
    JSON calls.  Unsupported providers fail explicitly instead of attempting to
    coerce audio into a text chat request.  The result keeps the provider's
    full response, not only the transcript string.
    """
    spec = parse_model(model)
    provider = get_provider(spec)
    if not isinstance(provider, AudioTranscriptionProvider):
        raise ValueError(
            f"Audio transcription is not supported by provider {spec.provider!r}. "
            "Use an audio-capable model/provider."
        )
    request = build_transcription_request(
        audio_path,
        language=language,
        prompt=prompt,
        response_format=response_format,
        timestamp_granularities=timestamp_granularities,
        chunking_strategy=chunking_strategy,
        temperature=temperature,
    )
    return provider.transcribe_audio(request)
