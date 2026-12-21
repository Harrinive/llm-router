from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal


AudioResponseFormat = Literal["json", "text", "srt", "verbose_json", "vtt", "diarized_json"]
TimestampGranularity = Literal["word", "segment"]
ChunkingStrategy = Literal["auto"] | dict[str, int | str]


@dataclass(frozen=True)
class TranscriptionRequest:
    """A provider-neutral request to turn one local audio file into text.

    ``audio_path`` is deliberately a path rather than a provider SDK file object so
    callers do not have to import a particular provider.  Providers open it for
    each attempt, which also makes retries safe for one-shot file streams.
    """

    audio_path: Path
    language: str | None = None
    prompt: str | None = None
    response_format: AudioResponseFormat | None = None
    timestamp_granularities: tuple[TimestampGranularity, ...] = ()
    chunking_strategy: ChunkingStrategy | None = None
    temperature: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "audio_path", Path(self.audio_path))


@dataclass(frozen=True)
class TranscriptionResult:
    """Transcript text plus the provider's full response.

    ``text`` is the transcript with surrounding whitespace removed, for callers
    that only need the words. ``payload`` is the complete JSON-compatible
    response: plain-text formats are stored as ``{"text": <original string>}``,
    and structured formats keep every returned field, including segments,
    speaker labels, timestamps, and usage. ``payload`` is not trimmed.
    """

    text: str
    payload: dict[str, Any]


def transcription_result_from_response(response: Any) -> TranscriptionResult:
    """Keep a provider transcription response instead of discarding its fields.

    String bodies (``text``, ``srt``, ``vtt``) are wrapped as
    ``{"text": <original string>}``. SDK objects are serialized with
    ``model_dump(mode="json")`` or ``to_dict()`` so nested fields stay in
    ``payload``.
    """
    if isinstance(response, str):
        if not response.strip():
            raise ValueError("Transcription response did not include text")
        return TranscriptionResult(text=response.strip(), payload={"text": response})

    mapping = _mapping_from_response(response)
    if mapping is None:
        text = getattr(response, "text", None)
        if not isinstance(text, str):
            raise ValueError("Transcription response could not be read")
        mapping = {"text": text}

    payload = _json_ready(mapping)
    raw_text = payload.get("text")
    text = raw_text.strip() if isinstance(raw_text, str) else ""
    if not text and not _payload_has_transcript(payload):
        raise ValueError("Transcription response did not include text")
    return TranscriptionResult(text=text, payload=payload)


def _mapping_from_response(response: Any) -> dict[str, Any] | None:
    """Return a dict view of a structured transcription response, if it has one."""
    if isinstance(response, dict):
        return response
    dump_json = getattr(response, "model_dump", None)
    if callable(dump_json):
        dumped = _call_model_dump(dump_json)
        if isinstance(dumped, dict):
            return dumped
    to_dict = getattr(response, "to_dict", None)
    if callable(to_dict):
        dumped = to_dict()
        if isinstance(dumped, dict):
            return dumped
    return None


def _call_model_dump(dump_json: Any) -> Any:
    """Serialize with JSON aliases when the SDK accepts those arguments."""
    try:
        return dump_json(mode="json", by_alias=True, exclude_none=False)
    except TypeError:
        try:
            return dump_json(mode="json")
        except TypeError:
            return dump_json()


def _json_ready(value: Any) -> Any:
    """Turn nested SDK objects into plain JSON values without dropping keys."""
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    mapping = _mapping_from_response(value)
    if mapping is not None:
        return {str(key): _json_ready(item) for key, item in mapping.items()}
    raise ValueError("Transcription response contained a value that could not be read")


def _payload_has_transcript(payload: dict[str, Any]) -> bool:
    """True when segment or word entries still contain transcript text."""
    for key in ("segments", "words"):
        items = payload.get(key)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            for field in ("text", "word"):
                value = item.get(field)
                if isinstance(value, str) and value.strip():
                    return True
    return False


def build_transcription_request(
    audio_path: str | Path,
    *,
    language: str | None = None,
    prompt: str | None = None,
    response_format: AudioResponseFormat | None = None,
    timestamp_granularities: tuple[TimestampGranularity, ...] = (),
    chunking_strategy: ChunkingStrategy | None = None,
    temperature: float | None = None,
) -> TranscriptionRequest:
    """Normalize public transcription inputs into a provider-neutral request."""
    return TranscriptionRequest(
        audio_path=Path(audio_path),
        language=language,
        prompt=prompt,
        response_format=response_format,
        timestamp_granularities=timestamp_granularities,
        chunking_strategy=chunking_strategy,
        temperature=temperature,
    )
