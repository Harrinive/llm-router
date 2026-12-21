from __future__ import annotations

from unittest.mock import patch

import pytest

from llm_router import TranscriptionResult, transcribe_audio
from llm_router.audio import transcription_result_from_response


class _AudioProvider:
    def __init__(self) -> None:
        self.request = None

    def transcribe_audio(self, request) -> TranscriptionResult:
        self.request = request
        return TranscriptionResult(text="text", payload={"text": "text"})


def test_transcribe_audio_routes_request_to_audio_provider(tmp_path) -> None:
    audio = tmp_path / "call.mp3"
    audio.write_bytes(b"audio")
    provider = _AudioProvider()

    with patch("llm_router.transcription.get_provider", return_value=provider):
        result = transcribe_audio("openai:gpt-transcribe", audio, language="zh")

    assert result == TranscriptionResult(text="text", payload={"text": "text"})

    request = provider.request
    assert request is not None
    assert request.audio_path == audio
    assert request.language == "zh"


def test_transcribe_audio_rejects_provider_without_audio_capability(tmp_path) -> None:
    audio = tmp_path / "call.mp3"
    audio.write_bytes(b"audio")

    with patch("llm_router.transcription.get_provider", return_value=object()):
        with pytest.raises(ValueError, match="not supported"):
            transcribe_audio("anthropic:claude-sonnet-4-6", audio)


def test_transcription_result_keeps_plain_text_body() -> None:
    result = transcription_result_from_response("  hello  ")

    assert result.text == "hello"
    assert result.payload == {"text": "  hello  "}


def test_transcription_result_keeps_every_structured_field() -> None:
    class _Segment:
        def model_dump(self, mode: str = "python", **_: object) -> dict:
            assert mode == "json"
            return {"speaker": "A", "start": 0.0, "end": 1.2, "text": "你好", "extra": True}

    class _Response:
        def model_dump(self, mode: str = "python", **_: object) -> dict:
            assert mode == "json"
            return {
                "task": "transcribe",
                "duration": 1.25,
                "text": " 你好 ",
                "segments": [_Segment()],
                "usage": {"type": "duration", "seconds": 2, "input_tokens": None},
            }

    result = transcription_result_from_response(_Response())

    assert result.text == "你好"
    assert result.payload == {
        "task": "transcribe",
        "duration": 1.25,
        "text": " 你好 ",
        "segments": [{"speaker": "A", "start": 0.0, "end": 1.2, "text": "你好", "extra": True}],
        "usage": {"type": "duration", "seconds": 2, "input_tokens": None},
    }


def test_transcription_result_rejects_empty_response() -> None:
    with pytest.raises(ValueError, match="did not include text"):
        transcription_result_from_response("   ")
