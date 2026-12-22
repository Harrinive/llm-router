from __future__ import annotations

import io
import json
import urllib.error
from unittest.mock import patch

import pytest

from llm_router.messages import (
    ChatMessage,
    ChatResult,
    DoneEvent,
    TextDeltaEvent,
    ToolCall,
    ToolCallEvent,
    ToolDefinition,
)
from llm_router.model import ModelSpec
from llm_router.providers.gemini import GeminiProvider


class _FakeHTTPResponse:
    def __init__(self, body: bytes) -> None:
        self._buf = io.BytesIO(body)
        self.closed = False

    def read(self) -> bytes:
        return self._buf.read()

    def __iter__(self):
        return iter(self._buf)

    def close(self) -> None:
        self.closed = True


def _headers_lower(request) -> dict[str, str]:
    return {k.lower(): v for k, v in request.header_items()}


def test_gemini_complete_chat_uses_header_key_and_not_query_string() -> None:
    provider = GeminiProvider(ModelSpec("gemini", "gemini-2.5-flash"))
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["req"] = req
        captured["timeout"] = timeout
        body = {
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": "  Hello from Gemini  "}]},
                    "finishReason": "STOP",
                }
            ]
        }
        return _FakeHTTPResponse(json.dumps(body).encode("utf-8"))

    with patch.dict("os.environ", {"GOOGLE_API_KEY": "secret-google-key"}, clear=True):
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            with patch("llm_router.providers.gemini.call_with_timeout", side_effect=lambda fn, **_: fn()):
                with patch("llm_router.providers.gemini.retry_with_backoff", side_effect=lambda fn, **_: fn()):
                    text = provider.complete_chat(
                        [
                            ChatMessage("system", "Be concise."),
                            ChatMessage("user", "Say hello"),
                        ],
                        max_tokens=128,
                    )

    assert text == "Hello from Gemini"
    req = captured["req"]
    assert req.full_url == (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    )
    assert "secret-google-key" not in req.full_url
    assert "key=" not in req.full_url
    headers = _headers_lower(req)
    assert headers["x-goog-api-key"] == "secret-google-key"
    assert headers["content-type"] == "application/json"

    sent = json.loads(req.data.decode("utf-8"))
    assert sent["systemInstruction"] == {"parts": [{"text": "Be concise."}]}
    assert sent["contents"] == [{"role": "user", "parts": [{"text": "Say hello"}]}]
    assert sent["generationConfig"] == {"maxOutputTokens": 128}


def test_gemini_complete_json_sets_json_mime_type() -> None:
    provider = GeminiProvider(ModelSpec("gemini", "gemini-2.5-flash"))
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["req"] = req
        body = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {"thought": True, "text": "thinking..."},
                            {"text": '{"items": [1, 2]}'},
                        ],
                    },
                    "finishReason": "STOP",
                }
            ]
        }
        return _FakeHTTPResponse(json.dumps(body).encode("utf-8"))

    with patch.dict("os.environ", {"GEMINI_API_KEY": "gem-key"}, clear=True):
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            with patch("llm_router.providers.gemini.call_with_timeout", side_effect=lambda fn, **_: fn()):
                with patch("llm_router.providers.gemini.retry_with_backoff", side_effect=lambda fn, **_: fn()):
                    out = provider.complete_json(["part1", "part2"], system_prompt="JSON only")

    assert out == '{"items": [1, 2]}'
    sent = json.loads(captured["req"].data.decode("utf-8"))
    assert sent["systemInstruction"] == {"parts": [{"text": "JSON only"}]}
    assert sent["contents"] == [{"role": "user", "parts": [{"text": "part1\n\npart2"}]}]
    assert sent["generationConfig"] == {"responseMimeType": "application/json"}


def test_gemini_complete_chat_turn_tool_calling_and_tool_history() -> None:
    provider = GeminiProvider(ModelSpec("gemini", "gemini-2.5-pro"), api_key="explicit-gem-key")
    weather_tool = ToolDefinition(
        name="get_weather",
        description="Get weather for a city.",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    )
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["req"] = req
        body = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {"text": "Checking weather."},
                            {"functionCall": {"name": "get_weather", "args": {"city": "Boston"}}},
                        ],
                    },
                    "finishReason": "STOP",
                }
            ]
        }
        return _FakeHTTPResponse(json.dumps(body).encode("utf-8"))

    history = [
        ChatMessage("user", "Compare Tokyo and Boston weather"),
        ChatMessage(
            "assistant",
            "",
            tool_calls=(ToolCall(id="call_prev", name="get_weather", arguments={"city": "Tokyo"}),),
        ),
        ChatMessage("tool", '{"temp_c": 22}', tool_call_id="call_prev"),
    ]

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        with patch("llm_router.providers.gemini.call_with_timeout", side_effect=lambda fn, **_: fn()):
            with patch("llm_router.providers.gemini.retry_with_backoff", side_effect=lambda fn, **_: fn()):
                result = provider.complete_chat_turn(
                    history,
                    max_tokens=512,
                    tools=[weather_tool],
                    temperature=0.2,
                )

    assert result == ChatResult(
        text="Checking weather.",
        tool_calls=(ToolCall(id="call_0", name="get_weather", arguments={"city": "Boston"}),),
        stop_reason="STOP",
    )

    sent = json.loads(captured["req"].data.decode("utf-8"))
    assert sent["tools"] == [
        {
            "functionDeclarations": [
                {
                    "name": "get_weather",
                    "description": "Get weather for a city.",
                    "parameters": weather_tool.parameters,
                }
            ]
        }
    ]
    assert sent["generationConfig"] == {"maxOutputTokens": 512, "temperature": 0.2}
    assert sent["contents"] == [
        {"role": "user", "parts": [{"text": "Compare Tokyo and Boston weather"}]},
        {
            "role": "model",
            "parts": [{"functionCall": {"name": "get_weather", "args": {"city": "Tokyo"}}}],
        },
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"name": "get_weather", "response": {"temp_c": 22}}}
            ],
        },
    ]


def test_gemini_stream_chat_parses_sse_text_and_tool_calls() -> None:
    provider = GeminiProvider(ModelSpec("gemini", "gemini-2.5-flash"))
    captured = {}
    sse_chunks = [
        {
            "candidates": [
                {"content": {"role": "model", "parts": [{"text": "Hello "}]}}
            ]
        },
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {"thought": True, "text": "secret"},
                            {"text": "world!"},
                            {"functionCall": {"id": "fc_1", "name": "ping", "args": {"host": "a"}}},
                        ],
                    },
                    "finishReason": "STOP",
                }
            ]
        },
    ]
    sse_payload = (
        "\r\n\r\n".join(f"data: {json.dumps(chunk)}" for chunk in sse_chunks)
        + "\r\n\r\ndata: [DONE]\r\n\r\n"
    ).encode("utf-8")
    fake_resp = _FakeHTTPResponse(sse_payload)

    def fake_urlopen(req, timeout=None):
        captured["req"] = req
        return fake_resp

    with patch.dict("os.environ", {"GEMINI_API_KEY": "sse-key"}, clear=True):
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            with patch("llm_router.providers.gemini.call_with_timeout", side_effect=lambda fn, **_: fn()):
                with patch("llm_router.providers.gemini.retry_with_backoff", side_effect=lambda fn, **_: fn()):
                    events = list(
                        provider.stream_chat([ChatMessage("user", "Hi")], max_tokens=256)
                    )

    req = captured["req"]
    assert req.full_url == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.5-flash:streamGenerateContent?alt=sse"
    )
    assert "sse-key" not in req.full_url
    assert _headers_lower(req)["x-goog-api-key"] == "sse-key"
    assert fake_resp.closed is True

    expected_tc = ToolCall(id="fc_1", name="ping", arguments={"host": "a"})
    assert events == [
        TextDeltaEvent(text="Hello "),
        TextDeltaEvent(text="world!"),
        ToolCallEvent(tool_call=expected_tc),
        DoneEvent(
            result=ChatResult(
                text="Hello world!",
                tool_calls=(expected_tc,),
                stop_reason="STOP",
            )
        ),
    ]


def test_gemini_missing_api_key_and_http_error() -> None:
    provider = GeminiProvider(ModelSpec("gemini", "gemini-2.5-flash"))
    with patch.dict("os.environ", {}, clear=True):
        with pytest.raises(RuntimeError, match="GEMINI_API_KEY or GOOGLE_API_KEY"):
            provider.complete_chat([ChatMessage("user", "Hi")], max_tokens=16)

    http_err = urllib.error.HTTPError(
        url="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
        code=403,
        msg="Forbidden",
        hdrs=None,
        fp=io.BytesIO(b'{"error":{"message":"invalid key"}}'),
    )
    with patch.dict("os.environ", {"GEMINI_API_KEY": "bad"}, clear=True):
        with patch("urllib.request.urlopen", side_effect=http_err):
            with patch("llm_router.providers.gemini.call_with_timeout", side_effect=lambda fn, **_: fn()):
                with patch("llm_router.providers.gemini.retry_with_backoff", side_effect=lambda fn, **_: fn()):
                    with pytest.raises(RuntimeError, match=r"Gemini API error \(403\)"):
                        provider.complete_chat([ChatMessage("user", "Hi")], max_tokens=16)


def test_gemini_retries_transient_failure_and_merges_consecutive_tool_messages() -> None:
    provider = GeminiProvider(
        ModelSpec("gemini", "models/gemini-2.5-flash"),
        base_url="https://gemini.proxy.test/v1beta/",
        api_key="proxy-key",
    )
    attempts = {"count": 0}
    captured = {}

    def flaky_urlopen(req, timeout=None):
        attempts["count"] += 1
        captured["req"] = req
        if attempts["count"] == 1:
            raise urllib.error.URLError("temporary network blip")
        body = {
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": "Both done."}]},
                    "finishReason": "STOP",
                }
            ]
        }
        return _FakeHTTPResponse(json.dumps(body).encode("utf-8"))

    history = [
        ChatMessage("user", "Check two cities"),
        ChatMessage(
            "assistant",
            "",
            tool_calls=(
                ToolCall(id="c1", name="weather", arguments={"city": "NYC"}),
                ToolCall(id="c2", name="weather", arguments={"city": "LA"}),
            ),
        ),
        ChatMessage("tool", "sunny", tool_call_id="c1"),
        ChatMessage("tool", '{"rain": false}', tool_call_id="c2"),
    ]

    with patch("urllib.request.urlopen", side_effect=flaky_urlopen):
        with patch("llm_router.retry.time.sleep"):
            text = provider.complete_chat(history, max_tokens=64)

    assert text == "Both done."
    assert attempts["count"] == 2
    assert captured["req"].full_url == (
        "https://gemini.proxy.test/v1beta/models/gemini-2.5-flash:generateContent"
    )
    sent = json.loads(captured["req"].data.decode("utf-8"))
    assert sent["contents"][2] == {
        "role": "user",
        "parts": [
            {"functionResponse": {"name": "weather", "response": {"result": "sunny"}}},
            {"functionResponse": {"name": "weather", "response": {"rain": False}}},
        ],
    }


def test_gemini_sanitizes_tool_schemas_and_roundtrips_thought_signature() -> None:
    provider = GeminiProvider(ModelSpec("gemini", "gemini-2.5-flash"), api_key="gem-key")
    strict_tool = ToolDefinition(
        name="search_docs",
        description="Search docs.",
        parameters={
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "title": "SearchDocs",
            "additionalProperties": False,
            "properties": {
                "query": {"type": "string", "description": "Keywords", "default": "x"},
                "category": {"type": ["string", "null"]},
            },
            "required": ["query", "missing"],
        },
    )
    empty_tool = ToolDefinition(
        name="ping",
        description="Ping.",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
    )
    captured: list[dict] = []

    def fake_urlopen(req, timeout=None):
        captured.append(json.loads(req.data.decode("utf-8")))
        if len(captured) == 1:
            body = {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "functionCall": {"name": "search_docs", "args": {"query": "a"}},
                                    "thoughtSignature": "sig-py-1",
                                }
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ]
            }
        else:
            body = {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "Done."}]},
                        "finishReason": "STOP",
                    }
                ]
            }
        return _FakeHTTPResponse(json.dumps(body).encode("utf-8"))

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        with patch("llm_router.providers.gemini.call_with_timeout", side_effect=lambda fn, **_: fn()):
            with patch("llm_router.providers.gemini.retry_with_backoff", side_effect=lambda fn, **_: fn()):
                r1 = provider.complete_chat_turn(
                    [ChatMessage("user", "Find a")],
                    tools=[strict_tool, empty_tool],
                )
                assert r1.tool_calls == (
                    ToolCall(
                        id="call_0",
                        name="search_docs",
                        arguments={"query": "a"},
                        thought_signature="sig-py-1",
                    ),
                )
                r2 = provider.complete_chat_turn(
                    [
                        ChatMessage("user", "Find a"),
                        ChatMessage("assistant", "", tool_calls=r1.tool_calls),
                        ChatMessage("tool", '{"ok": true}', tool_call_id="call_0"),
                    ],
                    tools=[strict_tool],
                )
                assert r2.text == "Done."

    assert captured[0]["tools"] == [
        {
            "functionDeclarations": [
                {
                    "name": "search_docs",
                    "description": "Search docs.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Keywords"},
                            "category": {"type": "string", "nullable": True},
                        },
                        "required": ["query"],
                    },
                },
                {
                    "name": "ping",
                    "description": "Ping.",
                },
            ]
        }
    ]
    assert captured[1]["contents"][1] == {
        "role": "model",
        "parts": [
            {
                "functionCall": {"name": "search_docs", "args": {"query": "a"}},
                "thoughtSignature": "sig-py-1",
            }
        ],
    }
