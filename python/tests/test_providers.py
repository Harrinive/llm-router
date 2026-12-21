from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from llm_router import call_llm_json, create_chat_client
from llm_router.audio import TranscriptionRequest
from llm_router.messages import (
    ChatMessage,
    ChatResult,
    DoneEvent,
    ReasoningDeltaEvent,
    TextDeltaEvent,
    ToolCall,
    ToolCallEvent,
    ToolDefinition,
)
from llm_router.model import ModelSpec, Provider
from llm_router.providers import get_provider
from llm_router.providers.anthropic import AnthropicProvider
from llm_router.providers.cursor import CursorProvider
from llm_router.providers.gemini import GeminiProvider
from llm_router.providers.openai import OpenAIProvider


def test_openai_provider_complete_chat() -> None:
    provider = OpenAIProvider(ModelSpec("openai", "gpt-4.1-mini"))
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value.choices = [
        MagicMock(message=MagicMock(content=" hello "))
    ]

    with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
        with patch.object(provider, "_client", return_value=mock_client):
            with patch("llm_router.providers.openai.call_with_timeout", side_effect=lambda fn, **_: fn()):
                with patch("llm_router.providers.openai.retry_with_backoff", side_effect=lambda fn, **_: fn()):
                    text = provider.complete_chat([ChatMessage("user", "Hi")], max_tokens=32)

    assert text == "hello"
    mock_client.chat.completions.create.assert_called_once()


def test_openai_provider_complete_json() -> None:
    provider = OpenAIProvider(ModelSpec("openai", "gpt-4.1-mini"))
    mock_client = MagicMock()
    mock_client.responses.create.return_value.output_text = '{"ok": true}'

    with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
        with patch.object(provider, "_client", return_value=mock_client):
            with patch("llm_router.providers.openai.call_with_timeout", side_effect=lambda fn, **_: fn()):
                with patch("llm_router.providers.openai.retry_with_backoff", side_effect=lambda fn, **_: fn()):
                    text = provider.complete_json(["payload={}"], system_prompt="json only")

    assert text == '{"ok": true}'


def test_openai_provider_transcribes_audio_with_audio_specific_options(tmp_path) -> None:
    audio = tmp_path / "interview.mp3"
    audio.write_bytes(b"audio")
    provider = OpenAIProvider(ModelSpec("openai", "gpt-transcribe"))
    mock_client = MagicMock()
    mock_client.audio.transcriptions.create.return_value = MagicMock(text="  transcript  ")
    request = TranscriptionRequest(
        audio_path=audio,
        language="zh",
        prompt="量子计算",
        response_format="text",
        chunking_strategy="auto",
        temperature=0.2,
    )

    with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
        with patch.object(provider, "_client", return_value=mock_client):
            with patch("llm_router.providers.openai.call_with_timeout", side_effect=lambda fn, **_: fn()):
                with patch("llm_router.providers.openai.retry_with_backoff", side_effect=lambda fn, **_: fn()):
                    result = provider.transcribe_audio(request)

    assert result.text == "transcript"
    assert result.payload == {"text": "  transcript  "}
    mock_client.audio.transcriptions.create.assert_called_once_with(
        file=audio,
        model="gpt-transcribe",
        language="zh",
        prompt="量子计算",
        response_format="text",
        chunking_strategy="auto",
        temperature=0.2,
    )


def test_anthropic_provider_complete_json() -> None:
    provider = AnthropicProvider(ModelSpec("anthropic", "claude-sonnet-4-6"))
    mock_client = MagicMock()
    mock_client.messages.create.return_value.content = [MagicMock(text='{"items":[]}')]

    with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}):
        with patch.object(provider, "_client", return_value=mock_client):
            with patch("llm_router.providers.anthropic.call_with_timeout", side_effect=lambda fn, **_: fn()):
                with patch("llm_router.providers.anthropic.retry_with_backoff", side_effect=lambda fn, **_: fn()):
                    text = provider.complete_json(["payload={}"], system_prompt="json only")

    assert text == '{"items":[]}'


def test_cursor_provider_missing_api_key() -> None:
    provider = CursorProvider(ModelSpec("cursor", "composer-2.5"))
    with patch.dict("os.environ", {}, clear=True):
        with pytest.raises(RuntimeError, match="CURSOR_API_KEY"):
            provider.complete_json(["payload={}"], system_prompt="json only")


def test_call_llm_json_routes_openai() -> None:
    with patch("llm_router.json_client.get_provider") as get_provider_mock:
        mock_provider = MagicMock()
        mock_provider.complete_json.return_value = "{}"
        get_provider_mock.return_value = mock_provider
        result = call_llm_json("openai:gpt-4.1-mini", ["part"])
    assert result == "{}"
    get_provider_mock.assert_called_once()


def test_get_provider_routes_all_new_providers() -> None:
    assert isinstance(get_provider(ModelSpec("gemini", "gemini-2.5-flash")), GeminiProvider)
    assert isinstance(get_provider(ModelSpec("deepseek", "deepseek-chat")), OpenAIProvider)
    assert isinstance(
        get_provider(ModelSpec("openrouter", "google/gemini-2.5-flash:free")), OpenAIProvider
    )
    assert isinstance(get_provider(ModelSpec("openai-compat", "qwen2.5:14b")), OpenAIProvider)


def test_openai_compat_deepseek_and_openrouter_base_urls_and_keys() -> None:
    with patch("openai.OpenAI") as openai_cls:
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "ds-key"}, clear=True):
            OpenAIProvider(ModelSpec("deepseek", "deepseek-chat"))._client()
        openai_cls.assert_called_once_with(
            api_key="ds-key",
            base_url="https://api.deepseek.com/v1",
        )

    with patch("openai.OpenAI") as openai_cls:
        with patch.dict(
            "os.environ",
            {"DEEPSEEK_API_KEY": "ds-key", "DEEPSEEK_BASE_URL": "https://ds.internal/v1"},
            clear=True,
        ):
            OpenAIProvider(ModelSpec("deepseek", "deepseek-chat"))._client()
        openai_cls.assert_called_once_with(
            api_key="ds-key",
            base_url="https://ds.internal/v1",
        )

    with patch("openai.OpenAI") as openai_cls:
        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "or-key"}, clear=True):
            OpenAIProvider(ModelSpec("openrouter", "google/gemini-2.5-flash:free"))._client()
        openai_cls.assert_called_once_with(
            api_key="or-key",
            base_url="https://openrouter.ai/api/v1",
        )

    with patch("openai.OpenAI") as openai_cls:
        with patch.dict(
            "os.environ",
            {
                "OPENAI_COMPAT_API_KEY": "oc-key",
                "OPENAI_COMPAT_BASE_URL": "http://localhost:8000/v1",
            },
            clear=True,
        ):
            OpenAIProvider(ModelSpec("openai-compat", "qwen2.5:14b"))._client()
        openai_cls.assert_called_once_with(
            api_key="oc-key",
            base_url="http://localhost:8000/v1",
        )

    with patch("openai.OpenAI") as openai_cls:
        with patch.dict("os.environ", {}, clear=True):
            OpenAIProvider(
                ModelSpec("openai-compat", "qwen2.5:14b"),
                base_url="http://127.0.0.1:11434/v1",
                api_key="per-call-key",
            )._client()
        openai_cls.assert_called_once_with(
            api_key="per-call-key",
            base_url="http://127.0.0.1:11434/v1",
        )

    with patch.dict("os.environ", {"OPENAI_COMPAT_API_KEY": "oc-key"}, clear=True):
        with pytest.raises(RuntimeError, match="OPENAI_COMPAT_BASE_URL"):
            OpenAIProvider(ModelSpec("openai-compat", "qwen2.5:14b"))._client()

    with patch("openai.OpenAI") as openai_cls:
        with patch.dict(
            "os.environ",
            {"OPENAI_API_TOKEN": "tok-key", "OPENAI_BASE_URL": "https://proxy.openai.test/v1"},
            clear=True,
        ):
            OpenAIProvider(ModelSpec("openai", "gpt-4.1-mini"))._client()
        openai_cls.assert_called_once_with(
            api_key="tok-key",
            base_url="https://proxy.openai.test/v1",
        )

    with patch("openai.OpenAI") as openai_cls:
        with patch.dict("os.environ", {"MY_CUSTOM_KEY": "custom-secret"}, clear=True):
            OpenAIProvider(
                ModelSpec("openai-compat", "local-model"),
                base_url="http://localhost:9000/v1",
                api_key_env="MY_CUSTOM_KEY",
            )._client()
        openai_cls.assert_called_once_with(
            api_key="custom-secret",
            base_url="http://localhost:9000/v1",
        )


@pytest.mark.parametrize(
    "provider_name,model_id",
    [
        ("deepseek", "deepseek-chat"),
        ("openrouter", "google/gemini-2.5-flash:free"),
        ("openai-compat", "qwen2.5:14b"),
    ],
)
def test_openai_compat_complete_json_uses_chat_completions(
    provider_name: Provider, model_id: str
) -> None:
    provider = OpenAIProvider(
        ModelSpec(provider_name, model_id),
        base_url="http://compat.local/v1",
        api_key="k",
    )
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='  {"ok": true}  '))]
    )

    with patch.object(provider, "_client", return_value=mock_client):
        with patch("llm_router.providers.openai.call_with_timeout", side_effect=lambda fn, **_: fn()):
            with patch("llm_router.providers.openai.retry_with_backoff", side_effect=lambda fn, **_: fn()):
                text = provider.complete_json(["payload={}"], system_prompt="JSON only")

    assert text == '{"ok": true}'
    mock_client.chat.completions.create.assert_called_once_with(
        model=model_id,
        messages=[
            {"role": "system", "content": "JSON only"},
            {"role": "user", "content": "payload={}"},
        ],
    )
    mock_client.responses.create.assert_not_called()


def test_openai_provider_complete_chat_turn_with_tool_calls() -> None:
    provider = OpenAIProvider(
        ModelSpec("deepseek", "deepseek-chat"),
        api_key="ds-key",
    )
    tool = ToolDefinition(
        name="search",
        description="Search docs.",
        parameters={"type": "object", "properties": {"q": {"type": "string"}}},
    )
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="tool_calls",
                message=SimpleNamespace(
                    content=None,
                    tool_calls=[
                        SimpleNamespace(
                            id="call_abc",
                            function=SimpleNamespace(name="search", arguments='{"q":"fluxonium"}'),
                        )
                    ],
                ),
            )
        ]
    )
    messages = [
        ChatMessage("user", "Find fluxonium"),
        ChatMessage(
            "assistant",
            "",
            tool_calls=(ToolCall(id="call_0", name="search", arguments={"q": "old"}),),
        ),
        ChatMessage("tool", '{"hits": 0}', tool_call_id="call_0", name="search"),
    ]

    with patch.object(provider, "_client", return_value=mock_client):
        with patch("llm_router.providers.openai.call_with_timeout", side_effect=lambda fn, **_: fn()):
            with patch("llm_router.providers.openai.retry_with_backoff", side_effect=lambda fn, **_: fn()):
                result = provider.complete_chat_turn(
                    messages,
                    max_tokens=300,
                    tools=[tool],
                    temperature=0.5,
                )

    assert result == ChatResult(
        text="",
        tool_calls=(ToolCall(id="call_abc", name="search", arguments={"q": "fluxonium"}),),
        stop_reason="tool_calls",
    )
    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["model"] == "deepseek-chat"
    assert call_kwargs["max_tokens"] == 300
    assert call_kwargs["temperature"] == 0.5
    assert call_kwargs["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search docs.",
                "parameters": tool.parameters,
            },
        }
    ]
    assert call_kwargs["messages"][1]["tool_calls"][0]["function"]["arguments"] == '{"q":"old"}'
    assert call_kwargs["messages"][2] == {
        "role": "tool",
        "content": '{"hits": 0}',
        "tool_call_id": "call_0",
        "name": "search",
    }


def test_openai_provider_stream_chat_text_and_tool_calls() -> None:
    provider = OpenAIProvider(
        ModelSpec("openrouter", "google/gemini-2.5-flash:free"),
        api_key="or-key",
    )
    closed = {"value": False}

    class _FakeStream:
        def __init__(self, items):
            self._items = items

        def __iter__(self):
            return iter(self._items)

        def close(self):
            closed["value"] = True

    chunks = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content="Hi ", tool_calls=None),
                    finish_reason=None,
                )
            ]
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content="there",
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id="call_1",
                                function=SimpleNamespace(name="get_weather", arguments='{"ci'),
                            )
                        ],
                    ),
                    finish_reason=None,
                )
            ]
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id=None,
                                function=SimpleNamespace(name=None, arguments='ty":"NYC"}'),
                            )
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ]
        ),
        SimpleNamespace(choices=[]),
    ]
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _FakeStream(chunks)

    with patch.object(provider, "_client", return_value=mock_client):
        with patch("llm_router.providers.openai.call_with_timeout", side_effect=lambda fn, **_: fn()):
            with patch("llm_router.providers.openai.retry_with_backoff", side_effect=lambda fn, **_: fn()):
                events = list(provider.stream_chat([ChatMessage("user", "Weather?")], max_tokens=64))

    assert closed["value"] is True
    assert mock_client.chat.completions.create.call_args.kwargs["stream"] is True
    tc = ToolCall(id="call_1", name="get_weather", arguments={"city": "NYC"})
    assert events == [
        TextDeltaEvent(text="Hi "),
        TextDeltaEvent(text="there"),
        ToolCallEvent(tool_call=tc),
        DoneEvent(
            result=ChatResult(
                text="Hi there",
                tool_calls=(tc,),
                stop_reason="tool_calls",
            )
        ),
    ]


def test_anthropic_provider_complete_chat_turn_with_tool_calls() -> None:
    provider = AnthropicProvider(ModelSpec("anthropic", "claude-sonnet-4-6"), api_key="anth-key")
    tool = ToolDefinition(
        name="calc",
        description="Evaluate math.",
        parameters={"type": "object", "properties": {"expr": {"type": "string"}}},
    )
    mock_client = MagicMock()
    mock_client.messages.create.return_value = SimpleNamespace(
        stop_reason="tool_use",
        content=[
            SimpleNamespace(type="text", text="Computing..."),
            SimpleNamespace(type="tool_use", id="toolu_1", name="calc", input={"expr": "2+2"}),
        ],
    )
    messages = [
        ChatMessage("system", "Use tools."),
        ChatMessage("user", "What is 2+2 and 3+3?"),
        ChatMessage(
            "assistant",
            "Let me compute.",
            tool_calls=(
                ToolCall(id="toolu_a", name="calc", arguments={"expr": "1+1"}),
                ToolCall(id="toolu_b", name="calc", arguments={"expr": "3+3"}),
            ),
        ),
        ChatMessage("tool", "2", tool_call_id="toolu_a"),
        ChatMessage("tool", "6", tool_call_id="toolu_b"),
    ]

    with patch.object(provider, "_client", return_value=mock_client):
        with patch("llm_router.providers.anthropic.call_with_timeout", side_effect=lambda fn, **_: fn()):
            with patch("llm_router.providers.anthropic.retry_with_backoff", side_effect=lambda fn, **_: fn()):
                result = provider.complete_chat_turn(
                    messages,
                    max_tokens=256,
                    tools=[tool],
                    temperature=0.0,
                )

    assert result == ChatResult(
        text="Computing...",
        tool_calls=(ToolCall(id="toolu_1", name="calc", arguments={"expr": "2+2"}),),
        stop_reason="tool_use",
    )
    kwargs = mock_client.messages.create.call_args.kwargs
    assert kwargs["system"] == "Use tools."
    assert kwargs["temperature"] == 0.0
    assert kwargs["tools"] == [
        {
            "name": "calc",
            "description": "Evaluate math.",
            "input_schema": tool.parameters,
        }
    ]
    assert kwargs["messages"][1] == {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Let me compute."},
            {"type": "tool_use", "id": "toolu_a", "name": "calc", "input": {"expr": "1+1"}},
            {"type": "tool_use", "id": "toolu_b", "name": "calc", "input": {"expr": "3+3"}},
        ],
    }
    assert kwargs["messages"][2] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "toolu_a", "content": "2"},
            {"type": "tool_result", "tool_use_id": "toolu_b", "content": "6"},
        ],
    }


def test_anthropic_provider_stream_chat_text_and_tool_calls() -> None:
    provider = AnthropicProvider(ModelSpec("anthropic", "claude-sonnet-4-6"), api_key="anth-key")
    closed = {"value": False}

    class _FakeAnthropicStream:
        def __init__(self, items):
            self._items = items

        def __iter__(self):
            return iter(self._items)

        def close(self):
            closed["value"] = True

    raw_events = [
        SimpleNamespace(
            type="content_block_start",
            index=0,
            content_block=SimpleNamespace(type="text", text=""),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="text_delta", text="Sure, "),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="text_delta", text="calling tool."),
        ),
        SimpleNamespace(type="content_block_stop", index=0),
        SimpleNamespace(
            type="content_block_start",
            index=1,
            content_block=SimpleNamespace(type="tool_use", id="toolu_9", name="calc", input={}),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=1,
            delta=SimpleNamespace(type="input_json_delta", partial_json='{"expr":'),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=1,
            delta=SimpleNamespace(type="input_json_delta", partial_json='"6*7"}'),
        ),
        SimpleNamespace(type="content_block_stop", index=1),
        SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="tool_use"),
        ),
        SimpleNamespace(type="message_stop"),
    ]
    mock_client = MagicMock()
    mock_client.messages.create.return_value = _FakeAnthropicStream(raw_events)

    with patch.object(provider, "_client", return_value=mock_client):
        with patch("llm_router.providers.anthropic.call_with_timeout", side_effect=lambda fn, **_: fn()):
            with patch("llm_router.providers.anthropic.retry_with_backoff", side_effect=lambda fn, **_: fn()):
                events = list(
                    provider.stream_chat([ChatMessage("user", "6*7")], max_tokens=128)
                )

    assert closed["value"] is True
    assert mock_client.messages.create.call_args.kwargs["stream"] is True
    expected_tc = ToolCall(id="toolu_9", name="calc", arguments={"expr": "6*7"})
    assert events == [
        TextDeltaEvent(text="Sure, "),
        TextDeltaEvent(text="calling tool."),
        ToolCallEvent(tool_call=expected_tc),
        DoneEvent(
            result=ChatResult(
                text="Sure, calling tool.",
                tool_calls=(expected_tc,),
                stop_reason="tool_use",
            )
        ),
    ]


def test_cursor_provider_stream_fallback_and_tools_rejected() -> None:
    provider = CursorProvider(ModelSpec("cursor", "composer-2.5"), api_key="cur-key")
    tool = ToolDefinition("fn", "desc", {"type": "object", "properties": {}})

    with pytest.raises(ValueError, match="cursor"):
        provider.complete_chat_turn([ChatMessage("user", "hi")], tools=[tool])

    with pytest.raises(ValueError, match="cursor"):
        provider.stream_chat([ChatMessage("user", "hi")], tools=[tool])

    with patch.object(provider, "complete_chat", return_value="cursor reply"):
        events = list(provider.stream_chat([ChatMessage("user", "hi")], max_tokens=64))

    assert events == [
        TextDeltaEvent(text="cursor reply"),
        DoneEvent(result=ChatResult(text="cursor reply", tool_calls=(), stop_reason=None)),
    ]


def test_deepseek_reasoner_reasoning_content_stream_and_round_trip() -> None:
    provider = OpenAIProvider(ModelSpec("deepseek", "deepseek-reasoner"), api_key="ds-key")
    chunks = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(reasoning_content="Step 1. ", content=None, tool_calls=None),
                    finish_reason=None,
                )
            ]
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        reasoning_content="Step 2.",
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id="call_r1",
                                function=SimpleNamespace(name="search", arguments='{"q":"S6"}'),
                            )
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ]
        ),
    ]
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = iter(chunks)

    with patch.object(provider, "_client", return_value=mock_client):
        with patch("llm_router.providers.openai.call_with_timeout", side_effect=lambda fn, **_: fn()):
            with patch("llm_router.providers.openai.retry_with_backoff", side_effect=lambda fn, **_: fn()):
                events = list(provider.stream_chat([ChatMessage("user", "Check S6")], max_tokens=4096))

    tc = ToolCall(id="call_r1", name="search", arguments={"q": "S6"})
    assert events == [
        ReasoningDeltaEvent(text="Step 1. "),
        ReasoningDeltaEvent(text="Step 2."),
        ToolCallEvent(tool_call=tc),
        DoneEvent(
            result=ChatResult(
                text="",
                tool_calls=(tc,),
                stop_reason="tool_calls",
                reasoning="Step 1. Step 2.",
            )
        ),
    ]

    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content="Done.", reasoning_content="Final thought.", tool_calls=None),
            )
        ]
    )
    with patch.object(provider, "_client", return_value=mock_client):
        with patch("llm_router.providers.openai.call_with_timeout", side_effect=lambda fn, **_: fn()):
            with patch("llm_router.providers.openai.retry_with_backoff", side_effect=lambda fn, **_: fn()):
                res = provider.complete_chat_turn(
                    [
                        ChatMessage("user", "Check S6"),
                        ChatMessage("assistant", "", tool_calls=(tc,), reasoning="Step 1. Step 2."),
                        ChatMessage("tool", "{}", tool_call_id="call_r1", name="search"),
                    ],
                    max_tokens=4096,
                )

    assert res == ChatResult(text="Done.", tool_calls=(), stop_reason="stop", reasoning="Final thought.")
    sent = mock_client.chat.completions.create.call_args.kwargs["messages"]
    assert sent[1]["reasoning_content"] == "Step 1. Step 2."
