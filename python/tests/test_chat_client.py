from __future__ import annotations

from dataclasses import FrozenInstanceError
from unittest.mock import MagicMock, patch

import pytest

from llm_router import (
    ChatMessage,
    ChatResult,
    DoneEvent,
    ProviderChatClient,
    TextDeltaEvent,
    ToolCall,
    ToolCallEvent,
    ToolDefinition,
    complete_chat_turn,
    create_chat_client,
    stream_chat,
)


def test_create_chat_client_returns_none_without_key() -> None:
    with patch.dict("os.environ", {"AI_BACKEND": "openai", "AI_MODEL": "gpt-4.1-mini"}, clear=True):
        assert create_chat_client() is None


def test_create_chat_client_claude_backend_alias() -> None:
    with patch.dict(
        "os.environ",
        {"AI_BACKEND": "claude", "AI_MODEL": "claude-sonnet-4-6", "ANTHROPIC_API_KEY": "k"},
        clear=True,
    ):
        with patch("llm_router.chat_client.get_provider") as get_provider:
            provider = MagicMock()
            provider.complete_chat.return_value = "hi"
            get_provider.return_value = provider
            client = create_chat_client()
            assert client is not None
            text = client.complete([ChatMessage("user", "Hello")], max_tokens=16)
    assert text == "hi"


def test_create_chat_client_env_fallback() -> None:
    with patch.dict(
        "os.environ",
        {"AI_BACKEND": "openai", "AI_MODEL": "gpt-4.1-mini", "OPENAI_API_KEY": "k"},
        clear=True,
    ):
        with patch("llm_router.chat_client.get_provider") as get_provider:
            provider = MagicMock()
            provider.complete_chat.return_value = "done"
            get_provider.return_value = provider
            client = create_chat_client()
            assert client is not None
            assert client.complete([ChatMessage("user", "x")], max_tokens=8) == "done"


def test_provider_chat_client_complete_turn_and_stream() -> None:
    tool = ToolDefinition(
        name="lookup",
        description="Look up a value.",
        parameters={"type": "object", "properties": {"id": {"type": "string"}}},
    )
    tc = ToolCall(id="call_1", name="lookup", arguments={"id": "42"})
    expected = ChatResult(text="Checking", tool_calls=(tc,), stop_reason="tool_calls")
    events = [
        TextDeltaEvent(type="text_delta", text="Checking"),
        ToolCallEvent(type="tool_call", tool_call=tc),
        DoneEvent(type="done", result=expected),
    ]

    provider = MagicMock()
    provider.complete_chat_turn.return_value = expected
    provider.stream_chat.return_value = iter(events)

    client = ProviderChatClient(provider)
    messages = [ChatMessage("user", "Look up 42")]
    result = client.complete_turn(messages, max_tokens=512, tools=[tool], temperature=0.3)
    assert result == expected
    provider.complete_chat_turn.assert_called_once_with(
        messages,
        max_tokens=512,
        tools=[tool],
        temperature=0.3,
    )

    streamed = list(client.stream(messages, max_tokens=512, tools=[tool], temperature=0.3))
    assert streamed == events
    provider.stream_chat.assert_called_once_with(
        messages,
        max_tokens=512,
        tools=[tool],
        temperature=0.3,
    )


def test_top_level_complete_chat_turn_and_stream_chat() -> None:
    tool = ToolDefinition("ping", "Ping a host.", {"type": "object", "properties": {}})
    result_obj = ChatResult(text="pong", tool_calls=(), stop_reason="stop")
    stream_events = [TextDeltaEvent(text="pong"), DoneEvent(result=result_obj)]

    with patch("llm_router.chat_client.get_provider") as get_provider:
        provider = MagicMock()
        provider.complete_chat_turn.return_value = result_obj
        provider.stream_chat.return_value = iter(stream_events)
        get_provider.return_value = provider

        res = complete_chat_turn(
            "openrouter:google/gemini-2.5-flash:free",
            [ChatMessage("user", "ping")],
            max_tokens=128,
            tools=[tool],
            temperature=0.1,
            base_url="https://proxy.example/v1",
            api_key="override-key",
        )
        ev = list(
            stream_chat(
                "openrouter:google/gemini-2.5-flash:free",
                [ChatMessage("user", "ping")],
                max_tokens=128,
                tools=[tool],
                temperature=0.1,
                base_url="https://proxy.example/v1",
                api_key="override-key",
            )
        )

    assert res == result_obj
    assert ev == stream_events
    assert get_provider.call_count == 2
    for call in get_provider.call_args_list:
        spec = call.args[0]
        assert spec.provider == "openrouter"
        assert spec.model_id == "google/gemini-2.5-flash:free"
        assert call.kwargs["base_url"] == "https://proxy.example/v1"
        assert call.kwargs["api_key"] == "override-key"


def test_create_chat_client_accepts_explicit_api_key_and_base_url() -> None:
    with patch.dict("os.environ", {}, clear=True):
        with patch("llm_router.chat_client.get_provider") as get_provider:
            provider = MagicMock()
            get_provider.return_value = provider
            client = create_chat_client(
                backend="compat",
                model="qwen2.5:14b",
                base_url="http://localhost:11434/v1",
                api_key="ollama",
            )
    assert isinstance(client, ProviderChatClient)
    spec = get_provider.call_args.args[0]
    assert spec.provider == "openai-compat"
    assert spec.model_id == "qwen2.5:14b"
    assert get_provider.call_args.kwargs["base_url"] == "http://localhost:11434/v1"
    assert get_provider.call_args.kwargs["api_key"] == "ollama"


def test_message_and_stream_dataclasses_are_immutable() -> None:
    tc = ToolCall(id="1", name="fn", arguments={"x": 1})
    msg = ChatMessage("assistant", "hi", tool_calls=[tc])
    assert msg.tool_calls == (tc,)
    assert msg.tool_call_id is None
    assert msg.name is None

    delta = TextDeltaEvent(type="text_delta", text="a")
    assert delta == TextDeltaEvent(text="a")
    with pytest.raises(FrozenInstanceError):
        setattr(delta, "text", "b")
