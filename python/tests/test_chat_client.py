from __future__ import annotations

from unittest.mock import MagicMock, patch

from llm_router import ChatMessage, create_chat_client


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
