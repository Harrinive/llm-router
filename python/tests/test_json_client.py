from __future__ import annotations

from unittest.mock import MagicMock, patch

from llm_router import call_llm_json, make_json_payload_prompt, resolve_api_key


def test_make_json_payload_prompt() -> None:
    assert make_json_payload_prompt({"b": 2, "a": 1}) == 'payload={"a":1,"b":2}'


def test_call_llm_json_uses_provider() -> None:
    with patch("llm_router.json_client.get_provider") as get_provider:
        provider = MagicMock()
        provider.complete_json.return_value = '{"ok":true}'
        get_provider.return_value = provider
        out = call_llm_json("anthropic:claude-sonnet-4-6", ["hello"])
    assert out == '{"ok":true}'
    provider.complete_json.assert_called_once()


def test_resolve_api_key_all_providers() -> None:
    with patch.dict("os.environ", {"GEMINI_API_KEY": "gem", "GOOGLE_API_KEY": "goog"}, clear=True):
        assert resolve_api_key("gemini") == "gem"
        assert resolve_api_key("google") == "gem"

    with patch.dict("os.environ", {"GOOGLE_API_KEY": "goog"}, clear=True):
        assert resolve_api_key("gemini") == "goog"

    with patch.dict(
        "os.environ",
        {
            "DEEPSEEK_API_KEY": "ds",
            "OPENROUTER_API_KEY": "or",
            "OPENAI_COMPAT_API_KEY": "oc",
            "OPENAI_API_TOKEN": "tok",
            "ANTHROPIC_API_KEY": "anth",
            "CURSOR_API_KEY": "cur",
        },
        clear=True,
    ):
        assert resolve_api_key("deepseek") == "ds"
        assert resolve_api_key("openrouter") == "or"
        assert resolve_api_key("openai-compat") == "oc"
        assert resolve_api_key("openai_compat") == "oc"
        assert resolve_api_key("compat") == "oc"
        assert resolve_api_key("openai") == "tok"
        assert resolve_api_key("anthropic") == "anth"
        assert resolve_api_key("claude") == "anth"
        assert resolve_api_key("cursor") == "cur"
        assert resolve_api_key("unknown") is None


def test_call_llm_json_forwards_base_url_and_api_key() -> None:
    with patch("llm_router.json_client.get_provider") as get_provider:
        provider = MagicMock()
        provider.complete_json.return_value = '{"v":1}'
        get_provider.return_value = provider
        out = call_llm_json(
            "openai-compat:qwen2.5:14b",
            ["payload={}"],
            base_url="http://localhost:11434/v1",
            api_key="local-key",
        )
    assert out == '{"v":1}'
    spec = get_provider.call_args.args[0]
    assert spec.provider == "openai-compat"
    assert spec.model_id == "qwen2.5:14b"
    assert get_provider.call_args.kwargs["base_url"] == "http://localhost:11434/v1"
    assert get_provider.call_args.kwargs["api_key"] == "local-key"
