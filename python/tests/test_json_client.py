from __future__ import annotations

from unittest.mock import MagicMock, patch

from llm_router import call_llm_json, make_json_payload_prompt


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
