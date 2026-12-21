from __future__ import annotations

import pytest

from llm_router.model import ModelSpec, format_model, format_model_log, normalize_backend, parse_model


def test_parse_model_explicit_prefixes() -> None:
    assert parse_model("cursor:composer-2.5") == ModelSpec("cursor", "composer-2.5")
    assert parse_model("openai:o3") == ModelSpec("openai", "o3")
    assert parse_model("anthropic:claude-sonnet-4-6") == ModelSpec("anthropic", "claude-sonnet-4-6")
    assert parse_model("claude:claude-opus-4-8") == ModelSpec("anthropic", "claude-opus-4-8")


def test_parse_model_auto_detect() -> None:
    assert parse_model("composer-2.5").provider == "cursor"
    assert parse_model("claude-sonnet-4-6").provider == "anthropic"
    assert parse_model("gpt-5.5").provider == "openai"


def test_parse_model_invalid() -> None:
    with pytest.raises(ValueError):
        parse_model("")
    with pytest.raises(ValueError):
        parse_model("unknown:model")
    with pytest.raises(ValueError):
        parse_model("openai:")


def test_format_helpers() -> None:
    spec = ModelSpec("openai", "gpt-5.5")
    assert format_model(spec) == "openai:gpt-5.5"
    assert format_model_log(spec) == "openai/gpt-5.5"


def test_normalize_backend_aliases() -> None:
    assert normalize_backend("claude") == "anthropic"
    assert normalize_backend("anthropic") == "anthropic"
    assert normalize_backend("OPENAI") == "openai"
