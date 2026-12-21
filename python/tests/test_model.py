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


def test_parse_model_new_provider_prefixes_and_aliases() -> None:
    assert parse_model("gemini:gemini-2.5-flash") == ModelSpec("gemini", "gemini-2.5-flash")
    assert parse_model("google:gemini-2.5-pro") == ModelSpec("gemini", "gemini-2.5-pro")
    assert parse_model("deepseek:deepseek-chat") == ModelSpec("deepseek", "deepseek-chat")
    assert parse_model("openrouter:google/gemini-2.5-flash:free") == ModelSpec(
        "openrouter", "google/gemini-2.5-flash:free"
    )
    assert parse_model("openai-compat:qwen2.5:14b") == ModelSpec("openai-compat", "qwen2.5:14b")
    assert parse_model("openai_compat:llama3:latest") == ModelSpec("openai-compat", "llama3:latest")
    assert parse_model("compat:local-model") == ModelSpec("openai-compat", "local-model")


def test_parse_model_auto_detect_new_families() -> None:
    assert parse_model("auto") == ModelSpec("cursor", "auto")
    assert parse_model("gemini-2.5-flash") == ModelSpec("gemini", "gemini-2.5-flash")
    assert parse_model("GEMINI-2.0-pro") == ModelSpec("gemini", "GEMINI-2.0-pro")
    assert parse_model("deepseek-chat") == ModelSpec("deepseek", "deepseek-chat")
    assert parse_model("deepseek-reasoner") == ModelSpec("deepseek", "deepseek-reasoner")


def test_normalize_backend_new_providers() -> None:
    assert normalize_backend("google") == "gemini"
    assert normalize_backend("gemini") == "gemini"
    assert normalize_backend("deepseek") == "deepseek"
    assert normalize_backend("openrouter") == "openrouter"
    assert normalize_backend("openai-compat") == "openai-compat"
    assert normalize_backend("openai_compat") == "openai-compat"
    assert normalize_backend("compat") == "openai-compat"
    assert normalize_backend("") is None
    assert normalize_backend(None) is None
