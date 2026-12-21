from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Provider = Literal[
    "openai",
    "cursor",
    "anthropic",
    "gemini",
    "deepseek",
    "openrouter",
    "openai-compat",
]

_PROVIDER_ALIASES: dict[str, Provider] = {
    "openai": "openai",
    "cursor": "cursor",
    "anthropic": "anthropic",
    "claude": "anthropic",
    "gemini": "gemini",
    "google": "gemini",
    "deepseek": "deepseek",
    "openrouter": "openrouter",
    "openai-compat": "openai-compat",
    "openai_compat": "openai-compat",
    "compat": "openai-compat",
}

_AUTO_DETECT_PREFIXES: tuple[tuple[str, Provider], ...] = (
    ("composer-", "cursor"),
    ("claude-", "anthropic"),
    ("gemini-", "gemini"),
    ("deepseek-", "deepseek"),
)

API_KEY_ENV_VARS: dict[Provider, tuple[str, ...]] = {
    "cursor": ("CURSOR_API_KEY",),
    "openai": ("OPENAI_API_KEY", "OPENAI_APIKEY", "OPENAI_API_TOKEN"),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "deepseek": ("DEEPSEEK_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY",),
    "openai-compat": ("OPENAI_COMPAT_API_KEY",),
}


@dataclass(frozen=True)
class ModelSpec:
    provider: Provider
    model_id: str


def _normalize_provider_key(provider_key: str) -> Provider:
    lowered = provider_key.strip().lower()
    provider = _PROVIDER_ALIASES.get(lowered)
    if provider is not None:
        return provider
    raise ValueError(
        f"Unknown model provider {provider_key!r}. "
        "Use openai:, cursor:, anthropic:, claude:, gemini:, google:, "
        "deepseek:, openrouter:, openai-compat:, openai_compat:, or compat:."
    )


def _detect_provider(model_id: str) -> Provider:
    lowered = model_id.lower()
    if lowered == "auto":
        return "cursor"
    for prefix, provider in _AUTO_DETECT_PREFIXES:
        if lowered.startswith(prefix):
            return provider
    return "openai"


def parse_model(raw: str) -> ModelSpec:
    text = raw.strip()
    if not text:
        raise ValueError("Model id must be a non-empty string.")

    if ":" in text:
        prefix, _, rest = text.partition(":")
        model_id = rest.strip()
        if not model_id:
            raise ValueError(f"Invalid model id {raw!r}: missing model name after prefix.")
        provider = _normalize_provider_key(prefix)
        return ModelSpec(provider=provider, model_id=model_id)

    return ModelSpec(provider=_detect_provider(text), model_id=text)


def normalize_backend(raw: str | None) -> Provider | None:
    if raw is None:
        return None
    text = raw.strip().lower()
    if not text:
        return None
    return _normalize_provider_key(text)


def format_model(spec: ModelSpec) -> str:
    return f"{spec.provider}:{spec.model_id}"


def format_model_log(spec: ModelSpec) -> str:
    return f"{spec.provider}/{spec.model_id}"
