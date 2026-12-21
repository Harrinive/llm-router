from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Provider = Literal["openai", "cursor", "anthropic"]

_CURSOR_PREFIXES = ("composer-", "auto")
_ANTHROPIC_PREFIXES = ("claude-")


@dataclass(frozen=True)
class ModelSpec:
    provider: Provider
    model_id: str


def _normalize_provider_key(provider_key: str) -> Provider:
    lowered = provider_key.strip().lower()
    if lowered in {"openai", "cursor"}:
        return lowered  # type: ignore[return-value]
    if lowered in {"anthropic", "claude"}:
        return "anthropic"
    raise ValueError(
        f"Unknown model provider {provider_key!r}. Use openai:, cursor:, anthropic:, or claude:."
    )


def _is_cursor_model_id(model_id: str) -> bool:
    lowered = model_id.lower()
    return lowered == "auto" or any(lowered.startswith(prefix) for prefix in _CURSOR_PREFIXES)


def _is_anthropic_model_id(model_id: str) -> bool:
    lowered = model_id.lower()
    return any(lowered.startswith(prefix) for prefix in _ANTHROPIC_PREFIXES)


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

    if _is_cursor_model_id(text):
        return ModelSpec(provider="cursor", model_id=text)
    if _is_anthropic_model_id(text):
        return ModelSpec(provider="anthropic", model_id=text)
    return ModelSpec(provider="openai", model_id=text)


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
