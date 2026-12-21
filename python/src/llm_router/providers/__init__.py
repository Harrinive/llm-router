from __future__ import annotations

from collections.abc import Mapping, Sequence

from llm_router.model import ModelSpec
from llm_router.providers.anthropic import build_anthropic_provider
from llm_router.providers.base import LLMProvider
from llm_router.providers.cursor import build_cursor_provider
from llm_router.providers.openai import build_openai_provider


def get_provider(
    spec: ModelSpec,
    *,
    model_params: Sequence[Mapping[str, str]] | None = None,
) -> LLMProvider:
    if spec.provider == "cursor":
        return build_cursor_provider(spec, model_params=model_params)
    if spec.provider == "anthropic":
        return build_anthropic_provider(spec)
    return build_openai_provider(spec)
