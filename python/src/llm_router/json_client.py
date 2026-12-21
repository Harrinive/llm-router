from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence

from llm_router.model import parse_model
from llm_router.prompts import DEFAULT_JSON_SYSTEM_PROMPT
from llm_router.providers import get_provider


def call_llm_json(
    model: str,
    user_parts: Sequence[str],
    *,
    system_prompt: str = DEFAULT_JSON_SYSTEM_PROMPT,
    model_params: Sequence[Mapping[str, str]] | None = None,
) -> str:
    spec = parse_model(model)
    provider = get_provider(spec, model_params=model_params)
    return provider.complete_json(user_parts, system_prompt=system_prompt)


def make_json_payload_prompt(payload: dict) -> str:
    return "payload=" + json.dumps(payload, separators=(",", ":"), sort_keys=True)


def resolve_api_key(provider: str) -> str | None:
    if provider == "cursor":
        return os.environ.get("CURSOR_API_KEY")
    if provider == "openai":
        return (
            os.environ.get("OPENAI_API_KEY")
            or os.environ.get("OPENAI_APIKEY")
            or os.environ.get("OPENAI_API_TOKEN")
        )
    if provider == "anthropic":
        return os.environ.get("ANTHROPIC_API_KEY")
    return None
