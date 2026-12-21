from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence

from llm_router.model import API_KEY_ENV_VARS, normalize_backend, parse_model
from llm_router.prompts import DEFAULT_JSON_SYSTEM_PROMPT
from llm_router.providers import get_provider


def call_llm_json(
    model: str,
    user_parts: Sequence[str],
    *,
    system_prompt: str = DEFAULT_JSON_SYSTEM_PROMPT,
    model_params: Sequence[Mapping[str, str]] | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> str:
    spec = parse_model(model)
    provider = get_provider(
        spec,
        model_params=model_params,
        base_url=base_url,
        api_key=api_key,
    )
    return provider.complete_json(user_parts, system_prompt=system_prompt)


def make_json_payload_prompt(payload: dict) -> str:
    return "payload=" + json.dumps(payload, separators=(",", ":"), sort_keys=True)


def resolve_api_key(provider: str) -> str | None:
    try:
        canonical = normalize_backend(provider)
    except ValueError:
        return None
    if canonical is None:
        return None
    for env_var in API_KEY_ENV_VARS[canonical]:
        value = os.environ.get(env_var)
        if value:
            return value
    return None
