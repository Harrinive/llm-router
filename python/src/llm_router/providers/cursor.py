from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from llm_router.messages import ChatMessage, messages_to_prompt
from llm_router.model import ModelSpec
from llm_router.prompts import DEFAULT_JSON_SYSTEM_PROMPT
from llm_router.providers.base import LLMProvider
from llm_router.retry import retry_with_backoff
from llm_router.timeout import call_with_timeout

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def _resolve_runtime() -> str:
    explicit = os.environ.get("CURSOR_LLM_RUNTIME", "").strip().lower()
    if explicit in {"local", "cloud"}:
        return explicit
    if os.environ.get("CI", "").lower() in {"1", "true", "yes"}:
        return "cloud"
    return "local"


def _parse_model_params(raw: str | None) -> list[dict[str, str]]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    params: list[dict[str, str]] = []
    for item in parsed:
        if isinstance(item, dict) and "id" in item and "value" in item:
            params.append({"id": str(item["id"]), "value": str(item["value"])})
    return params


def _normalize_cursor_model(
    model: str,
    params: Sequence[Mapping[str, str]] | None = None,
) -> tuple[str, list[dict[str, str]]]:
    normalized_params = [dict(item) for item in (params or ())]
    normalized_model = model.strip()

    if normalized_model.endswith("-fast"):
        normalized_model = normalized_model[: -len("-fast")]
        normalized_params = [{"id": "fast", "value": "true"}, *normalized_params]
    elif normalized_model.endswith("-slow"):
        normalized_model = normalized_model[: -len("-slow")]
        normalized_params = [{"id": "fast", "value": "false"}, *normalized_params]

    deduped: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in reversed(normalized_params):
        param_id = item["id"]
        if param_id in seen:
            continue
        seen.add(param_id)
        deduped.append(item)
    deduped.reverse()
    return normalized_model, deduped


def _resolve_cursor_model(model: str, params: Sequence[Mapping[str, str]] | None = None):
    from cursor_sdk import ModelParameterValue, ModelSelection

    normalized_model, normalized_params = _normalize_cursor_model(model, params)
    param_items = [
        ModelParameterValue(id=item["id"], value=item["value"])
        for item in normalized_params
    ]
    if param_items:
        return ModelSelection(id=normalized_model, params=param_items)
    return normalized_model


class CursorProvider:
    def __init__(
        self,
        spec: ModelSpec,
        *,
        model_params: Sequence[Mapping[str, str]] | None = None,
        local_cwd: str | None = None,
    ) -> None:
        self.spec = spec
        self.model_params = list(model_params or [])
        self.local_cwd = local_cwd or os.environ.get("CURSOR_LOCAL_CWD", str(_PACKAGE_ROOT))

    def _api_key(self) -> str:
        api_key = os.environ.get("CURSOR_API_KEY")
        if not api_key:
            raise RuntimeError("CURSOR_API_KEY is required for Cursor models.")
        return api_key

    def _build_agent_options(self):
        from cursor_sdk import AgentOptions, CloudAgentOptions, CloudRepository, LocalAgentOptions

        runtime = _resolve_runtime()
        model = _resolve_cursor_model(self.spec.model_id, self.model_params)
        if runtime == "cloud":
            repo_url = os.environ.get("CURSOR_CLOUD_REPO", "").strip()
            if not repo_url:
                raise RuntimeError(
                    "CURSOR_CLOUD_REPO is required for Cursor cloud runtime "
                    "(set CURSOR_LLM_RUNTIME=local for local runs)."
                )
            ref = os.environ.get("CURSOR_CLOUD_REF", "main").strip() or "main"
            return AgentOptions(
                api_key=self._api_key(),
                model=model,
                cloud=CloudAgentOptions(
                    repos=[CloudRepository(url=repo_url, starting_ref=ref)],
                ),
            )

        return AgentOptions(
            api_key=self._api_key(),
            model=model,
            local=LocalAgentOptions(cwd=self.local_cwd),
        )

    def _prompt(self, prompt: str) -> str:
        from cursor_sdk import Agent, CursorAgentError

        options = self._build_agent_options()
        try:
            result = Agent.prompt(prompt, options)
        except CursorAgentError as exc:
            raise RuntimeError(f"Cursor agent startup failed: {exc.message}") from exc

        if result.status == "error":
            raise RuntimeError(f"Cursor agent run failed: {result.id}")

        text = getattr(result, "result", None)
        if isinstance(text, str) and text.strip():
            return text
        raise RuntimeError("Cursor agent returned no assistant text.")

    def _run(self, prompt: str) -> str:
        return retry_with_backoff(
            lambda: call_with_timeout(
                lambda: self._prompt(prompt),
                default_timeout_s=120.0,
                provider="Cursor",
            ),
            retries=3,
            base_delay_s=1.0,
            max_delay_s=12.0,
        )

    def complete_chat(self, messages: Sequence[ChatMessage], *, max_tokens: int) -> str:
        prompt = messages_to_prompt(messages)
        if max_tokens:
            prompt = f"{prompt}\n\n(Please keep the response under roughly {max_tokens} tokens.)"
        return self._run(prompt)

    def complete_json(self, user_parts: Sequence[str], *, system_prompt: str) -> str:
        prompt = system_prompt + "\n\n" + "\n\n".join(user_parts)
        return self._run(prompt)


def build_cursor_provider(
    spec: ModelSpec,
    *,
    model_params: Sequence[Mapping[str, str]] | None = None,
) -> LLMProvider:
    params = list(model_params or _parse_model_params(os.environ.get("AI_MODEL_PARAMS")))
    return CursorProvider(spec, model_params=params)
