from __future__ import annotations

import os
from collections.abc import Sequence

from llm_router.messages import ChatMessage
from llm_router.model import ModelSpec
from llm_router.providers.base import LLMProvider
from llm_router.retry import retry_with_backoff
from llm_router.timeout import call_with_timeout


class AnthropicProvider:
    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec

    def _api_key(self) -> str:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is required for Anthropic models.")
        return api_key

    def _client(self):
        import anthropic

        return anthropic.Anthropic(api_key=self._api_key())

    def _messages_payload(
        self,
        messages: Sequence[ChatMessage],
    ) -> tuple[str | None, list[dict[str, str]]]:
        system_parts: list[str] = []
        chat_messages: list[dict[str, str]] = []
        for message in messages:
            if message.role == "system":
                system_parts.append(message.content.strip())
            elif message.role in {"user", "assistant"}:
                chat_messages.append({"role": message.role, "content": message.content})
            else:
                chat_messages.append({"role": "user", "content": f"[{message.role}]\n{message.content}"})

        system = "\n\n".join(system_parts) if system_parts else None
        return system, chat_messages

    def _extract_text(self, resp) -> str:
        parts = [getattr(block, "text", "") for block in resp.content]
        text = "\n".join(p for p in parts if p).strip()
        if not text:
            raise RuntimeError("Anthropic returned no text")
        return text

    def complete_chat(self, messages: Sequence[ChatMessage], *, max_tokens: int) -> str:
        client = self._client()
        system, chat_messages = self._messages_payload(messages)

        def _request() -> str:
            kwargs = {
                "model": self.spec.model_id,
                "max_tokens": max_tokens,
                "messages": chat_messages,
            }
            if system:
                kwargs["system"] = system
            resp = client.messages.create(**kwargs)
            return self._extract_text(resp)

        return retry_with_backoff(
            lambda: call_with_timeout(_request, default_timeout_s=90.0, provider="Anthropic"),
            retries=3,
            base_delay_s=1.0,
            max_delay_s=12.0,
        )

    def complete_json(self, user_parts: Sequence[str], *, system_prompt: str) -> str:
        client = self._client()
        content = "\n\n".join(user_parts)

        def _request() -> str:
            resp = client.messages.create(
                model=self.spec.model_id,
                max_tokens=4096,
                system=system_prompt,
                messages=[{"role": "user", "content": content}],
            )
            return self._extract_text(resp)

        return retry_with_backoff(
            lambda: call_with_timeout(_request, default_timeout_s=90.0, provider="Anthropic"),
            retries=3,
            base_delay_s=1.0,
            max_delay_s=12.0,
        )


def build_anthropic_provider(spec: ModelSpec) -> LLMProvider:
    return AnthropicProvider(spec)
