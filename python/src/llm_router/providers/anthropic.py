from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from typing import Any

from llm_router.messages import (
    ChatMessage,
    ChatResult,
    DoneEvent,
    StreamEvent,
    TextDeltaEvent,
    ToolCall,
    ToolCallEvent,
    ToolDefinition,
    parse_tool_arguments,
)
from llm_router.model import API_KEY_ENV_VARS, ModelSpec
from llm_router.providers.base import LLMProvider
from llm_router.retry import retry_with_backoff
from llm_router.timeout import call_with_timeout


class AnthropicProvider:
    def __init__(
        self,
        spec: ModelSpec,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.spec = spec
        self._explicit_base_url = base_url
        self._explicit_api_key = api_key

    def _api_key(self) -> str:
        if self._explicit_api_key:
            return self._explicit_api_key
        for env_var in API_KEY_ENV_VARS["anthropic"]:
            value = os.environ.get(env_var)
            if value:
                return value
        raise RuntimeError("ANTHROPIC_API_KEY is required for Anthropic models.")

    def _client(self):
        import anthropic

        kwargs: dict[str, Any] = {"api_key": self._api_key()}
        if self._explicit_base_url and self._explicit_base_url.strip():
            kwargs["base_url"] = self._explicit_base_url.strip()
        return anthropic.Anthropic(**kwargs)

    def _messages_payload(
        self,
        messages: Sequence[ChatMessage],
    ) -> tuple[str | None, list[dict[str, Any]]]:
        system_parts: list[str] = []
        chat_messages: list[dict[str, Any]] = []
        for message in messages:
            if message.role == "system":
                stripped = message.content.strip()
                if stripped:
                    system_parts.append(stripped)
            elif message.role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": message.tool_call_id or "",
                    "content": message.content,
                }
                if (
                    chat_messages
                    and chat_messages[-1]["role"] == "user"
                    and isinstance(chat_messages[-1]["content"], list)
                ):
                    chat_messages[-1]["content"].append(block)
                else:
                    chat_messages.append({"role": "user", "content": [block]})
            elif message.role == "assistant" and message.tool_calls:
                blocks: list[dict[str, Any]] = []
                if message.content:
                    blocks.append({"type": "text", "text": message.content})
                for tc in message.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }
                    )
                chat_messages.append({"role": "assistant", "content": blocks})
            elif message.role in {"user", "assistant"}:
                chat_messages.append({"role": message.role, "content": message.content})
            else:
                chat_messages.append({"role": "user", "content": f"[{message.role}]\n{message.content}"})

        system = "\n\n".join(system_parts) if system_parts else None
        return system, chat_messages

    @staticmethod
    def _format_tools(tools: Sequence[ToolDefinition]) -> list[dict[str, Any]]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.parameters,
            }
            for tool in tools
        ]

    def _build_kwargs(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int,
        tools: Sequence[ToolDefinition] = (),
        temperature: float | None = None,
        stream: bool = False,
    ) -> dict[str, Any]:
        system, chat_messages = self._messages_payload(messages)
        kwargs: dict[str, Any] = {
            "model": self.spec.model_id,
            "max_tokens": max_tokens,
            "messages": chat_messages,
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = self._format_tools(tools)
        if temperature is not None:
            kwargs["temperature"] = temperature
        if stream:
            kwargs["stream"] = True
        return kwargs

    def _extract_text(self, resp) -> str:
        parts = [getattr(block, "text", "") for block in resp.content]
        text = "\n".join(p for p in parts if isinstance(p, str) and p).strip()
        if not text:
            raise RuntimeError("Anthropic returned no text")
        return text

    def _extract_result(self, resp) -> ChatResult:
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in resp.content:
            block_type = getattr(block, "type", None)
            if block_type == "tool_use":
                name = str(getattr(block, "name", ""))
                raw_id = getattr(block, "id", None)
                call_id = raw_id if isinstance(raw_id, str) and raw_id else f"call_{len(tool_calls)}"
                args = parse_tool_arguments(getattr(block, "input", {}), name)
                tool_calls.append(ToolCall(id=call_id, name=name, arguments=args))
            else:
                block_text = getattr(block, "text", None)
                if isinstance(block_text, str) and block_text:
                    text_parts.append(block_text)

        text = "\n".join(text_parts).strip()
        raw_stop = getattr(resp, "stop_reason", None)
        stop_reason = raw_stop if isinstance(raw_stop, str) else None
        if not text and not tool_calls:
            raise RuntimeError("Anthropic returned no text or tool calls")
        return ChatResult(text=text, tool_calls=tuple(tool_calls), stop_reason=stop_reason)

    def complete_chat_turn(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int = 2048,
        tools: Sequence[ToolDefinition] = (),
        temperature: float | None = None,
    ) -> ChatResult:
        client = self._client()
        kwargs = self._build_kwargs(
            messages,
            max_tokens=max_tokens,
            tools=tools,
            temperature=temperature,
        )

        def _request() -> ChatResult:
            resp = client.messages.create(**kwargs)
            return self._extract_result(resp)

        return retry_with_backoff(
            lambda: call_with_timeout(_request, default_timeout_s=90.0, provider="Anthropic"),
            retries=3,
            base_delay_s=1.0,
            max_delay_s=12.0,
        )

    def complete_chat(self, messages: Sequence[ChatMessage], *, max_tokens: int) -> str:
        result = self.complete_chat_turn(messages, max_tokens=max_tokens)
        if not result.text:
            raise RuntimeError("Anthropic returned no text")
        return result.text

    def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int = 2048,
        tools: Sequence[ToolDefinition] = (),
        temperature: float | None = None,
    ) -> Iterator[StreamEvent]:
        client = self._client()
        kwargs = self._build_kwargs(
            messages,
            max_tokens=max_tokens,
            tools=tools,
            temperature=temperature,
            stream=True,
        )
        stream = retry_with_backoff(
            lambda: call_with_timeout(
                lambda: client.messages.create(**kwargs),
                default_timeout_s=90.0,
                provider="Anthropic",
            ),
            retries=3,
            base_delay_s=1.0,
            max_delay_s=12.0,
        )
        return self._iter_stream(stream)

    @staticmethod
    def _iter_stream(stream: Any) -> Iterator[StreamEvent]:
        text_parts: list[str] = []
        completed_tools: list[ToolCall] = []
        active_tools: dict[int, dict[str, Any]] = {}
        stop_reason: str | None = None

        def _finalize_tool(index: int, entry: dict[str, Any]) -> ToolCall:
            name = entry["name"]
            raw_json = "".join(entry["json_parts"]).strip()
            if raw_json:
                args = parse_tool_arguments(raw_json, name)
            else:
                args = parse_tool_arguments(entry["initial_input"], name)
            return ToolCall(id=entry["id"] or f"call_{index}", name=name, arguments=args)

        try:
            for event in stream:
                event_type = getattr(event, "type", None)
                if event_type == "content_block_start":
                    block = getattr(event, "content_block", None)
                    if getattr(block, "type", None) == "tool_use":
                        raw_index = getattr(event, "index", None)
                        index = raw_index if isinstance(raw_index, int) else len(active_tools)
                        active_tools[index] = {
                            "id": getattr(block, "id", None) or f"call_{index}",
                            "name": str(getattr(block, "name", "")),
                            "initial_input": getattr(block, "input", {}),
                            "json_parts": [],
                        }
                elif event_type == "content_block_delta":
                    delta = getattr(event, "delta", None)
                    delta_type = getattr(delta, "type", None)
                    if delta_type == "text_delta":
                        chunk_text = getattr(delta, "text", None)
                        if isinstance(chunk_text, str) and chunk_text:
                            text_parts.append(chunk_text)
                            yield TextDeltaEvent(text=chunk_text)
                    elif delta_type == "input_json_delta":
                        raw_index = getattr(event, "index", None)
                        index = raw_index if isinstance(raw_index, int) else 0
                        partial = getattr(delta, "partial_json", None)
                        if index in active_tools and isinstance(partial, str) and partial:
                            active_tools[index]["json_parts"].append(partial)
                elif event_type == "content_block_stop":
                    raw_index = getattr(event, "index", None)
                    index = raw_index if isinstance(raw_index, int) else -1
                    entry = active_tools.pop(index, None)
                    if entry is not None:
                        tc = _finalize_tool(index, entry)
                        completed_tools.append(tc)
                        yield ToolCallEvent(tool_call=tc)
                elif event_type == "message_delta":
                    delta = getattr(event, "delta", None)
                    sr = getattr(delta, "stop_reason", None)
                    if isinstance(sr, str) and sr:
                        stop_reason = sr
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()

        for index in sorted(active_tools):
            tc = _finalize_tool(index, active_tools[index])
            completed_tools.append(tc)
            yield ToolCallEvent(tool_call=tc)

        result = ChatResult(
            text="".join(text_parts),
            tool_calls=tuple(completed_tools),
            stop_reason=stop_reason,
        )
        yield DoneEvent(result=result)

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


def build_anthropic_provider(
    spec: ModelSpec,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
) -> LLMProvider:
    return AnthropicProvider(spec, base_url=base_url, api_key=api_key)
