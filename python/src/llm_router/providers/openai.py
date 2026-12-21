from __future__ import annotations

import json
import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from llm_router.audio import TranscriptionRequest, TranscriptionResult, transcription_result_from_response
from llm_router.messages import (
    ChatMessage,
    ChatResult,
    DoneEvent,
    ReasoningDeltaEvent,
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


@dataclass(frozen=True)
class _OpenAIProviderDefaults:
    label: str
    api_key_env: tuple[str, ...]
    base_url_env: str
    default_base_url: str | None
    require_base_url: bool
    use_responses_api: bool


_OPENAI_PROVIDERS: dict[str, _OpenAIProviderDefaults] = {
    "openai": _OpenAIProviderDefaults(
        label="OpenAI",
        api_key_env=API_KEY_ENV_VARS["openai"],
        base_url_env="OPENAI_BASE_URL",
        default_base_url=None,
        require_base_url=False,
        use_responses_api=True,
    ),
    "deepseek": _OpenAIProviderDefaults(
        label="DeepSeek",
        api_key_env=API_KEY_ENV_VARS["deepseek"],
        base_url_env="DEEPSEEK_BASE_URL",
        default_base_url="https://api.deepseek.com/v1",
        require_base_url=False,
        use_responses_api=False,
    ),
    "openrouter": _OpenAIProviderDefaults(
        label="OpenRouter",
        api_key_env=API_KEY_ENV_VARS["openrouter"],
        base_url_env="OPENROUTER_BASE_URL",
        default_base_url="https://openrouter.ai/api/v1",
        require_base_url=False,
        use_responses_api=False,
    ),
    "openai-compat": _OpenAIProviderDefaults(
        label="OpenAI-compatible",
        api_key_env=API_KEY_ENV_VARS["openai-compat"],
        base_url_env="OPENAI_COMPAT_BASE_URL",
        default_base_url=None,
        require_base_url=True,
        use_responses_api=False,
    ),
}


class OpenAIProvider:
    def __init__(
        self,
        spec: ModelSpec,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_env: str | Sequence[str] | None = None,
        base_url_env: str | None = None,
        use_responses_api: bool | None = None,
    ) -> None:
        defaults = _OPENAI_PROVIDERS.get(spec.provider, _OPENAI_PROVIDERS["openai"])
        self.spec = spec
        self._provider_label = defaults.label
        self._explicit_base_url = base_url
        self._explicit_api_key = api_key
        if api_key_env is None:
            self.api_key_env = defaults.api_key_env
        elif isinstance(api_key_env, str):
            self.api_key_env = (api_key_env,)
        else:
            self.api_key_env = tuple(api_key_env)
        self.base_url_env = base_url_env if base_url_env is not None else defaults.base_url_env
        self.default_base_url = defaults.default_base_url
        self._require_base_url = defaults.require_base_url
        self._use_responses_api = (
            defaults.use_responses_api if use_responses_api is None else use_responses_api
        )

    def _api_key(self) -> str:
        if self._explicit_api_key:
            return self._explicit_api_key
        for env_var in self.api_key_env:
            value = os.environ.get(env_var)
            if value:
                return value
        expected = " or ".join(self.api_key_env)
        raise RuntimeError(f"{expected} is required for {self._provider_label} models.")

    def _base_url(self) -> str | None:
        if self._explicit_base_url and self._explicit_base_url.strip():
            return self._explicit_base_url.strip()
        if self.base_url_env:
            from_env = os.environ.get(self.base_url_env, "").strip()
            if from_env:
                return from_env
        if self.default_base_url:
            return self.default_base_url
        if self._require_base_url:
            raise RuntimeError(
                f"{self.base_url_env} or base_url is required for {self._provider_label} models."
            )
        return None

    def _client(self):
        from openai import OpenAI

        kwargs: dict[str, Any] = {"api_key": self._api_key()}
        base_url = self._base_url()
        if base_url:
            kwargs["base_url"] = base_url
        return OpenAI(**kwargs)

    @staticmethod
    def _format_message(
        message: ChatMessage, *, require_tool_reasoning: bool = False
    ) -> dict[str, Any]:
        if message.role == "tool":
            payload: dict[str, Any] = {"role": "tool", "content": message.content}
            if message.tool_call_id is not None:
                payload["tool_call_id"] = message.tool_call_id
            if message.name is not None:
                payload["name"] = message.name
            return payload

        if message.role == "assistant" and message.tool_calls:
            payload = {
                "role": "assistant",
                "content": message.content or None,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments, separators=(",", ":")),
                        },
                    }
                    for tc in message.tool_calls
                ],
            }
            if message.reasoning is not None:
                payload["reasoning_content"] = message.reasoning
            elif require_tool_reasoning:
                payload["reasoning_content"] = ""
            if message.name is not None:
                payload["name"] = message.name
            return payload

        payload = {"role": message.role, "content": message.content}
        if message.role == "assistant" and message.reasoning is not None:
            payload["reasoning_content"] = message.reasoning
        if message.name is not None:
            payload["name"] = message.name
        return payload

    @staticmethod
    def _format_tools(tools: Sequence[ToolDefinition]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in tools
        ]

    def _build_chat_params(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int,
        tools: Sequence[ToolDefinition] = (),
        temperature: float | None = None,
        stream: bool = False,
    ) -> dict[str, Any]:
        require_tool_reasoning = (
            self.spec.provider == "deepseek" and "reasoner" in self.spec.model_id
        )
        params: dict[str, Any] = {
            "model": self.spec.model_id,
            "messages": [
                self._format_message(m, require_tool_reasoning=require_tool_reasoning)
                for m in messages
            ],
        }
        if self.spec.provider == "openai" and self.spec.model_id.startswith("gpt-5"):
            params["max_completion_tokens"] = max_tokens
        else:
            params["max_tokens"] = max_tokens
        if tools:
            params["tools"] = self._format_tools(tools)
        if temperature is not None:
            params["temperature"] = temperature
        if stream:
            params["stream"] = True
        return params

    def complete_chat_turn(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int = 2048,
        tools: Sequence[ToolDefinition] = (),
        temperature: float | None = None,
    ) -> ChatResult:
        client = self._client()
        params = self._build_chat_params(
            messages,
            max_tokens=max_tokens,
            tools=tools,
            temperature=temperature,
        )

        def _request() -> ChatResult:
            resp = client.chat.completions.create(**params)
            if not resp or not resp.choices:
                raise RuntimeError(f"{self._provider_label} returned no text")
            choice = resp.choices[0]
            message = choice.message
            raw_content = getattr(message, "content", None)
            text = raw_content.strip() if isinstance(raw_content, str) else ""
            raw_reasoning = getattr(message, "reasoning_content", None)
            reasoning = raw_reasoning if isinstance(raw_reasoning, str) else None

            tool_calls: list[ToolCall] = []
            raw_tool_calls = getattr(message, "tool_calls", None)
            if isinstance(raw_tool_calls, (list, tuple)):
                for index, tc in enumerate(raw_tool_calls):
                    fn = getattr(tc, "function", None)
                    name = getattr(fn, "name", None)
                    if not isinstance(name, str) or not name:
                        continue
                    call_id = getattr(tc, "id", None)
                    resolved_id = call_id if isinstance(call_id, str) and call_id else f"call_{index}"
                    args_raw = getattr(fn, "arguments", "")
                    tool_calls.append(
                        ToolCall(
                            id=resolved_id,
                            name=name,
                            arguments=parse_tool_arguments(args_raw, name),
                        )
                    )

            finish_reason = getattr(choice, "finish_reason", None)
            stop_reason = finish_reason if isinstance(finish_reason, str) else None
            if not text and not tool_calls:
                raise RuntimeError(f"{self._provider_label} returned no text")
            return ChatResult(
                text=text,
                tool_calls=tuple(tool_calls),
                stop_reason=stop_reason,
                reasoning=reasoning,
            )

        return retry_with_backoff(
            lambda: call_with_timeout(
                _request,
                default_timeout_s=90.0,
                provider=self._provider_label,
            ),
            retries=3,
            base_delay_s=1.0,
            max_delay_s=12.0,
        )

    def complete_chat(self, messages: Sequence[ChatMessage], *, max_tokens: int) -> str:
        result = self.complete_chat_turn(messages, max_tokens=max_tokens)
        if not result.text:
            raise RuntimeError(f"{self._provider_label} returned no text")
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
        params = self._build_chat_params(
            messages,
            max_tokens=max_tokens,
            tools=tools,
            temperature=temperature,
            stream=True,
        )
        stream = retry_with_backoff(
            lambda: call_with_timeout(
                lambda: client.chat.completions.create(**params),
                default_timeout_s=90.0,
                provider=self._provider_label,
            ),
            retries=3,
            base_delay_s=1.0,
            max_delay_s=12.0,
        )
        return self._iter_stream(stream)

    @staticmethod
    def _iter_stream(stream: Any) -> Iterator[StreamEvent]:
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        saw_reasoning = False
        pending_tools: dict[int, dict[str, Any]] = {}
        stop_reason: str | None = None

        try:
            for chunk in stream:
                choices = getattr(chunk, "choices", None)
                if not choices:
                    continue
                choice = choices[0]
                finish_reason = getattr(choice, "finish_reason", None)
                if isinstance(finish_reason, str) and finish_reason:
                    stop_reason = finish_reason

                delta = getattr(choice, "delta", None)
                if delta is None:
                    continue

                reasoning_chunk = getattr(delta, "reasoning_content", None)
                if isinstance(reasoning_chunk, str):
                    saw_reasoning = True
                    if reasoning_chunk:
                        reasoning_parts.append(reasoning_chunk)
                        yield ReasoningDeltaEvent(text=reasoning_chunk)

                content = getattr(delta, "content", None)
                if isinstance(content, str) and content:
                    text_parts.append(content)
                    yield TextDeltaEvent(text=content)

                raw_tool_calls = getattr(delta, "tool_calls", None)
                if isinstance(raw_tool_calls, (list, tuple)):
                    for tc_delta in raw_tool_calls:
                        raw_index = getattr(tc_delta, "index", None)
                        index = raw_index if isinstance(raw_index, int) else 0
                        entry = pending_tools.setdefault(
                            index,
                            {"id": None, "name": "", "arguments_parts": []},
                        )
                        call_id = getattr(tc_delta, "id", None)
                        if isinstance(call_id, str) and call_id:
                            entry["id"] = call_id
                        fn = getattr(tc_delta, "function", None)
                        if fn is not None:
                            name = getattr(fn, "name", None)
                            if isinstance(name, str) and name and not entry["name"]:
                                entry["name"] = name
                            args_chunk = getattr(fn, "arguments", None)
                            if isinstance(args_chunk, str) and args_chunk:
                                entry["arguments_parts"].append(args_chunk)
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()

        completed_tools: list[ToolCall] = []
        for index in sorted(pending_tools):
            entry = pending_tools[index]
            name = entry["name"]
            if not name:
                continue
            resolved_id = entry["id"] or f"call_{index}"
            raw_args = "".join(entry["arguments_parts"])
            tool_call = ToolCall(
                id=resolved_id,
                name=name,
                arguments=parse_tool_arguments(raw_args, name),
            )
            completed_tools.append(tool_call)
            yield ToolCallEvent(tool_call=tool_call)

        result = ChatResult(
            text="".join(text_parts),
            tool_calls=tuple(completed_tools),
            stop_reason=stop_reason,
            reasoning="".join(reasoning_parts) if saw_reasoning else None,
        )
        yield DoneEvent(result=result)

    def complete_json(self, user_parts: Sequence[str], *, system_prompt: str) -> str:
        client = self._client()
        content = "\n\n".join(user_parts)
        payload = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ]

        if self._use_responses_api:
            def _request() -> str:
                resp = client.responses.create(model=self.spec.model_id, input=payload)
                return resp.output_text
        else:
            def _request() -> str:
                resp = client.chat.completions.create(
                    model=self.spec.model_id,
                    messages=payload,
                )
                raw = resp.choices[0].message.content if resp and resp.choices else ""
                text = raw.strip() if isinstance(raw, str) else ""
                if not text:
                    raise RuntimeError(f"{self._provider_label} returned no text")
                return text

        return retry_with_backoff(
            lambda: call_with_timeout(
                _request,
                default_timeout_s=90.0,
                provider=self._provider_label,
            ),
            retries=3,
            base_delay_s=1.0,
            max_delay_s=12.0,
        )

    def transcribe_audio(self, request: TranscriptionRequest) -> TranscriptionResult:
        client = self._client()

        def _request() -> TranscriptionResult:
            params: dict[str, Any] = {
                "file": request.audio_path,
                "model": self.spec.model_id,
            }
            if request.language is not None:
                params["language"] = request.language
            if request.prompt is not None:
                params["prompt"] = request.prompt
            if request.response_format is not None:
                params["response_format"] = request.response_format
            if request.timestamp_granularities:
                params["timestamp_granularities"] = list(request.timestamp_granularities)
            if request.chunking_strategy is not None:
                params["chunking_strategy"] = request.chunking_strategy
            if request.temperature is not None:
                params["temperature"] = request.temperature

            response = client.audio.transcriptions.create(**params)
            try:
                return transcription_result_from_response(response)
            except ValueError as exc:
                raise RuntimeError("OpenAI returned no transcription text") from exc

        return retry_with_backoff(
            lambda: call_with_timeout(_request, default_timeout_s=300.0, provider="OpenAI Audio"),
            retries=3,
            base_delay_s=1.0,
            max_delay_s=12.0,
        )


def build_openai_provider(
    spec: ModelSpec,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
) -> LLMProvider:
    return OpenAIProvider(spec, base_url=base_url, api_key=api_key)
