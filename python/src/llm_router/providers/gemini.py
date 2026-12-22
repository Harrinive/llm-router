from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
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

_DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


def _socket_timeout_s(default_timeout_s: float = 90.0) -> float:
    raw = os.environ.get("LLM_CALL_TIMEOUT_S", "").strip()
    return float(raw) if raw else default_timeout_s


def _is_null_only_schema(schema: dict[str, Any]) -> bool:
    raw_type = schema.get("type")
    return isinstance(raw_type, str) and raw_type.lower() == "null"


def _sanitize_gemini_schema(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}

    out: dict[str, Any] = {}

    raw_type = raw.get("type")
    if isinstance(raw_type, str):
        out["type"] = raw_type
    elif isinstance(raw_type, list):
        string_types = [item for item in raw_type if isinstance(item, str)]
        has_null = any(item.lower() == "null" for item in string_types)
        non_null = next((item for item in string_types if item.lower() != "null"), None)
        if non_null is not None:
            out["type"] = non_null
        if has_null:
            out["nullable"] = True

    if isinstance(raw.get("format"), str):
        out["format"] = raw["format"]
    if isinstance(raw.get("description"), str):
        out["description"] = raw["description"]
    if isinstance(raw.get("nullable"), bool):
        out["nullable"] = raw["nullable"]

    if isinstance(raw.get("enum"), list):
        enum_strings = [item for item in raw["enum"] if isinstance(item, str)]
        if enum_strings:
            out["enum"] = enum_strings
    elif isinstance(raw.get("const"), str):
        out["enum"] = [raw["const"]]
        if "type" not in out:
            out["type"] = "string"

    for key in ("minItems", "maxItems"):
        val = raw.get(key)
        if isinstance(val, (int, float, str)) and not isinstance(val, bool):
            out[key] = val
    for key in ("minimum", "maximum"):
        val = raw.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            out[key] = val

    if isinstance(raw.get("propertyOrdering"), list):
        ordering = [item for item in raw["propertyOrdering"] if isinstance(item, str)]
        if ordering:
            out["propertyOrdering"] = ordering

    if isinstance(raw.get("items"), dict):
        out["items"] = _sanitize_gemini_schema(raw["items"])

    sanitized_props: dict[str, dict[str, Any]] | None = None
    if isinstance(raw.get("properties"), dict):
        props: dict[str, dict[str, Any]] = {}
        for key, value in raw["properties"].items():
            if isinstance(key, str) and isinstance(value, dict):
                props[key] = _sanitize_gemini_schema(value)
        if props:
            sanitized_props = props
            out["properties"] = props

    if isinstance(raw.get("required"), list):
        required = [
            item
            for item in raw["required"]
            if isinstance(item, str) and (sanitized_props is None or item in sanitized_props)
        ]
        if required:
            out["required"] = required

    union_variants = raw.get("anyOf") if isinstance(raw.get("anyOf"), list) else raw.get("oneOf")
    if isinstance(union_variants, list):
        dict_variants = [item for item in union_variants if isinstance(item, dict)]
        has_null_branch = any(_is_null_only_schema(branch) for branch in dict_variants)
        non_null_branches = [
            sanitized
            for branch in dict_variants
            if not _is_null_only_schema(branch)
            and (sanitized := _sanitize_gemini_schema(branch))
        ]
        if has_null_branch and len(non_null_branches) == 1 and "type" not in out:
            out.update(non_null_branches[0])
            out["nullable"] = True
        elif non_null_branches:
            out["anyOf"] = non_null_branches
            if has_null_branch:
                out["nullable"] = True

    return out


def _build_function_declaration(tool: ToolDefinition) -> dict[str, Any]:
    declaration: dict[str, Any] = {
        "name": tool.name,
        "description": tool.description,
    }
    sanitized = _sanitize_gemini_schema(tool.parameters)
    is_empty_object = (
        isinstance(sanitized.get("type"), str)
        and sanitized["type"].lower() == "object"
        and not sanitized.get("properties")
    )
    if sanitized and not is_empty_object:
        declaration["parameters"] = sanitized
    return declaration


def _parse_tool_response_content(content: str) -> dict[str, Any]:
    text = content.strip()
    if not text:
        return {"result": ""}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {"result": content}
    if isinstance(parsed, dict):
        return parsed
    return {"result": parsed}


class GeminiProvider:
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
        for env_var in API_KEY_ENV_VARS["gemini"]:
            value = os.environ.get(env_var)
            if value:
                return value
        raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY is required for Gemini models.")

    def _base_url(self) -> str:
        if self._explicit_base_url and self._explicit_base_url.strip():
            return self._explicit_base_url.strip().rstrip("/")
        from_env = os.environ.get("GEMINI_BASE_URL", "").strip()
        if from_env:
            return from_env.rstrip("/")
        return _DEFAULT_GEMINI_BASE_URL

    def _endpoint_url(self, *, stream: bool) -> str:
        model_id = self.spec.model_id.removeprefix("models/")
        encoded = urllib.parse.quote(model_id, safe="")
        base = self._base_url()
        if stream:
            return f"{base}/models/{encoded}:streamGenerateContent?alt=sse"
        return f"{base}/models/{encoded}:generateContent"

    def _build_request(self, payload: dict[str, Any], *, stream: bool) -> urllib.request.Request:
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key(),
        }
        return urllib.request.Request(
            self._endpoint_url(stream=stream),
            data=body,
            headers=headers,
            method="POST",
        )

    @staticmethod
    def _open_response(request: urllib.request.Request, *, timeout_s: float) -> Any:
        try:
            return urllib.request.urlopen(request, timeout=timeout_s)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace").strip()[:500]
            except Exception:
                detail = str(exc.reason)
            raise RuntimeError(f"Gemini API error ({exc.code}): {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Gemini request failed: {exc.reason}") from exc

    @staticmethod
    def _build_payload(
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int | None = None,
        tools: Sequence[ToolDefinition] = (),
        temperature: float | None = None,
        response_mime_type: str | None = None,
    ) -> dict[str, Any]:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        tool_names_by_id: dict[str, str] = {}

        for message in messages:
            if message.role == "system":
                stripped = message.content.strip()
                if stripped:
                    system_parts.append(stripped)
                continue

            if message.role == "assistant":
                parts: list[dict[str, Any]] = []
                if message.content:
                    parts.append({"text": message.content})
                for tc in message.tool_calls:
                    tool_names_by_id[tc.id] = tc.name
                    part: dict[str, Any] = {"functionCall": {"name": tc.name, "args": tc.arguments}}
                    if tc.thought_signature:
                        part["thoughtSignature"] = tc.thought_signature
                    parts.append(part)
                if parts:
                    contents.append({"role": "model", "parts": parts})
                continue

            if message.role == "tool":
                fn_name = (
                    message.name
                    or (tool_names_by_id.get(message.tool_call_id) if message.tool_call_id else None)
                    or message.tool_call_id
                    or "tool"
                )
                fn_part = {
                    "functionResponse": {
                        "name": fn_name,
                        "response": _parse_tool_response_content(message.content),
                    }
                }
                if (
                    contents
                    and contents[-1]["role"] == "user"
                    and all("functionResponse" in part for part in contents[-1]["parts"])
                ):
                    contents[-1]["parts"].append(fn_part)
                else:
                    contents.append({"role": "user", "parts": [fn_part]})
                continue

            if message.role == "user":
                contents.append({"role": "user", "parts": [{"text": message.content}]})
            else:
                contents.append(
                    {"role": "user", "parts": [{"text": f"[{message.role}]\n{message.content}"}]}
                )

        payload: dict[str, Any] = {"contents": contents}
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [_build_function_declaration(tool) for tool in tools]
                }
            ]

        generation_config: dict[str, Any] = {}
        if max_tokens is not None:
            generation_config["maxOutputTokens"] = max_tokens
        if temperature is not None:
            generation_config["temperature"] = temperature
        if response_mime_type is not None:
            generation_config["responseMimeType"] = response_mime_type
        if generation_config:
            payload["generationConfig"] = generation_config

        return payload

    @staticmethod
    def _extract_candidate_parts(
        body: dict[str, Any],
        *,
        call_counter: int = 0,
    ) -> tuple[list[str], list[ToolCall], str | None, int]:
        candidates = body.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            return [], [], None, call_counter
        candidate = candidates[0]
        if not isinstance(candidate, dict):
            return [], [], None, call_counter

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        content = candidate.get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        if isinstance(parts, list):
            for part in parts:
                if not isinstance(part, dict) or part.get("thought") is True:
                    continue
                text_val = part.get("text")
                if isinstance(text_val, str) and text_val:
                    text_parts.append(text_val)
                fc = part.get("functionCall")
                if isinstance(fc, dict):
                    name = fc.get("name")
                    if isinstance(name, str) and name:
                        raw_id = fc.get("id")
                        call_id = raw_id if isinstance(raw_id, str) and raw_id else f"call_{call_counter}"
                        call_counter += 1
                        args = parse_tool_arguments(fc.get("args"), name)
                        raw_sig = part.get("thoughtSignature")
                        thought_sig = raw_sig if isinstance(raw_sig, str) and raw_sig else None
                        tool_calls.append(
                            ToolCall(
                                id=call_id,
                                name=name,
                                arguments=args,
                                thought_signature=thought_sig,
                            )
                        )

        raw_reason = candidate.get("finishReason")
        stop_reason = raw_reason if isinstance(raw_reason, str) and raw_reason else None
        return text_parts, tool_calls, stop_reason, call_counter

    def _post_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        request = self._build_request(payload, stream=False)

        def _request() -> dict[str, Any]:
            timeout_s = _socket_timeout_s(90.0)
            resp = self._open_response(request, timeout_s=timeout_s)
            try:
                raw = resp.read().decode("utf-8")
            finally:
                close = getattr(resp, "close", None)
                if callable(close):
                    close()
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise RuntimeError("Gemini returned a non-object JSON payload")
            return parsed

        return retry_with_backoff(
            lambda: call_with_timeout(_request, default_timeout_s=90.0, provider="Gemini"),
            retries=3,
            base_delay_s=1.0,
            max_delay_s=12.0,
        )

    def complete_chat_turn(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int = 2048,
        tools: Sequence[ToolDefinition] = (),
        temperature: float | None = None,
    ) -> ChatResult:
        payload = self._build_payload(
            messages,
            max_tokens=max_tokens,
            tools=tools,
            temperature=temperature,
        )
        body = self._post_json(payload)
        text_parts, tool_calls, stop_reason, _ = self._extract_candidate_parts(body)
        text = "".join(text_parts).strip()
        if not text and not tool_calls:
            raise RuntimeError("Gemini returned no text or tool calls")
        return ChatResult(text=text, tool_calls=tuple(tool_calls), stop_reason=stop_reason)

    def complete_chat(self, messages: Sequence[ChatMessage], *, max_tokens: int) -> str:
        result = self.complete_chat_turn(messages, max_tokens=max_tokens)
        if not result.text:
            raise RuntimeError("Gemini returned no text")
        return result.text

    def complete_json(self, user_parts: Sequence[str], *, system_prompt: str) -> str:
        messages = [
            ChatMessage("system", system_prompt),
            ChatMessage("user", "\n\n".join(user_parts)),
        ]
        payload = self._build_payload(
            messages,
            response_mime_type="application/json",
        )
        body = self._post_json(payload)
        text_parts, _, _, _ = self._extract_candidate_parts(body)
        text = "".join(text_parts).strip()
        if not text:
            raise RuntimeError("Gemini returned no text")
        return text

    def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int = 2048,
        tools: Sequence[ToolDefinition] = (),
        temperature: float | None = None,
    ) -> Iterator[StreamEvent]:
        payload = self._build_payload(
            messages,
            max_tokens=max_tokens,
            tools=tools,
            temperature=temperature,
        )
        request = self._build_request(payload, stream=True)
        resp = retry_with_backoff(
            lambda: call_with_timeout(
                lambda: self._open_response(request, timeout_s=_socket_timeout_s(90.0)),
                default_timeout_s=90.0,
                provider="Gemini",
            ),
            retries=3,
            base_delay_s=1.0,
            max_delay_s=12.0,
        )
        return self._iter_sse_response(resp)

    def _iter_sse_response(self, resp: Any) -> Iterator[StreamEvent]:
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        stop_reason: str | None = None
        call_counter = 0
        data_lines: list[str] = []

        def _flush_event() -> Iterator[StreamEvent]:
            nonlocal stop_reason, call_counter
            if not data_lines:
                return
            raw_payload = "\n".join(data_lines).strip()
            data_lines.clear()
            if not raw_payload or raw_payload == "[DONE]":
                return
            chunk = json.loads(raw_payload)
            if not isinstance(chunk, dict):
                return
            chunk_texts, chunk_tools, chunk_reason, call_counter = self._extract_candidate_parts(
                chunk,
                call_counter=call_counter,
            )
            for delta in chunk_texts:
                text_parts.append(delta)
                yield TextDeltaEvent(text=delta)
            for tc in chunk_tools:
                tool_calls.append(tc)
                yield ToolCallEvent(tool_call=tc)
            if chunk_reason:
                stop_reason = chunk_reason

        try:
            for raw_line in resp:
                line = (
                    raw_line.decode("utf-8") if isinstance(raw_line, (bytes, bytearray)) else str(raw_line)
                ).rstrip("\r\n")
                if line == "":
                    yield from _flush_event()
                elif line.startswith("data:"):
                    value = line[5:]
                    if value.startswith(" "):
                        value = value[1:]
                    data_lines.append(value)
            yield from _flush_event()
        finally:
            close = getattr(resp, "close", None)
            if callable(close):
                close()

        result = ChatResult(
            text="".join(text_parts),
            tool_calls=tuple(tool_calls),
            stop_reason=stop_reason,
        )
        yield DoneEvent(result=result)


def build_gemini_provider(
    spec: ModelSpec,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
) -> LLMProvider:
    return GeminiProvider(spec, base_url=base_url, api_key=api_key)
