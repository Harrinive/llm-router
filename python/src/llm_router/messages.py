from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    parameters: dict[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    thought_signature: str | None = None


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None
    reasoning: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.tool_calls, tuple):
            object.__setattr__(self, "tool_calls", tuple(self.tool_calls))


@dataclass(frozen=True)
class ChatResult:
    text: str
    tool_calls: tuple[ToolCall, ...] = ()
    stop_reason: str | None = None
    reasoning: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.tool_calls, tuple):
            object.__setattr__(self, "tool_calls", tuple(self.tool_calls))


@dataclass(frozen=True)
class TextDeltaEvent:
    text: str
    type: Literal["text_delta"] = "text_delta"


@dataclass(frozen=True)
class ReasoningDeltaEvent:
    text: str
    type: Literal["reasoning_delta"] = "reasoning_delta"


@dataclass(frozen=True)
class ToolCallEvent:
    tool_call: ToolCall
    type: Literal["tool_call"] = "tool_call"


@dataclass(frozen=True)
class DoneEvent:
    result: ChatResult
    type: Literal["done"] = "done"


StreamEvent = TextDeltaEvent | ReasoningDeltaEvent | ToolCallEvent | DoneEvent


def parse_tool_arguments(raw: Any, tool_name: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON tool arguments for {tool_name!r}: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"Tool arguments for {tool_name!r} must decode to a JSON object.")
        return parsed
    raise ValueError(f"Unsupported tool arguments type for {tool_name!r}: {type(raw).__name__}.")


def messages_to_prompt(messages: Sequence[ChatMessage]) -> str:
    parts: list[str] = []
    for message in messages:
        content = message.content.strip()
        if message.role == "system":
            if content:
                parts.append(f"[System instructions]\n{content}")
        elif message.role == "user":
            if content:
                parts.append(content)
        else:
            body_parts: list[str] = []
            if content:
                body_parts.append(content)
            for tc in message.tool_calls:
                args = json.dumps(tc.arguments, separators=(",", ":"), sort_keys=True)
                body_parts.append(f"[tool_call:{tc.name}({args})]")
            if body_parts:
                parts.append(f"[{message.role}]\n" + "\n".join(body_parts))
    return "\n\n".join(part for part in parts if part)
