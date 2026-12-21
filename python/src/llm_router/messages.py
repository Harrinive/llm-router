from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str


def messages_to_prompt(messages: list[ChatMessage] | tuple[ChatMessage, ...]) -> str:
    parts: list[str] = []
    for message in messages:
        if message.role == "system":
            parts.append(f"[System instructions]\n{message.content.strip()}")
        elif message.role == "user":
            parts.append(message.content.strip())
        else:
            parts.append(f"[{message.role}]\n{message.content.strip()}")
    return "\n\n".join(part for part in parts if part)
