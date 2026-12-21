# llm-router

Multi-provider LLM gateway for Cursor, OpenAI, and Anthropic (Claude).

## Related package (Node)

This is the **Python** implementation in [toolbox](https://github.com/Harrinive/toolbox). There is a **TypeScript sibling** with the same model-slug conventions and providers:

| | Python (this package) | Node (sibling) |
|--|----------------------|----------------|
| **Repo** | `Harrinive/toolbox` | `Harrinive/create-playlist-web` |
| **Path** | `packages/llm-router/` | `apps/api/src/llm-router/` |
| **Import** | `from llm_router import …` | `import { completeChat, parseModel } from '../llm-router/index.js'` |
| **Used by** | Cycloud, batch jobs | Vibelist API (`create-playlist-api`) |

Keep **model strings**, env var names (`CURSOR_API_KEY`, `CURSOR_LLM_RUNTIME`, `CURSOR_CLOUD_REPO`), and provider behavior aligned when changing either package. Prefer fixing shared logic in both or extracting the Node copy into toolbox/npm when a second Node consumer appears.

## Model strings

```text
cursor:composer-2.5
openai:gpt-5.5
anthropic:claude-sonnet-4-6
claude:claude-opus-4-8    # alias for anthropic
composer-2.5              # auto-detect cursor
claude-sonnet-4-6         # auto-detect anthropic
gpt-5.5                   # auto-detect openai
```

## Usage

```python
from llm_router import (
    ChatMessage,
    call_llm_json,
    create_chat_client,
    parse_model,
    transcribe_audio,
)

text = call_llm_json("openai:gpt-4.1-mini", ["Summarize this payload.", "payload={\"a\":1}"])

transcript = transcribe_audio(
    "openai:gpt-4o-transcribe-diarize",
    "interview.m4a",
    language="zh",
    response_format="diarized_json",
    chunking_strategy="auto",
)
print(transcript.text)
for segment in transcript.payload["segments"]:
    print(segment["speaker"], segment["start"], segment["text"])

client = create_chat_client(backend="anthropic", model="claude-sonnet-4-6")
if client:
    reply = client.complete([ChatMessage("user", "Hello")], max_tokens=256)
```

### Audio transcription

`transcribe_audio()` is a separate file-based capability, not a chat-message
shortcut. It accepts the same provider-prefixed model strings as the rest of the
package and returns a `TranscriptionResult`. `text` is the transcript string.
`payload` is the provider's full response: speaker segments, timestamps, usage,
and any other returned field stay there. The OpenAI provider supports optional
`language`, `prompt`, `response_format`, `timestamp_granularities`,
`chunking_strategy`, and `temperature` arguments. Speaker labels require
`openai:gpt-4o-transcribe-diarize` with `response_format="diarized_json"`;
audio longer than 30 seconds also needs `chunking_strategy="auto"`. Providers
that do not expose file transcription raise an explicit error.

## Environment

| Variable | Provider |
|----------|----------|
| `CURSOR_API_KEY` | Cursor |
| `OPENAI_API_KEY` | OpenAI |
| `ANTHROPIC_API_KEY` | Anthropic |
| `AI_BACKEND`, `AI_MODEL` | `create_chat_client()` defaults (Cycloud-compatible) |

Install extras: `pip install "llm-router[cursor,openai,anthropic]"` or `[all]`.
