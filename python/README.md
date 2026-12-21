# llm-router

Multi-provider LLM gateway for Cursor, OpenAI, Anthropic, Gemini, DeepSeek, OpenRouter, and OpenAI-compatible servers.

## Related package

This directory holds the Python implementation. The TypeScript sibling lives in `ts/` with shared model-slug conventions. Keep provider slugs and environment variable names aligned when changing either package.

## Model strings

`parse_model()` splits on the first colon so model IDs containing colons stay intact. Bare model names auto-detect their provider by prefix.

```text
cursor:composer-2.5
openai:gpt-5.5
anthropic:claude-sonnet-4-6
claude:claude-opus-4-8                    # alias for anthropic
gemini:gemini-2.5-flash
google:gemini-2.5-pro                     # alias for gemini
deepseek:deepseek-chat
openrouter:google/gemini-2.5-flash:free
openai-compat:qwen2.5:14b                 # aliases: openai_compat, compat
composer-2.5                              # auto-detect cursor (also "auto")
claude-sonnet-4-6                         # auto-detect anthropic
gemini-2.5-flash                          # auto-detect gemini
deepseek-reasoner                         # auto-detect deepseek
gpt-5.5                                   # auto-detect openai
```

## Usage

### JSON and single-turn chat

```python
from llm_router import (
	ChatMessage,
	call_llm_json,
	create_chat_client,
	parse_model,
	transcribe_audio,
)

text = call_llm_json("openai:gpt-4.1-mini", ["Summarize this payload.", 'payload={"a":1}'])

client = create_chat_client(backend="anthropic", model="claude-sonnet-4-6")
if client:
	reply = client.complete([ChatMessage("user", "Hello")], max_tokens=256)
```

### Tool calling and streaming

Use `complete_chat_turn()` for one assistant turn with optional tool definitions and `stream_chat()` to receive `TextDeltaEvent`, `ToolCallEvent`, and `DoneEvent` items as they arrive. `ProviderChatClient` exposes the same capabilities as `complete_turn()` and `stream()`.

```python
from llm_router import (
	ChatMessage,
	DoneEvent,
	TextDeltaEvent,
	ToolCallEvent,
	ToolDefinition,
	complete_chat_turn,
	stream_chat,
)

weather_tool = ToolDefinition(
	name="get_weather",
	description="Get current weather for a city.",
	parameters={
		"type": "object",
		"properties": {"city": {"type": "string"}},
		"required": ["city"],
	},
)

result = complete_chat_turn(
	"gemini:gemini-2.5-flash",
	[ChatMessage("user", "What is the weather in Boston?")],
	tools=[weather_tool],
)

for event in stream_chat(
	"openrouter:google/gemini-2.5-flash:free",
	[ChatMessage("user", "Write a haiku about routing.")],
):
	if isinstance(event, TextDeltaEvent):
		print(event.text, end="", flush=True)
	elif isinstance(event, ToolCallEvent):
		print(event.tool_call)
	elif isinstance(event, DoneEvent):
		print("\nStop reason:", event.result.stop_reason)
```

Passing `tools` to the `cursor` provider raises `ValueError`. Streaming on `cursor` falls back to one `TextDeltaEvent` followed by one `DoneEvent`.

### Audio transcription

`transcribe_audio()` is a separate file-based capability, not a chat-message shortcut. It accepts the same provider-prefixed model strings as the rest of the package and returns a `TranscriptionResult`. `text` is the transcript string. `payload` is the provider's full response, keeping speaker segments, timestamps, usage, and any other returned field. The OpenAI provider supports optional `language`, `prompt`, `response_format`, `timestamp_granularities`, `chunking_strategy`, and `temperature` arguments. Speaker labels require `openai:gpt-4o-transcribe-diarize` with `response_format="diarized_json"`. Audio longer than 30 seconds also requires `chunking_strategy="auto"`. Providers that do not expose file transcription raise `ValueError`.

## Environment

The `gemini` provider calls the Gemini Developer REST API using Python's `urllib.request` module and sends the API key in the `x-goog-api-key` header. It requires no extra SDK install. `deepseek`, `openrouter`, and `openai-compat` reuse the `openai` extra.

| Variable | Provider | Notes |
|----------|----------|-------|
| `CURSOR_API_KEY` | Cursor | Optional `CURSOR_LLM_RUNTIME`, `CURSOR_CLOUD_REPO` |
| `OPENAI_API_KEY` | OpenAI | Fallback `OPENAI_APIKEY`, `OPENAI_API_TOKEN`; optional `OPENAI_BASE_URL` |
| `ANTHROPIC_API_KEY` | Anthropic | |
| `GEMINI_API_KEY` | Gemini | Fallback `GOOGLE_API_KEY`; optional `GEMINI_BASE_URL` |
| `DEEPSEEK_API_KEY` | DeepSeek | Default base URL `https://api.deepseek.com/v1`; override `DEEPSEEK_BASE_URL` |
| `OPENROUTER_API_KEY` | OpenRouter | Default base URL `https://openrouter.ai/api/v1`; override `OPENROUTER_BASE_URL` |
| `OPENAI_COMPAT_API_KEY` | OpenAI-compatible | Base URL from `OPENAI_COMPAT_BASE_URL` or per-call `base_url` |
| `AI_BACKEND`, `AI_MODEL` | `create_chat_client()` | Defaults for Cycloud-compatible callers |
| `LLM_CALL_TIMEOUT_S` | All providers | Per-call timeout override in seconds |

Install extras with `pip install "llm-router[cursor,openai,anthropic]"` or `pip install "llm-router[all]"`.
