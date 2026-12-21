# llm-router

Multi-provider LLM gateway with aligned Python (`python/`) and TypeScript (`ts/`) packages. Extracted from `Harrinive/toolbox` so web apps, Cloudflare Workers, and scheduled jobs share one model-slug and environment-variable contract.

## Supported providers

| Prefix | Aliases | Auto-detected bare models | API key env | Default base URL |
|--------|---------|---------------------------|-------------|------------------|
| `openai:` | — | fallback for unprefixed IDs | `OPENAI_API_KEY` | `https://api.openai.com/v1` (`OPENAI_BASE_URL`) |
| `anthropic:` | `claude:` | `claude-*` | `ANTHROPIC_API_KEY` | Anthropic Messages API |
| `gemini:` | `google:` | `gemini-*` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | Gemini Developer REST API (`x-goog-api-key` header) |
| `deepseek:` | — | `deepseek-*` | `DEEPSEEK_API_KEY` | `https://api.deepseek.com/v1` (`DEEPSEEK_BASE_URL`) |
| `openrouter:` | — | — | `OPENROUTER_API_KEY` | `https://openrouter.ai/api/v1` (`OPENROUTER_BASE_URL`) |
| `openai-compat:` | `openai_compat:`, `compat:` | — | `OPENAI_COMPAT_API_KEY` | `OPENAI_COMPAT_BASE_URL` |
| `cursor:` | — | `composer-*`, `auto` | `CURSOR_API_KEY` | Cursor Agent SDK (local or cloud) |

Model slugs split on the first colon, so OpenRouter IDs such as `openrouter:google/gemini-2.5-flash:free` keep trailing tags intact.

## Capabilities

- Text chat completion (`create_chat_client().complete` in Python, `completeChat` in TypeScript)
- Structured tool-calling turns (`complete_chat_turn` in Python, `completeChatTurn` in TypeScript)
- Real SSE streaming (`stream_chat` in Python, `streamChat` in TypeScript)
- Strict JSON batch completion (`call_llm_json` in Python)
- Audio transcription (`transcribe_audio` in Python on `openai:`)
- Zero required runtime dependencies in `ts/` so it runs natively on Cloudflare Workers and Node.js 22+

## Install

Python (pin a git tag):

```bash
pip install "llm-router[all] @ git+https://github.com/Harrinive/llm-router.git@v0.2.0#subdirectory=python"
```

TypeScript:

See [ts/README.md](ts/README.md) and [python/README.md](python/README.md).

## Development

```bash
# Python
cd python && PYTHONPATH=src pytest tests -v

# TypeScript
cd ts && npm ci && npm run typecheck && npm run build && npm test
```
