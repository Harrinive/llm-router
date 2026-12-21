# @harrinive/llm-router

Multi-provider LLM router for Cloudflare Workers and Node.js 22+. Mirrors the Python `llm-router` package in `../python/`.

The package has zero runtime dependencies and uses standard `fetch`, `ReadableStream`, `TextDecoder`, and `AbortSignal`. `@cursor/sdk` is an optional peer dependency loaded dynamically only when a `cursor:` model runs.

## Providers and model strings

Split happens on the first colon so model IDs with colons remain intact.

```text
openai:gpt-6-luna
anthropic:claude-sonnet-5-5
claude:claude-opus-5-5                       # alias for anthropic
gemini:gemini-2.5-flash
google:gemini-2.5-pro                        # alias for gemini
deepseek:deepseek-chat
openrouter:google/gemini-2.5-flash:free
openai-compat:qwen2.5:14b
openai_compat:llama3.3                       # alias for openai-compat
compat:mistral-small                         # alias for openai-compat
cursor:composer-2.5
composer-2.5                                 # auto-detect cursor
auto                                         # auto-detect cursor
claude-haiku-4-5                             # auto-detect anthropic
gemini-2.5-flash                             # auto-detect gemini
deepseek-reasoner                            # auto-detect deepseek
gpt-4o                                       # default openai
```

## Usage

### Text completion

```typescript
import { completeChat } from '@harrinive/llm-router';

const text = await completeChat(
	env,
	[
		{ role: 'system', content: 'Answer in one sentence.' },
		{ role: 'user', content: 'What is a fluxonium qubit?' },
	],
	{ model: 'gemini:gemini-2.5-flash', maxTokens: 256 },
);
```

### Tool calling

```typescript
import { completeChatTurn, type ToolDefinition } from '@harrinive/llm-router';

const tools: ToolDefinition[] = [
	{
		name: 'get_weather',
		description: 'Return current weather for a city.',
		parameters: {
			type: 'object',
			properties: { city: { type: 'string' } },
			required: ['city'],
		},
	},
];

const turn = await completeChatTurn(env, [{ role: 'user', content: 'Weather in Tokyo?' }], {
	model: 'anthropic:claude-sonnet-4-6',
	tools,
});
```

### Streaming

```typescript
import { streamChat } from '@harrinive/llm-router';

for await (const event of streamChat(env, [{ role: 'user', content: 'Write a haiku.' }], {
	model: 'openrouter:google/gemini-2.5-flash:free',
})) {
	if (event.type === 'text_delta') {
		process.stdout.write(event.text);
	} else if (event.type === 'tool_call') {
		console.log('tool call', event.toolCall);
	} else if (event.type === 'done') {
		console.log('stop reason', event.result.stopReason);
	}
}
```

## Environment variables

| Variable | Provider | Default |
|----------|----------|---------|
| `OPENAI_API_KEY` | OpenAI | None |
| `OPENAI_BASE_URL` | OpenAI | `https://api.openai.com/v1` |
| `ANTHROPIC_API_KEY` | Anthropic | None |
| `GEMINI_API_KEY` | Gemini | None |
| `GOOGLE_API_KEY` | Gemini fallback | None |
| `DEEPSEEK_API_KEY` | DeepSeek | None |
| `DEEPSEEK_BASE_URL` | DeepSeek | `https://api.deepseek.com/v1` |
| `OPENROUTER_API_KEY` | OpenRouter | None |
| `OPENROUTER_BASE_URL` | OpenRouter | `https://openrouter.ai/api/v1` |
| `OPENAI_COMPAT_API_KEY` | OpenAI-compatible (optional) | None |
| `OPENAI_COMPAT_BASE_URL` | OpenAI-compatible | None |
| `CURSOR_API_KEY` | Cursor | None |
| `CURSOR_LLM_RUNTIME` | Cursor (`local` or `cloud`) | Auto |
| `CURSOR_CLOUD_REPO` | Cursor cloud | None |
| `CURSOR_CLOUD_REF` | Cursor cloud git ref | `main` |
| `CURSOR_LOCAL_CWD` | Cursor local working directory | `process.cwd()` |
| `NODE_ENV` | Cursor runtime fallback | None |

Pass `options.apiKey`, `options.baseUrl`, `options.fetch`, or `options.signal` to override environment defaults per request.

## Development

```bash
npm install --no-audit --no-fund
npm run typecheck
npm run build
npm test
```
