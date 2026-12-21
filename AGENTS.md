# Agent guide for llm-router

- Repo: https://github.com/Harrinive/llm-router
- Companion non-LLM repo: https://github.com/Harrinive/app-commons
- Local path: `Programs/Packages/llm-router/`
- License: MIT

## Layout

```text
llm-router/
├── python/     Python package (`llm_router`), installable via #subdirectory=python
├── ts/         TypeScript package (`@harrinive/llm-router`), Cloudflare Workers + Node.js 22+
└── .github/workflows/ci.yml
```

## Rules

1. Keep provider keys, aliases, bare-model auto-detection, and environment variable names aligned between `python/` and `ts/`.
2. Never pass API keys in URL query strings. Gemini must send `x-goog-api-key` as a header.
3. Keep `ts/src/` free of mandatory Node-only globals or runtime dependencies so Cloudflare Workers bundles stay clean (`@cursor/sdk` loads lazily inside `cursorChat` only).
4. Mock all provider SDK and HTTP calls in tests. Never require live API keys in unit tests.
5. Pin `@v0.x.y` tags in consumer repositories (`Cycloud`, `Scheduled Tasks`, `mini-surveys-web`).
