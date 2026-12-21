import type { LlmProvider, ModelSpec } from './types.js';

const PROVIDER_ALIASES: ReadonlyMap<string, LlmProvider> = new Map([
    ['openai', 'openai'],
    ['anthropic', 'anthropic'],
    ['claude', 'anthropic'],
    ['cursor', 'cursor'],
    ['gemini', 'gemini'],
    ['google', 'gemini'],
    ['deepseek', 'deepseek'],
    ['openrouter', 'openrouter'],
    ['openai-compat', 'openai-compat'],
    ['openai_compat', 'openai-compat'],
    ['compat', 'openai-compat'],
]);

const BARE_MODEL_RULES: ReadonlyArray<{
    readonly provider: LlmProvider;
    readonly match: (lowered: string) => boolean;
}> = [
    { provider: 'cursor', match: (s) => s === 'auto' || s.startsWith('composer-') },
    { provider: 'anthropic', match: (s) => s.startsWith('claude-') },
    { provider: 'gemini', match: (s) => s.startsWith('gemini-') },
    { provider: 'deepseek', match: (s) => s.startsWith('deepseek-') },
];

function normalizeProviderKey(providerKey: string): LlmProvider {
    const lowered = providerKey.trim().toLowerCase();
    const resolved = PROVIDER_ALIASES.get(lowered);
    if (resolved) {
        return resolved;
    }
    throw new Error(
        `Unknown model provider ${providerKey}. Use openai:, anthropic:, claude:, cursor:, gemini:, google:, deepseek:, openrouter:, openai-compat:, openai_compat:, or compat:.`
    );
}

export function parseModel(raw: string): ModelSpec {
    const text = raw.trim();
    if (!text) {
        throw new Error('Model id must be a non-empty string.');
    }

    const colon = text.indexOf(':');
    if (colon !== -1) {
        const prefix = text.slice(0, colon);
        const modelId = text.slice(colon + 1).trim();
        if (!modelId) {
            throw new Error(`Invalid model id ${raw}: missing model name after prefix.`);
        }
        return { provider: normalizeProviderKey(prefix), modelId };
    }

    const lowered = text.toLowerCase();
    for (const rule of BARE_MODEL_RULES) {
        if (rule.match(lowered)) {
            return { provider: rule.provider, modelId: text };
        }
    }
    return { provider: 'openai', modelId: text };
}

export function formatModel(spec: ModelSpec): string {
    return `${spec.provider}:${spec.modelId}`;
}

export function formatModelLog(spec: ModelSpec): string {
    return `${spec.provider}/${spec.modelId}`;
}
