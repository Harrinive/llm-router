import type { LlmProvider, LlmRouterEnv } from './types.js';

export type OpenAiCompatProvider = 'openai' | 'deepseek' | 'openrouter' | 'openai-compat';

export const DEFAULT_OPENAI_BASE_URL = 'https://api.openai.com/v1';
export const DEFAULT_DEEPSEEK_BASE_URL = 'https://api.deepseek.com/v1';
export const DEFAULT_OPENROUTER_BASE_URL = 'https://openrouter.ai/api/v1';

const ALL_PROVIDERS: readonly LlmProvider[] = [
    'openai',
    'anthropic',
    'cursor',
    'gemini',
    'deepseek',
    'openrouter',
    'openai-compat',
];

function nonEmpty(value: string | undefined): string | undefined {
    const trimmed = value?.trim();
    return trimmed ? trimmed : undefined;
}

export function readProcessEnv(key: string): string | undefined {
    const proc: unknown = Reflect.get(globalThis, 'process');
    if (typeof proc !== 'object' || proc === null) return undefined;
    const env: unknown = Reflect.get(proc, 'env');
    if (typeof env !== 'object' || env === null) return undefined;
    const value: unknown = Reflect.get(env, key);
    return typeof value === 'string' ? value : undefined;
}

export function readProcessCwd(): string | undefined {
    const proc: unknown = Reflect.get(globalThis, 'process');
    if (typeof proc !== 'object' || proc === null) return undefined;
    const cwd: unknown = Reflect.get(proc, 'cwd');
    if (typeof cwd !== 'function') return undefined;
    const value: unknown = Reflect.apply(cwd, proc, []);
    return typeof value === 'string' ? value : undefined;
}

export function resolveApiKeyFromEnv(env: LlmRouterEnv, provider: LlmProvider): string | undefined {
    switch (provider) {
        case 'openai':
            return nonEmpty(env.OPENAI_API_KEY);
        case 'anthropic':
            return nonEmpty(env.ANTHROPIC_API_KEY);
        case 'cursor':
            return nonEmpty(env.CURSOR_API_KEY);
        case 'gemini':
            return nonEmpty(env.GEMINI_API_KEY) ?? nonEmpty(env.GOOGLE_API_KEY);
        case 'deepseek':
            return nonEmpty(env.DEEPSEEK_API_KEY);
        case 'openrouter':
            return nonEmpty(env.OPENROUTER_API_KEY);
        case 'openai-compat':
            return nonEmpty(env.OPENAI_COMPAT_API_KEY);
        default: {
            const _exhaustive: never = provider;
            return _exhaustive;
        }
    }
}

export function resolveOpenAiCompatBaseUrl(
    env: LlmRouterEnv,
    provider: OpenAiCompatProvider,
    override?: string
): string {
    const explicit = nonEmpty(override);
    if (explicit) return explicit;

    switch (provider) {
        case 'openai':
            return nonEmpty(env.OPENAI_BASE_URL) ?? DEFAULT_OPENAI_BASE_URL;
        case 'deepseek':
            return nonEmpty(env.DEEPSEEK_BASE_URL) ?? DEFAULT_DEEPSEEK_BASE_URL;
        case 'openrouter':
            return nonEmpty(env.OPENROUTER_BASE_URL) ?? DEFAULT_OPENROUTER_BASE_URL;
        case 'openai-compat': {
            const baseUrl = nonEmpty(env.OPENAI_COMPAT_BASE_URL);
            if (!baseUrl) {
                throw new Error(
                    'OPENAI_COMPAT_BASE_URL or options.baseUrl is required for openai-compat models.'
                );
            }
            return baseUrl;
        }
        default: {
            const _exhaustive: never = provider;
            return _exhaustive;
        }
    }
}

export function isProviderConfigured(env: LlmRouterEnv, provider: LlmProvider): boolean {
    if (provider === 'openai-compat') {
        return Boolean(nonEmpty(env.OPENAI_COMPAT_BASE_URL));
    }
    return Boolean(resolveApiKeyFromEnv(env, provider));
}

export function anyLlmProviderConfigured(env: LlmRouterEnv): boolean {
    return ALL_PROVIDERS.some((provider) => isProviderConfigured(env, provider));
}

export function requireApiKey(env: LlmRouterEnv, provider: LlmProvider): string {
    const key = resolveApiKeyFromEnv(env, provider);
    if (key) return key;

    switch (provider) {
        case 'openai':
            throw new Error('OPENAI_API_KEY is required for OpenAI models.');
        case 'anthropic':
            throw new Error('ANTHROPIC_API_KEY is required for Anthropic models.');
        case 'cursor':
            throw new Error('CURSOR_API_KEY is required for Cursor models.');
        case 'gemini':
            throw new Error('GEMINI_API_KEY or GOOGLE_API_KEY is required for Gemini models.');
        case 'deepseek':
            throw new Error('DEEPSEEK_API_KEY is required for DeepSeek models.');
        case 'openrouter':
            throw new Error('OPENROUTER_API_KEY is required for OpenRouter models.');
        case 'openai-compat':
            throw new Error('OPENAI_COMPAT_API_KEY is required for openai-compat models.');
        default: {
            const _exhaustive: never = provider;
            throw new Error(`Unknown provider: ${String(_exhaustive)}`);
        }
    }
}

export function resolveCursorRuntime(env: LlmRouterEnv): 'local' | 'cloud' {
    const explicit = env.CURSOR_LLM_RUNTIME?.trim().toLowerCase();
    if (explicit === 'local' || explicit === 'cloud') return explicit;

    const ci = readProcessEnv('CI')?.trim().toLowerCase();
    if (ci === '1' || ci === 'true' || ci === 'yes') return 'cloud';

    if (env.CURSOR_CLOUD_REPO?.trim()) return 'cloud';
    if (env.NODE_ENV === 'production') return 'cloud';

    return 'local';
}
