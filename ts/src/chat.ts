import {
    isProviderConfigured,
    requireApiKey,
    resolveApiKeyFromEnv,
    resolveOpenAiCompatBaseUrl,
} from './config.js';
import { formatModel, parseModel } from './model.js';
import { anthropicChatTurn, anthropicStreamChat } from './providers/anthropic.js';
import { cursorChat } from './providers/cursor.js';
import { geminiChatTurn, geminiStreamChat } from './providers/gemini.js';
import { openAiChatTurn, openAiStreamChat } from './providers/openai.js';
import type {
    ChatMessage,
    ChatResult,
    CompleteChatOptions,
    LlmRouterEnv,
    ModelSpec,
    StreamEvent,
} from './types.js';

export function resolveModelSpec(raw: string | undefined, fallback?: string): ModelSpec {
    const text = raw?.trim() || fallback?.trim();
    if (!text) {
        throw new Error('No LLM model specified.');
    }
    return parseModel(text);
}

export function isModelConfigured(env: LlmRouterEnv, raw: string | undefined): boolean {
    if (!raw?.trim()) return true;
    try {
        const spec = parseModel(raw);
        return isProviderConfigured(env, spec.provider);
    } catch {
        return false;
    }
}

export function normalizeModelId(
    env: LlmRouterEnv,
    raw: string,
    allowedIds: readonly string[]
): string | undefined {
    if (allowedIds.includes(raw)) return raw;

    try {
        const formatted = formatModel(parseModel(raw));
        if (allowedIds.includes(formatted)) return formatted;
    } catch {
        void 0;
    }

    const bare = allowedIds.find((id) => {
        try {
            return parseModel(id).modelId === raw;
        } catch {
            return false;
        }
    });
    if (bare && isProviderConfigured(env, parseModel(bare).provider)) {
        return bare;
    }
    return undefined;
}

function resolveFetch(options: CompleteChatOptions): typeof globalThis.fetch {
    if (options.fetch) {
        return options.fetch;
    }
    if (typeof globalThis.fetch !== 'function') {
        throw new Error('Global fetch is unavailable; pass options.fetch explicitly.');
    }
    return (input, init) => globalThis.fetch(input, init);
}

function resolveRequiredKey(
    env: LlmRouterEnv,
    provider: Exclude<ModelSpec['provider'], 'openai-compat'>,
    override?: string
): string {
    const explicit = override?.trim();
    if (explicit) return explicit;
    return requireApiKey(env, provider);
}

function resolveOptionalCompatKey(env: LlmRouterEnv, override?: string): string | undefined {
    const explicit = override?.trim();
    if (explicit) return explicit;
    return resolveApiKeyFromEnv(env, 'openai-compat');
}

export async function completeChatTurn(
    env: LlmRouterEnv,
    messages: readonly ChatMessage[],
    options: CompleteChatOptions = {}
): Promise<ChatResult> {
    const spec = resolveModelSpec(options.model);

    switch (spec.provider) {
        case 'openai':
        case 'deepseek':
        case 'openrouter':
        case 'openai-compat': {
            const apiKey =
                spec.provider === 'openai-compat'
                    ? resolveOptionalCompatKey(env, options.apiKey)
                    : resolveRequiredKey(env, spec.provider, options.apiKey);
            const baseUrl = resolveOpenAiCompatBaseUrl(env, spec.provider, options.baseUrl);
            return openAiChatTurn({
                provider: spec.provider,
                apiKey,
                baseUrl,
                model: spec.modelId,
                messages,
                maxTokens: options.maxTokens,
                temperature: options.temperature,
                tools: options.tools,
                fetchImpl: resolveFetch(options),
                signal: options.signal,
            });
        }
        case 'anthropic':
            return anthropicChatTurn({
                apiKey: resolveRequiredKey(env, 'anthropic', options.apiKey),
                baseUrl: options.baseUrl,
                model: spec.modelId,
                messages,
                maxTokens: options.maxTokens,
                temperature: options.temperature,
                tools: options.tools,
                fetchImpl: resolveFetch(options),
                signal: options.signal,
            });
        case 'gemini':
            return geminiChatTurn({
                apiKey: resolveRequiredKey(env, 'gemini', options.apiKey),
                baseUrl: options.baseUrl,
                model: spec.modelId,
                messages,
                maxTokens: options.maxTokens,
                temperature: options.temperature,
                tools: options.tools,
                fetchImpl: resolveFetch(options),
                signal: options.signal,
            });
        case 'cursor': {
            if (options.tools && options.tools.length > 0) {
                throw new Error('Cursor provider does not support tool calling.');
            }
            const cursorEnv = options.apiKey?.trim()
                ? { ...env, CURSOR_API_KEY: options.apiKey.trim() }
                : env;
            const text = await cursorChat(cursorEnv, spec.modelId, messages, options.maxTokens);
            return { text, toolCalls: [], stopReason: 'stop' };
        }
        default: {
            const _exhaustive: never = spec.provider;
            throw new Error(`Unsupported provider: ${String(_exhaustive)}`);
        }
    }
}

export async function completeChat(
    env: LlmRouterEnv,
    messages: readonly ChatMessage[],
    options: CompleteChatOptions = {}
): Promise<string> {
    const spec = resolveModelSpec(options.model);
    const result = await completeChatTurn(env, messages, options);
    const text = result.text.trim();
    if (!text) {
        throw new Error(`${spec.provider} returned an empty response.`);
    }
    return text;
}

export async function* streamChat(
    env: LlmRouterEnv,
    messages: readonly ChatMessage[],
    options: CompleteChatOptions = {}
): AsyncGenerator<StreamEvent> {
    const spec = resolveModelSpec(options.model);

    switch (spec.provider) {
        case 'openai':
        case 'deepseek':
        case 'openrouter':
        case 'openai-compat': {
            const apiKey =
                spec.provider === 'openai-compat'
                    ? resolveOptionalCompatKey(env, options.apiKey)
                    : resolveRequiredKey(env, spec.provider, options.apiKey);
            const baseUrl = resolveOpenAiCompatBaseUrl(env, spec.provider, options.baseUrl);
            yield* openAiStreamChat({
                provider: spec.provider,
                apiKey,
                baseUrl,
                model: spec.modelId,
                messages,
                maxTokens: options.maxTokens,
                temperature: options.temperature,
                tools: options.tools,
                fetchImpl: resolveFetch(options),
                signal: options.signal,
            });
            return;
        }
        case 'anthropic':
            yield* anthropicStreamChat({
                apiKey: resolveRequiredKey(env, 'anthropic', options.apiKey),
                baseUrl: options.baseUrl,
                model: spec.modelId,
                messages,
                maxTokens: options.maxTokens,
                temperature: options.temperature,
                tools: options.tools,
                fetchImpl: resolveFetch(options),
                signal: options.signal,
            });
            return;
        case 'gemini':
            yield* geminiStreamChat({
                apiKey: resolveRequiredKey(env, 'gemini', options.apiKey),
                baseUrl: options.baseUrl,
                model: spec.modelId,
                messages,
                maxTokens: options.maxTokens,
                temperature: options.temperature,
                tools: options.tools,
                fetchImpl: resolveFetch(options),
                signal: options.signal,
            });
            return;
        case 'cursor': {
            if (options.tools && options.tools.length > 0) {
                throw new Error('Cursor provider does not support tool calling.');
            }
            const cursorEnv = options.apiKey?.trim()
                ? { ...env, CURSOR_API_KEY: options.apiKey.trim() }
                : env;
            const text = await cursorChat(cursorEnv, spec.modelId, messages, options.maxTokens);
            if (text.length > 0) {
                yield { type: 'text_delta', text };
            }
            yield {
                type: 'done',
                result: { text, toolCalls: [], stopReason: 'stop' },
            };
            return;
        }
        default: {
            const _exhaustive: never = spec.provider;
            throw new Error(`Unsupported provider: ${String(_exhaustive)}`);
        }
    }
}
