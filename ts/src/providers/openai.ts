import type { OpenAiCompatProvider } from '../config.js';
import { isRecord, parseSseStream, parseToolArguments, stripTrailingSlashes } from '../sse.js';
import type {
    ChatMessage,
    ChatResult,
    StopReason,
    StreamEvent,
    ToolCall,
    ToolDefinition,
} from '../types.js';

export type OpenAiRequestConfig = {
    provider: OpenAiCompatProvider;
    apiKey?: string;
    baseUrl: string;
    model: string;
    messages: readonly ChatMessage[];
    maxTokens?: number;
    temperature?: number;
    tools?: readonly ToolDefinition[];
    fetchImpl: typeof globalThis.fetch;
    signal?: AbortSignal;
};

type OpenAiFormattedMessage = Record<string, unknown>;

function providerLabel(provider: OpenAiCompatProvider): string {
    switch (provider) {
        case 'openai':
            return 'OpenAI';
        case 'deepseek':
            return 'DeepSeek';
        case 'openrouter':
            return 'OpenRouter';
        case 'openai-compat':
            return 'OpenAI-compatible';
        default: {
            const _exhaustive: never = provider;
            return String(_exhaustive);
        }
    }
}

function isGpt6Luna(model: string): boolean {
    return model === 'gpt-6-luna' || model.startsWith('gpt-6-luna-');
}

function isDeepSeekReasoner(provider: OpenAiCompatProvider, model: string): boolean {
    return provider === 'deepseek' && model.includes('reasoner');
}

function formatMessages(
    messages: readonly ChatMessage[],
    provider: OpenAiCompatProvider,
    model: string
): OpenAiFormattedMessage[] {
    const requireToolReasoning = isDeepSeekReasoner(provider, model);
    return messages.map((message) => {
        if (message.role === 'tool') {
            const formatted: OpenAiFormattedMessage = {
                role: 'tool',
                content: message.content,
                tool_call_id: message.toolCallId ?? '',
            };
            if (message.name) {
                formatted.name = message.name;
            }
            return formatted;
        }

        if (message.role === 'assistant' && message.toolCalls && message.toolCalls.length > 0) {
            const formatted: OpenAiFormattedMessage = {
                role: 'assistant',
                content: message.content.length > 0 ? message.content : null,
                tool_calls: message.toolCalls.map((toolCall) => ({
                    id: toolCall.id,
                    type: 'function',
                    function: {
                        name: toolCall.name,
                        arguments: JSON.stringify(toolCall.arguments),
                    },
                })),
            };
            if (message.reasoning !== undefined) {
                formatted.reasoning_content = message.reasoning;
            } else if (requireToolReasoning) {
                formatted.reasoning_content = '';
            }
            return formatted;
        }

        const hasImages = Boolean(message.images && message.images.length > 0);
        const contentPayload: unknown = hasImages
            ? [
                  ...(message.content.length > 0 ? [{ type: 'text', text: message.content }] : []),
                  ...message.images!.map((img) => ({
                      type: 'image_url',
                      image_url: { url: `data:${img.mimeType};base64,${img.data}` },
                  })),
              ]
            : message.content;

        const formatted: OpenAiFormattedMessage = {
            role: message.role,
            content: contentPayload,
        };
        if (message.role === 'assistant' && message.reasoning !== undefined) {
            formatted.reasoning_content = message.reasoning;
        }
        if (message.name) {
            formatted.name = message.name;
        }
        return formatted;
    });
}

function buildRequestBody(config: OpenAiRequestConfig, stream: boolean): Record<string, unknown> {
    const body: Record<string, unknown> = {
        model: config.model,
        messages: formatMessages(config.messages, config.provider, config.model),
    };

    if (config.temperature !== undefined) {
        body.temperature = config.temperature;
    } else if (config.provider === 'openai') {
        body.temperature = 1;
    }

    // Luna defaults reasoning to medium, and Chat Completions rejects temperature
    // unless effort is none.
    if (config.provider === 'openai' && isGpt6Luna(config.model)) {
        body.reasoning_effort = 'none';
    }

    if (config.maxTokens !== undefined) {
        if (config.provider === 'openai' && config.model.startsWith('gpt-5')) {
            body.max_completion_tokens = config.maxTokens;
        } else {
            body.max_tokens = config.maxTokens;
        }
    }

    if (config.tools && config.tools.length > 0) {
        body.tools = config.tools.map((tool) => ({
            type: 'function',
            function: {
                name: tool.name,
                description: tool.description,
                parameters: tool.parameters,
            },
        }));
    }

    if (stream) {
        body.stream = true;
    }

    return body;
}

function buildHeaders(apiKey: string | undefined): Record<string, string> {
    const headers: Record<string, string> = {
        'Content-Type': 'application/json',
    };
    if (apiKey) {
        headers.Authorization = `Bearer ${apiKey}`;
    }
    return headers;
}

function mapStopReason(finishReason: unknown, hasToolCalls: boolean): StopReason {
    if (finishReason === 'length') return 'length';
    if (finishReason === 'tool_calls' || finishReason === 'function_call') return 'tool_calls';
    if (hasToolCalls) return 'tool_calls';
    if (finishReason === 'stop') return 'stop';
    return 'unknown';
}

function parseResponseToolCalls(rawToolCalls: unknown): ToolCall[] {
    if (!Array.isArray(rawToolCalls)) return [];
    const calls: ToolCall[] = [];
    for (let index = 0; index < rawToolCalls.length; index += 1) {
        const entry: unknown = rawToolCalls[index];
        if (!isRecord(entry)) continue;
        const fn = entry.function;
        if (!isRecord(fn) || typeof fn.name !== 'string' || !fn.name) continue;
        const id = typeof entry.id === 'string' && entry.id ? entry.id : `call_${index}`;
        let args: Record<string, unknown>;
        if (typeof fn.arguments === 'string') {
            args = parseToolArguments(fn.arguments, fn.name);
        } else if (isRecord(fn.arguments)) {
            args = fn.arguments;
        } else {
            args = {};
        }
        calls.push({ id, name: fn.name, arguments: args });
    }
    return calls;
}

export async function openAiChatTurn(config: OpenAiRequestConfig): Promise<ChatResult> {
    const label = providerLabel(config.provider);
    const url = `${stripTrailingSlashes(config.baseUrl)}/chat/completions`;

    const response = await config.fetchImpl(url, {
        method: 'POST',
        headers: buildHeaders(config.apiKey),
        body: JSON.stringify(buildRequestBody(config, false)),
        signal: config.signal,
    });

    if (!response.ok) {
        throw new Error(`${label} request failed (${response.status}): ${await response.text()}`);
    }

    const data: unknown = await response.json();
    if (!isRecord(data) || !Array.isArray(data.choices) || data.choices.length === 0) {
        throw new Error(`${label} returned an empty response.`);
    }

    const firstChoice: unknown = data.choices[0];
    if (!isRecord(firstChoice) || !isRecord(firstChoice.message)) {
        throw new Error(`${label} returned an empty response.`);
    }

    const message = firstChoice.message;
    const text = typeof message.content === 'string' ? message.content : '';
    const reasoning =
        typeof message.reasoning_content === 'string' ? message.reasoning_content : undefined;
    const toolCalls = parseResponseToolCalls(message.tool_calls);
    const stopReason = mapStopReason(firstChoice.finish_reason, toolCalls.length > 0);

    return reasoning !== undefined
        ? { text, toolCalls, stopReason, reasoning }
        : { text, toolCalls, stopReason };
}

export async function* openAiStreamChat(config: OpenAiRequestConfig): AsyncGenerator<StreamEvent> {
    const label = providerLabel(config.provider);
    const url = `${stripTrailingSlashes(config.baseUrl)}/chat/completions`;

    const response = await config.fetchImpl(url, {
        method: 'POST',
        headers: buildHeaders(config.apiKey),
        body: JSON.stringify(buildRequestBody(config, true)),
        signal: config.signal,
    });

    if (!response.ok) {
        throw new Error(`${label} request failed (${response.status}): ${await response.text()}`);
    }

    if (!response.body) {
        throw new Error(`${label} returned an empty stream body.`);
    }

    const textParts: string[] = [];
    const reasoningParts: string[] = [];
    let sawReasoning = false;
    const toolBuffers = new Map<number, { id: string; name: string; args: string }>();
    let finishReason: unknown;

    for await (const sse of parseSseStream(response.body)) {
        const trimmed = sse.data.trim();
        if (!trimmed) continue;
        if (trimmed === '[DONE]') break;

        let payload: unknown;
        try {
            payload = JSON.parse(trimmed);
        } catch (error) {
            const message = error instanceof Error ? error.message : String(error);
            throw new Error(`${label} stream emitted invalid JSON: ${message}`);
        }

        if (!isRecord(payload)) continue;
        if (isRecord(payload.error)) {
            const errMsg =
                typeof payload.error.message === 'string'
                    ? payload.error.message
                    : JSON.stringify(payload.error);
            throw new Error(`${label} stream error: ${errMsg}`);
        }

        if (!Array.isArray(payload.choices) || payload.choices.length === 0) continue;
        const choice: unknown = payload.choices[0];
        if (!isRecord(choice)) continue;

        if (choice.finish_reason !== undefined && choice.finish_reason !== null) {
            finishReason = choice.finish_reason;
        }

        const delta = choice.delta;
        if (!isRecord(delta)) continue;

        if (typeof delta.reasoning_content === 'string') {
            sawReasoning = true;
            if (delta.reasoning_content.length > 0) {
                reasoningParts.push(delta.reasoning_content);
                yield { type: 'reasoning_delta', text: delta.reasoning_content };
            }
        }

        if (typeof delta.content === 'string' && delta.content.length > 0) {
            textParts.push(delta.content);
            yield { type: 'text_delta', text: delta.content };
        }

        if (Array.isArray(delta.tool_calls)) {
            for (const rawTc of delta.tool_calls) {
                if (!isRecord(rawTc)) continue;
                const index = typeof rawTc.index === 'number' ? rawTc.index : toolBuffers.size;
                let entry = toolBuffers.get(index);
                if (!entry) {
                    entry = { id: '', name: '', args: '' };
                    toolBuffers.set(index, entry);
                }
                if (typeof rawTc.id === 'string' && rawTc.id.length > 0) {
                    entry.id = rawTc.id;
                }
                if (isRecord(rawTc.function)) {
                    if (typeof rawTc.function.name === 'string') {
                        entry.name += rawTc.function.name;
                    }
                    if (typeof rawTc.function.arguments === 'string') {
                        entry.args += rawTc.function.arguments;
                    }
                }
            }
        }
    }

    const sortedEntries = [...toolBuffers.entries()].sort(([a], [b]) => a - b);
    const toolCalls: ToolCall[] = [];
    for (const [index, entry] of sortedEntries) {
        const toolCall: ToolCall = {
            id: entry.id || `call_${index}`,
            name: entry.name,
            arguments: parseToolArguments(entry.args, entry.name),
        };
        toolCalls.push(toolCall);
        yield { type: 'tool_call', toolCall };
    }

    const stopReason = mapStopReason(finishReason, toolCalls.length > 0);
    const reasoning = sawReasoning ? reasoningParts.join('') : undefined;
    yield {
        type: 'done',
        result: {
            text: textParts.join(''),
            toolCalls,
            stopReason,
            ...(reasoning !== undefined ? { reasoning } : {}),
        },
    };
}
