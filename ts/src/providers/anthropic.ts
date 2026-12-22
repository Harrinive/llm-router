import { isRecord, parseSseStream, parseToolArguments, stripTrailingSlashes } from '../sse.js';
import type {
    ChatMessage,
    ChatResult,
    StopReason,
    StreamEvent,
    ToolCall,
    ToolDefinition,
} from '../types.js';

export type AnthropicRequestConfig = {
    apiKey: string;
    baseUrl?: string;
    model: string;
    messages: readonly ChatMessage[];
    maxTokens?: number;
    temperature?: number;
    tools?: readonly ToolDefinition[];
    fetchImpl: typeof globalThis.fetch;
    signal?: AbortSignal;
};

type AnthropicMessage = {
    role: 'user' | 'assistant';
    content: string | Record<string, unknown>[];
};

const DEFAULT_ANTHROPIC_BASE_URL = 'https://api.anthropic.com';

function buildEndpoint(baseUrl: string | undefined): string {
    const base = stripTrailingSlashes(baseUrl?.trim() || DEFAULT_ANTHROPIC_BASE_URL);
    return base.endsWith('/v1') ? `${base}/messages` : `${base}/v1/messages`;
}

function toBlockArray(content: string | Record<string, unknown>[]): Record<string, unknown>[] {
    if (Array.isArray(content)) return content;
    return content.length > 0 ? [{ type: 'text', text: content }] : [];
}

function appendAnthropicMessage(
    list: AnthropicMessage[],
    role: 'user' | 'assistant',
    content: string | Record<string, unknown>[]
): void {
    const previous = list[list.length - 1];
    if (previous && previous.role === role) {
        previous.content = [...toBlockArray(previous.content), ...toBlockArray(content)];
    } else {
        list.push({ role, content });
    }
}

function formatMessages(messages: readonly ChatMessage[]): {
    system: string | undefined;
    chatMessages: AnthropicMessage[];
} {
    const systemParts: string[] = [];
    const chatMessages: AnthropicMessage[] = [];

    for (const message of messages) {
        if (message.role === 'system') {
            const trimmed = message.content.trim();
            if (trimmed) systemParts.push(trimmed);
            continue;
        }

        if (message.role === 'tool') {
            appendAnthropicMessage(chatMessages, 'user', [
                {
                    type: 'tool_result',
                    tool_use_id: message.toolCallId ?? '',
                    content: message.content,
                },
            ]);
            continue;
        }

        if (message.role === 'assistant') {
            if (message.toolCalls && message.toolCalls.length > 0) {
                const blocks: Record<string, unknown>[] = [];
                if (message.content.length > 0) {
                    blocks.push({ type: 'text', text: message.content });
                }
                for (const toolCall of message.toolCalls) {
                    blocks.push({
                        type: 'tool_use',
                        id: toolCall.id,
                        name: toolCall.name,
                        input: toolCall.arguments,
                    });
                }
                appendAnthropicMessage(chatMessages, 'assistant', blocks);
            } else {
                appendAnthropicMessage(chatMessages, 'assistant', message.content);
            }
            continue;
        }

        const text =
            message.role === 'user' ? message.content : `[${message.role}]\n${message.content}`;
        if (message.images && message.images.length > 0) {
            const blocks: Record<string, unknown>[] = message.images.map((img) => ({
                type: 'image',
                source: {
                    type: 'base64',
                    media_type: img.mimeType,
                    data: img.data,
                },
            }));
            if (text.length > 0) {
                blocks.push({ type: 'text', text });
            }
            appendAnthropicMessage(chatMessages, 'user', blocks);
        } else {
            appendAnthropicMessage(chatMessages, 'user', text);
        }
    }

    return {
        system: systemParts.length > 0 ? systemParts.join('\n\n') : undefined,
        chatMessages,
    };
}

function buildRequestBody(
    config: AnthropicRequestConfig,
    stream: boolean
): Record<string, unknown> {
    const { system, chatMessages } = formatMessages(config.messages);
    const isSonnet55 =
        config.model === 'claude-sonnet-5-5' || config.model.startsWith('claude-sonnet-5-5-');
    const isOpus55 =
        config.model === 'claude-opus-5-5' || config.model.startsWith('claude-opus-5-5-');

    // Opus 5.5 always thinks, and max_tokens covers thinking plus the reply.
    const defaultMaxTokens = isOpus55 ? 16000 : 4096;

    const body: Record<string, unknown> = {
        model: config.model,
        max_tokens: config.maxTokens ?? defaultMaxTokens,
        messages: chatMessages,
    };

    if (system !== undefined) {
        body.system = system;
    }

    // Sonnet 5.5 thinks by default and bills that as output. between_tools skips
    // up-front thinking on a request with no tools.
    if (isSonnet55) {
        body.thinking = { type: 'between_tools' };
    }

    if (config.temperature !== undefined) {
        body.temperature = config.temperature;
    }

    if (config.tools && config.tools.length > 0) {
        body.tools = config.tools.map((tool) => ({
            name: tool.name,
            description: tool.description,
            input_schema: tool.parameters,
        }));
    }

    if (stream) {
        body.stream = true;
    }

    return body;
}

function mapStopReason(stopReason: unknown, hasToolCalls: boolean): StopReason {
    if (stopReason === 'max_tokens') return 'length';
    if (stopReason === 'tool_use') return 'tool_calls';
    if (hasToolCalls) return 'tool_calls';
    if (stopReason === 'end_turn' || stopReason === 'stop_sequence') return 'stop';
    return 'unknown';
}

export async function anthropicChatTurn(config: AnthropicRequestConfig): Promise<ChatResult> {
    const url = buildEndpoint(config.baseUrl);
    const response = await config.fetchImpl(url, {
        method: 'POST',
        headers: {
            'x-api-key': config.apiKey,
            'anthropic-version': '2023-06-01',
            'Content-Type': 'application/json',
        },
        body: JSON.stringify(buildRequestBody(config, false)),
        signal: config.signal,
    });

    if (!response.ok) {
        throw new Error(`Anthropic request failed (${response.status}): ${await response.text()}`);
    }

    const data: unknown = await response.json();
    if (!isRecord(data) || !Array.isArray(data.content)) {
        throw new Error('Anthropic returned an empty response.');
    }

    const textParts: string[] = [];
    const toolCalls: ToolCall[] = [];

    for (const block of data.content) {
        if (!isRecord(block)) continue;
        if (block.type === 'text' && typeof block.text === 'string') {
            textParts.push(block.text);
        } else if (
            block.type === 'tool_use' &&
            typeof block.id === 'string' &&
            typeof block.name === 'string'
        ) {
            const args = isRecord(block.input) ? block.input : {};
            toolCalls.push({ id: block.id, name: block.name, arguments: args });
        }
    }

    return {
        text: textParts.join(''),
        toolCalls,
        stopReason: mapStopReason(data.stop_reason, toolCalls.length > 0),
    };
}

export async function* anthropicStreamChat(
    config: AnthropicRequestConfig
): AsyncGenerator<StreamEvent> {
    const url = buildEndpoint(config.baseUrl);
    const response = await config.fetchImpl(url, {
        method: 'POST',
        headers: {
            'x-api-key': config.apiKey,
            'anthropic-version': '2023-06-01',
            'Content-Type': 'application/json',
        },
        body: JSON.stringify(buildRequestBody(config, true)),
        signal: config.signal,
    });

    if (!response.ok) {
        throw new Error(`Anthropic request failed (${response.status}): ${await response.text()}`);
    }

    if (!response.body) {
        throw new Error('Anthropic returned an empty stream body.');
    }

    const textParts: string[] = [];
    const toolCalls: ToolCall[] = [];
    const activeToolBlocks = new Map<
        number,
        { id: string; name: string; inputJson: string; initialInput?: Record<string, unknown> }
    >();
    let stopReasonRaw: unknown;

    const finalizeToolBlock = (index: number): ToolCall | undefined => {
        const block = activeToolBlocks.get(index);
        if (!block) return undefined;
        activeToolBlocks.delete(index);
        const args = block.inputJson.trim()
            ? parseToolArguments(block.inputJson, block.name)
            : (block.initialInput ?? {});
        const toolCall: ToolCall = {
            id: block.id,
            name: block.name,
            arguments: args,
        };
        toolCalls.push(toolCall);
        return toolCall;
    };

    for await (const sse of parseSseStream(response.body)) {
        const trimmed = sse.data.trim();
        if (!trimmed) continue;

        let payload: unknown;
        try {
            payload = JSON.parse(trimmed);
        } catch (error) {
            const message = error instanceof Error ? error.message : String(error);
            throw new Error(`Anthropic stream emitted invalid JSON: ${message}`);
        }

        if (!isRecord(payload)) continue;
        const eventType = typeof payload.type === 'string' ? payload.type : sse.event;

        if (eventType === 'error') {
            const err = isRecord(payload.error) ? payload.error : payload;
            const errMsg = typeof err.message === 'string' ? err.message : JSON.stringify(err);
            throw new Error(`Anthropic stream error: ${errMsg}`);
        }

        if (eventType === 'content_block_start') {
            const index = typeof payload.index === 'number' ? payload.index : -1;
            const block = payload.content_block;
            if (!isRecord(block)) continue;

            if (block.type === 'text' && typeof block.text === 'string' && block.text.length > 0) {
                textParts.push(block.text);
                yield { type: 'text_delta', text: block.text };
            } else if (
                block.type === 'tool_use' &&
                typeof block.id === 'string' &&
                typeof block.name === 'string'
            ) {
                activeToolBlocks.set(index, {
                    id: block.id,
                    name: block.name,
                    inputJson: '',
                    initialInput: isRecord(block.input) ? block.input : undefined,
                });
            }
            continue;
        }

        if (eventType === 'content_block_delta') {
            const index = typeof payload.index === 'number' ? payload.index : -1;
            const delta = payload.delta;
            if (!isRecord(delta)) continue;

            if (
                delta.type === 'text_delta' &&
                typeof delta.text === 'string' &&
                delta.text.length > 0
            ) {
                textParts.push(delta.text);
                yield { type: 'text_delta', text: delta.text };
            } else if (
                delta.type === 'input_json_delta' &&
                typeof delta.partial_json === 'string'
            ) {
                const block = activeToolBlocks.get(index);
                if (block) {
                    block.inputJson += delta.partial_json;
                }
            }
            continue;
        }

        if (eventType === 'content_block_stop') {
            const index = typeof payload.index === 'number' ? payload.index : -1;
            const toolCall = finalizeToolBlock(index);
            if (toolCall) {
                yield { type: 'tool_call', toolCall };
            }
            continue;
        }

        if (eventType === 'message_delta') {
            if (
                isRecord(payload.delta) &&
                payload.delta.stop_reason !== undefined &&
                payload.delta.stop_reason !== null
            ) {
                stopReasonRaw = payload.delta.stop_reason;
            }
        }
    }

    for (const index of [...activeToolBlocks.keys()].sort((a, b) => a - b)) {
        const toolCall = finalizeToolBlock(index);
        if (toolCall) {
            yield { type: 'tool_call', toolCall };
        }
    }

    yield {
        type: 'done',
        result: {
            text: textParts.join(''),
            toolCalls,
            stopReason: mapStopReason(stopReasonRaw, toolCalls.length > 0),
        },
    };
}
