import { isRecord, parseSseStream, stripTrailingSlashes } from '../sse.js';
import type {
    ChatMessage,
    ChatResult,
    StopReason,
    StreamEvent,
    ToolCall,
    ToolDefinition,
} from '../types.js';

export type GeminiRequestConfig = {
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

type GeminiContent = {
    role: 'user' | 'model';
    parts: Record<string, unknown>[];
};

const DEFAULT_GEMINI_BASE_URL = 'https://generativelanguage.googleapis.com';

function buildEndpoint(baseUrl: string | undefined, model: string, stream: boolean): string {
    const base = stripTrailingSlashes(baseUrl?.trim() || DEFAULT_GEMINI_BASE_URL);
    const prefix = base.endsWith('/v1beta') ? base : `${base}/v1beta`;
    const action = stream ? 'streamGenerateContent?alt=sse' : 'generateContent';
    return `${prefix}/models/${encodeURIComponent(model)}:${action}`;
}

function parseFunctionResponsePayload(content: string): Record<string, unknown> {
    const trimmed = content.trim();
    if (trimmed) {
        try {
            const parsed: unknown = JSON.parse(trimmed);
            if (isRecord(parsed)) {
                return parsed;
            }
        } catch {
            return { result: content };
        }
    }
    return { result: content };
}

function isNullOnlySchema(schema: Record<string, unknown>): boolean {
    return typeof schema.type === 'string' && schema.type.toLowerCase() === 'null';
}

function sanitizeGeminiSchema(raw: unknown): Record<string, unknown> {
    if (!isRecord(raw)) {
        return {};
    }

    const out: Record<string, unknown> = {};

    if (typeof raw.type === 'string') {
        out.type = raw.type;
    } else if (Array.isArray(raw.type)) {
        const stringTypes = raw.type.filter((item): item is string => typeof item === 'string');
        const hasNull = stringTypes.some((item) => item.toLowerCase() === 'null');
        const nonNull = stringTypes.find((item) => item.toLowerCase() !== 'null');
        if (nonNull) {
            out.type = nonNull;
        }
        if (hasNull) {
            out.nullable = true;
        }
    }

    if (typeof raw.format === 'string') out.format = raw.format;
    if (typeof raw.description === 'string') out.description = raw.description;
    if (typeof raw.nullable === 'boolean') out.nullable = raw.nullable;

    if (Array.isArray(raw.enum)) {
        const enumStrings = raw.enum.filter((item): item is string => typeof item === 'string');
        if (enumStrings.length > 0) {
            out.enum = enumStrings;
        }
    } else if (typeof raw.const === 'string') {
        out.enum = [raw.const];
        if (out.type === undefined) {
            out.type = 'string';
        }
    }

    if (typeof raw.minItems === 'number' || typeof raw.minItems === 'string') {
        out.minItems = raw.minItems;
    }
    if (typeof raw.maxItems === 'number' || typeof raw.maxItems === 'string') {
        out.maxItems = raw.maxItems;
    }
    if (typeof raw.minimum === 'number') out.minimum = raw.minimum;
    if (typeof raw.maximum === 'number') out.maximum = raw.maximum;

    if (Array.isArray(raw.propertyOrdering)) {
        const ordering = raw.propertyOrdering.filter(
            (item): item is string => typeof item === 'string'
        );
        if (ordering.length > 0) {
            out.propertyOrdering = ordering;
        }
    }

    if (isRecord(raw.items)) {
        out.items = sanitizeGeminiSchema(raw.items);
    }

    let sanitizedProperties: Record<string, Record<string, unknown>> | undefined;
    if (isRecord(raw.properties)) {
        const props: Record<string, Record<string, unknown>> = {};
        for (const [key, value] of Object.entries(raw.properties)) {
            if (isRecord(value)) {
                props[key] = sanitizeGeminiSchema(value);
            }
        }
        if (Object.keys(props).length > 0) {
            sanitizedProperties = props;
            out.properties = props;
        }
    }

    if (Array.isArray(raw.required)) {
        const required = raw.required.filter(
            (item): item is string =>
                typeof item === 'string' &&
                (!sanitizedProperties || Object.prototype.hasOwnProperty.call(sanitizedProperties, item))
        );
        if (required.length > 0) {
            out.required = required;
        }
    }

    const unionVariants = Array.isArray(raw.anyOf)
        ? raw.anyOf
        : Array.isArray(raw.oneOf)
          ? raw.oneOf
          : undefined;
    if (unionVariants) {
        const recordVariants = unionVariants.filter(isRecord);
        const hasNullBranch = recordVariants.some(isNullOnlySchema);
        const nonNullBranches = recordVariants
            .filter((branch) => !isNullOnlySchema(branch))
            .map((branch) => sanitizeGeminiSchema(branch))
            .filter((branch) => Object.keys(branch).length > 0);
        if (hasNullBranch && nonNullBranches.length === 1 && out.type === undefined) {
            Object.assign(out, nonNullBranches[0], { nullable: true });
        } else if (nonNullBranches.length > 0) {
            out.anyOf = nonNullBranches;
            if (hasNullBranch) {
                out.nullable = true;
            }
        }
    }

    return out;
}

function buildFunctionDeclaration(tool: ToolDefinition): Record<string, unknown> {
    const declaration: Record<string, unknown> = {
        name: tool.name,
        description: tool.description,
    };
    const sanitized = sanitizeGeminiSchema(tool.parameters);
    const isEmptyObject =
        typeof sanitized.type === 'string' &&
        sanitized.type.toLowerCase() === 'object' &&
        (!isRecord(sanitized.properties) || Object.keys(sanitized.properties).length === 0);
    if (Object.keys(sanitized).length > 0 && !isEmptyObject) {
        declaration.parameters = sanitized;
    }
    return declaration;
}

function appendGeminiParts(
    contents: GeminiContent[],
    role: 'user' | 'model',
    parts: Record<string, unknown>[]
): void {
    if (parts.length === 0) return;
    const previous = contents[contents.length - 1];
    if (previous && previous.role === role) {
        previous.parts.push(...parts);
    } else {
        contents.push({ role, parts });
    }
}

function buildRequestBody(config: GeminiRequestConfig): Record<string, unknown> {
    const systemParts: string[] = [];
    const contents: GeminiContent[] = [];
    const toolCallIdToName = new Map<string, string>();

    for (const message of config.messages) {
        if (message.role === 'system') {
            const trimmed = message.content.trim();
            if (trimmed) systemParts.push(trimmed);
            continue;
        }

        if (message.role === 'assistant') {
            const parts: Record<string, unknown>[] = [];
            if (message.content.length > 0) {
                parts.push({ text: message.content });
            }
            if (message.toolCalls) {
                for (const toolCall of message.toolCalls) {
                    toolCallIdToName.set(toolCall.id, toolCall.name);
                    const part: Record<string, unknown> = {
                        functionCall: {
                            name: toolCall.name,
                            args: toolCall.arguments,
                        },
                    };
                    if (toolCall.thoughtSignature) {
                        part.thoughtSignature = toolCall.thoughtSignature;
                    }
                    parts.push(part);
                }
            }
            appendGeminiParts(contents, 'model', parts);
            continue;
        }

        if (message.role === 'tool') {
            const name =
                message.name ||
                (message.toolCallId ? toolCallIdToName.get(message.toolCallId) : undefined) ||
                'tool';
            appendGeminiParts(contents, 'user', [
                {
                    functionResponse: {
                        name,
                        response: parseFunctionResponsePayload(message.content),
                    },
                },
            ]);
            continue;
        }

        const text =
            message.role === 'user' ? message.content : `[${message.role}]\n${message.content}`;
        const userParts: Record<string, unknown>[] = [];
        if (text.length > 0 || !message.images || message.images.length === 0) {
            userParts.push({ text });
        }
        if (message.images && message.images.length > 0) {
            for (const img of message.images) {
                userParts.push({
                    inlineData: {
                        mimeType: img.mimeType,
                        data: img.data,
                    },
                });
            }
        }
        appendGeminiParts(contents, 'user', userParts);
    }

    const body: Record<string, unknown> = { contents };

    if (systemParts.length > 0) {
        body.systemInstruction = {
            parts: [{ text: systemParts.join('\n\n') }],
        };
    }

    if (config.tools && config.tools.length > 0) {
        body.tools = [
            {
                functionDeclarations: config.tools.map((tool) => buildFunctionDeclaration(tool)),
            },
        ];
    }

    if (config.maxTokens !== undefined || config.temperature !== undefined) {
        const generationConfig: Record<string, unknown> = {};
        if (config.maxTokens !== undefined) {
            generationConfig.maxOutputTokens = config.maxTokens;
        }
        if (config.temperature !== undefined) {
            generationConfig.temperature = config.temperature;
        }
        body.generationConfig = generationConfig;
    }

    return body;
}

function mapStopReason(finishReason: unknown, hasToolCalls: boolean): StopReason {
    if (finishReason === 'MAX_TOKENS') return 'length';
    if (hasToolCalls) return 'tool_calls';
    if (finishReason === 'STOP') return 'stop';
    return 'unknown';
}

function extractCandidateDelta(
    payload: unknown,
    toolCallCounter: { value: number }
): { texts: string[]; toolCalls: ToolCall[]; finishReason?: unknown } {
    if (!isRecord(payload)) {
        return { texts: [], toolCalls: [] };
    }
    if (isRecord(payload.error)) {
        const errMsg =
            typeof payload.error.message === 'string'
                ? payload.error.message
                : JSON.stringify(payload.error);
        throw new Error(`Gemini error: ${errMsg}`);
    }
    if (!Array.isArray(payload.candidates) || payload.candidates.length === 0) {
        return { texts: [], toolCalls: [] };
    }

    const candidate: unknown = payload.candidates[0];
    if (!isRecord(candidate)) {
        return { texts: [], toolCalls: [] };
    }

    const texts: string[] = [];
    const toolCalls: ToolCall[] = [];
    const content = candidate.content;

    if (isRecord(content) && Array.isArray(content.parts)) {
        for (const part of content.parts) {
            if (!isRecord(part)) continue;
            if (part.thought !== true && typeof part.text === 'string' && part.text.length > 0) {
                texts.push(part.text);
            }
            if (isRecord(part.functionCall)) {
                const fc = part.functionCall;
                if (typeof fc.name === 'string' && fc.name) {
                    const id =
                        typeof fc.id === 'string' && fc.id.length > 0
                            ? fc.id
                            : `gemini_call_${toolCallCounter.value}`;
                    toolCallCounter.value += 1;
                    const args = isRecord(fc.args) ? fc.args : {};
                    const thoughtSignature =
                        typeof part.thoughtSignature === 'string' &&
                        part.thoughtSignature.length > 0
                            ? part.thoughtSignature
                            : undefined;
                    toolCalls.push({
                        id,
                        name: fc.name,
                        arguments: args,
                        ...(thoughtSignature ? { thoughtSignature } : {}),
                    });
                }
            }
        }
    }

    return {
        texts,
        toolCalls,
        finishReason: candidate.finishReason,
    };
}

export async function geminiChatTurn(config: GeminiRequestConfig): Promise<ChatResult> {
    const url = buildEndpoint(config.baseUrl, config.model, false);
    const response = await config.fetchImpl(url, {
        method: 'POST',
        headers: {
            'x-goog-api-key': config.apiKey,
            'Content-Type': 'application/json',
        },
        body: JSON.stringify(buildRequestBody(config)),
        signal: config.signal,
    });

    if (!response.ok) {
        throw new Error(`Gemini request failed (${response.status}): ${await response.text()}`);
    }

    const payload: unknown = await response.json();
    const counter = { value: 0 };
    const { texts, toolCalls, finishReason } = extractCandidateDelta(payload, counter);

    return {
        text: texts.join(''),
        toolCalls,
        stopReason: mapStopReason(finishReason, toolCalls.length > 0),
    };
}

export async function* geminiStreamChat(config: GeminiRequestConfig): AsyncGenerator<StreamEvent> {
    const url = buildEndpoint(config.baseUrl, config.model, true);
    const response = await config.fetchImpl(url, {
        method: 'POST',
        headers: {
            'x-goog-api-key': config.apiKey,
            'Content-Type': 'application/json',
        },
        body: JSON.stringify(buildRequestBody(config)),
        signal: config.signal,
    });

    if (!response.ok) {
        throw new Error(`Gemini request failed (${response.status}): ${await response.text()}`);
    }

    if (!response.body) {
        throw new Error('Gemini returned an empty stream body.');
    }

    const textParts: string[] = [];
    const allToolCalls: ToolCall[] = [];
    const counter = { value: 0 };
    let finishReason: unknown;

    for await (const sse of parseSseStream(response.body)) {
        const trimmed = sse.data.trim();
        if (!trimmed) continue;

        let payload: unknown;
        try {
            payload = JSON.parse(trimmed);
        } catch (error) {
            const message = error instanceof Error ? error.message : String(error);
            throw new Error(`Gemini stream emitted invalid JSON: ${message}`);
        }

        const delta = extractCandidateDelta(payload, counter);
        if (delta.finishReason !== undefined && delta.finishReason !== null) {
            finishReason = delta.finishReason;
        }
        for (const text of delta.texts) {
            textParts.push(text);
            yield { type: 'text_delta', text };
        }
        for (const toolCall of delta.toolCalls) {
            allToolCalls.push(toolCall);
            yield { type: 'tool_call', toolCall };
        }
    }

    yield {
        type: 'done',
        result: {
            text: textParts.join(''),
            toolCalls: allToolCalls,
            stopReason: mapStopReason(finishReason, allToolCalls.length > 0),
        },
    };
}
