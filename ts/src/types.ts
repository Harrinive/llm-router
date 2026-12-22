export type LlmProvider =
    | 'openai'
    | 'anthropic'
    | 'cursor'
    | 'gemini'
    | 'deepseek'
    | 'openrouter'
    | 'openai-compat';

export type ToolDefinition = {
    name: string;
    description: string;
    parameters: Record<string, unknown>;
};

export type ToolCall = {
    id: string;
    name: string;
    arguments: Record<string, unknown>;
    thoughtSignature?: string;
};

export type ImageAttachment = {
    mimeType: string;
    data: string;
};

export type ChatMessage = {
    role: 'system' | 'user' | 'assistant' | 'tool' | string;
    content: string;
    images?: readonly ImageAttachment[];
    reasoning?: string;
    toolCalls?: readonly ToolCall[];
    toolCallId?: string;
    name?: string;
};

export type StopReason = 'stop' | 'tool_calls' | 'length' | 'unknown';

export type ChatResult = {
    text: string;
    toolCalls: readonly ToolCall[];
    stopReason: StopReason;
    reasoning?: string;
};

export type StreamEvent =
    | { type: 'text_delta'; text: string }
    | { type: 'reasoning_delta'; text: string }
    | { type: 'tool_call'; toolCall: ToolCall }
    | { type: 'done'; result: ChatResult };

export type ModelSpec = {
    provider: LlmProvider;
    modelId: string;
};

export type LlmRouterEnv = {
    OPENAI_API_KEY?: string;
    OPENAI_BASE_URL?: string;
    ANTHROPIC_API_KEY?: string;
    GEMINI_API_KEY?: string;
    GOOGLE_API_KEY?: string;
    DEEPSEEK_API_KEY?: string;
    DEEPSEEK_BASE_URL?: string;
    OPENROUTER_API_KEY?: string;
    OPENROUTER_BASE_URL?: string;
    OPENAI_COMPAT_API_KEY?: string;
    OPENAI_COMPAT_BASE_URL?: string;
    CURSOR_API_KEY?: string;
    CURSOR_LLM_RUNTIME?: string;
    CURSOR_CLOUD_REPO?: string;
    CURSOR_CLOUD_REF?: string;
    CURSOR_LOCAL_CWD?: string;
    NODE_ENV?: string;
};

export type CompleteChatOptions = {
    model?: string;
    maxTokens?: number;
    temperature?: number;
    tools?: readonly ToolDefinition[];
    baseUrl?: string;
    apiKey?: string;
    fetch?: typeof globalThis.fetch;
    signal?: AbortSignal;
};
