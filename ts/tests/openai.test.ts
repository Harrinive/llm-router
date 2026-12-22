import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
    completeChat,
    completeChatTurn,
    streamChat,
    type StreamEvent,
    type ToolDefinition,
} from '../dist/index.js';
import { createChunkedSseResponse, createJsonResponse, createMockFetch } from './helpers.js';

const WEATHER_TOOL: ToolDefinition = {
    name: 'get_weather',
    description: 'Return current weather for a city.',
    parameters: {
        type: 'object',
        properties: { city: { type: 'string' } },
        required: ['city'],
    },
};

describe('OpenAI, DeepSeek, OpenRouter, and openai-compat providers', () => {
    it('preserves completeChat text return and gpt-6-luna reasoning_effort logic', async () => {
        const { fetch, requests } = createMockFetch(() =>
            createJsonResponse({
                choices: [{ message: { content: '  Sunny day  ' }, finish_reason: 'stop' }],
            })
        );

        const text = await completeChat(
            { OPENAI_API_KEY: 'sk-test' },
            [{ role: 'user', content: 'Hello' }],
            { model: 'openai:gpt-6-luna', fetch }
        );

        assert.equal(text, 'Sunny day');
        assert.equal(requests.length, 1);
        assert.equal(requests[0]?.url, 'https://api.openai.com/v1/chat/completions');
        assert.equal(requests[0]?.headers.authorization, 'Bearer sk-test');
        assert.equal(requests[0]?.body.reasoning_effort, 'none');
        assert.equal(requests[0]?.body.temperature, 1);
    });

    it('routes DeepSeek, OpenRouter, and openai-compat through shared OpenAI-compatible transport', async () => {
        const { fetch, requests } = createMockFetch(() =>
            createJsonResponse({
                choices: [{ message: { content: 'ok' }, finish_reason: 'stop' }],
            })
        );

        await completeChat(
            { DEEPSEEK_API_KEY: 'dk-1' },
            [{ role: 'user', content: 'hi' }],
            { model: 'deepseek-chat', maxTokens: 128, temperature: 0.2, fetch }
        );
        await completeChat(
            { OPENROUTER_API_KEY: 'or-1' },
            [{ role: 'user', content: 'hi' }],
            { model: 'openrouter:google/gemini-2.5-flash:free', fetch }
        );
        await completeChat(
            { OPENAI_COMPAT_BASE_URL: 'http://localhost:11434/v1/' },
            [{ role: 'user', content: 'hi' }],
            { model: 'compat:qwen2.5:14b', fetch }
        );
        await completeChat(
            {},
            [{ role: 'user', content: 'hi' }],
            {
                model: 'openai-compat:gpt-6-luna',
                baseUrl: 'https://vllm.example.com/v1',
                apiKey: 'vllm-secret',
                fetch,
            }
        );

        assert.equal(requests[0]?.url, 'https://api.deepseek.com/v1/chat/completions');
        assert.equal(requests[0]?.headers.authorization, 'Bearer dk-1');
        assert.equal(requests[0]?.body.max_tokens, 128);
        assert.equal(requests[0]?.body.temperature, 0.2);
        assert.equal(requests[0]?.body.reasoning_effort, undefined);

        assert.equal(requests[1]?.url, 'https://openrouter.ai/api/v1/chat/completions');
        assert.equal(requests[1]?.body.model, 'google/gemini-2.5-flash:free');
        assert.equal(requests[1]?.body.temperature, undefined);

        assert.equal(requests[2]?.url, 'http://localhost:11434/v1/chat/completions');
        assert.equal(requests[2]?.body.model, 'qwen2.5:14b');
        assert.equal(requests[2]?.headers.authorization, undefined);

        assert.equal(requests[3]?.url, 'https://vllm.example.com/v1/chat/completions');
        assert.equal(requests[3]?.headers.authorization, 'Bearer vllm-secret');
        assert.equal(requests[3]?.body.reasoning_effort, undefined);
    });

    it('supports completeChatTurn tool calls and multi-turn tool result round-trip', async () => {
        const { fetch, requests } = createMockFetch((_req, index) => {
            if (index === 0) {
                return createJsonResponse({
                    choices: [
                        {
                            message: {
                                content: null,
                                tool_calls: [
                                    {
                                        id: 'call_abc',
                                        type: 'function',
                                        function: {
                                            name: 'get_weather',
                                            arguments: '{"city":"Tokyo"}',
                                        },
                                    },
                                ],
                            },
                            finish_reason: 'tool_calls',
                        },
                    ],
                });
            }
            return createJsonResponse({
                choices: [{ message: { content: 'It is 22C in Tokyo.' }, finish_reason: 'stop' }],
            });
        });

        const env = { OPENAI_API_KEY: 'sk-test' };
        const turn1 = await completeChatTurn(env, [{ role: 'user', content: 'Weather in Tokyo?' }], {
            model: 'openai:gpt-4o',
            tools: [WEATHER_TOOL],
            fetch,
        });

        assert.equal(turn1.text, '');
        assert.equal(turn1.stopReason, 'tool_calls');
        assert.deepEqual(turn1.toolCalls, [
            { id: 'call_abc', name: 'get_weather', arguments: { city: 'Tokyo' } },
        ]);

        const turn2 = await completeChatTurn(
            env,
            [
                { role: 'user', content: 'Weather in Tokyo?' },
                { role: 'assistant', content: '', toolCalls: turn1.toolCalls },
                {
                    role: 'tool',
                    toolCallId: 'call_abc',
                    name: 'get_weather',
                    content: '{"tempC":22}',
                },
            ],
            { model: 'openai:gpt-4o', tools: [WEATHER_TOOL], fetch }
        );

        assert.equal(turn2.text, 'It is 22C in Tokyo.');
        assert.equal(turn2.stopReason, 'stop');
        assert.deepEqual(turn2.toolCalls, []);

        const sentMessages = requests[1]?.body.messages as Array<Record<string, unknown>>;
        assert.equal(sentMessages[1]?.role, 'assistant');
        assert.equal(sentMessages[1]?.content, null);
        assert.deepEqual(sentMessages[2], {
            role: 'tool',
            content: '{"tempC":22}',
            tool_call_id: 'call_abc',
            name: 'get_weather',
        });
    });

    it('streams text deltas and incremental tool call deltas split across chunk boundaries', async () => {
        const encoder = new TextEncoder();
        const utf8Word = encoder.encode('東京');
        const payload = [
            ': OPENROUTER PROCESSING\r\n\r\n',
            'data: {"choices":[{"delta":{"content":"Check "},"finish_reason":null}]}\r',
            '\n\r\ndata: {"choices":[{"delta":{"content":"',
        ];
        const rest = [
            '"},"finish_reason":null}]}\n\n',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"get_w","arguments":"{\\"ci"}}]}}]}\n\n',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_2","function":{"name":"get_time","arguments":""}}]}}]}\n\n',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"eather","arguments":"ty\\":\\"Tokyo\\"}"}}]}}]}\n\n',
            'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n',
            'data: [DONE]\n\n',
        ];

        const chunks: (string | Uint8Array)[] = [
            ...payload,
            utf8Word.slice(0, 2),
            utf8Word.slice(2),
            ...rest,
        ];

        const controller = new AbortController();
        const { fetch, requests } = createMockFetch(() => createChunkedSseResponse(chunks));

        const events: StreamEvent[] = [];
        for await (const event of streamChat(
            { OPENROUTER_API_KEY: 'or-key' },
            [{ role: 'user', content: 'Weather?' }],
            {
                model: 'openrouter:openai/gpt-4o',
                tools: [WEATHER_TOOL],
                signal: controller.signal,
                fetch,
            }
        )) {
            events.push(event);
        }

        assert.equal(requests[0]?.body.stream, true);
        assert.equal(requests[0]?.signal, controller.signal);

        assert.deepEqual(events, [
            { type: 'text_delta', text: 'Check ' },
            { type: 'text_delta', text: '東京' },
            {
                type: 'tool_call',
                toolCall: { id: 'call_1', name: 'get_weather', arguments: { city: 'Tokyo' } },
            },
            {
                type: 'tool_call',
                toolCall: { id: 'call_2', name: 'get_time', arguments: {} },
            },
            {
                type: 'done',
                result: {
                    text: 'Check 東京',
                    toolCalls: [
                        { id: 'call_1', name: 'get_weather', arguments: { city: 'Tokyo' } },
                        { id: 'call_2', name: 'get_time', arguments: {} },
                    ],
                    stopReason: 'tool_calls',
                },
            },
        ]);
    });

    it('throws descriptive errors on non-2xx responses and missing compat baseUrl', async () => {
        const { fetch } = createMockFetch(
            () => new Response('rate limited', { status: 429 })
        );

        await assert.rejects(
            () =>
                completeChatTurn({ DEEPSEEK_API_KEY: 'dk' }, [{ role: 'user', content: 'hi' }], {
                    model: 'deepseek:deepseek-chat',
                    fetch,
                }),
            /DeepSeek request failed \(429\): rate limited/
        );

        await assert.rejects(async () => {
            for await (const _ of streamChat(
                { OPENAI_API_KEY: 'sk' },
                [{ role: 'user', content: 'hi' }],
                { model: 'openai:gpt-4o', fetch }
            )) {
                assert.fail('Expected streamChat to reject on HTTP 429');
            }
        }, /OpenAI request failed \(429\): rate limited/);

        await assert.rejects(
            () =>
                completeChatTurn({}, [{ role: 'user', content: 'hi' }], {
                    model: 'openai-compat:local-model',
                    fetch,
                }),
            /OPENAI_COMPAT_BASE_URL/
        );

        const emptyMock = createMockFetch(() =>
            createJsonResponse({ choices: [{ message: { content: '   ' }, finish_reason: 'stop' }] })
        );
        await assert.rejects(
            () =>
                completeChat({ OPENAI_API_KEY: 'sk' }, [{ role: 'user', content: 'hi' }], {
                    model: 'openai:gpt-4o',
                    fetch: emptyMock.fetch,
                }),
            /empty response/
        );
    });

    it('invokes globalThis.fetch with globalThis receiver for Cloudflare Workers compatibility', async () => {
        const originalFetch = globalThis.fetch;
        globalThis.fetch = function (this: unknown) {
            if (this !== globalThis) {
                throw new TypeError('Illegal invocation');
            }
            return Promise.resolve(
                createJsonResponse({
                    choices: [{ message: { content: 'bound ok' }, finish_reason: 'stop' }],
                })
            );
        } as typeof globalThis.fetch;

        try {
            const text = await completeChat(
                { OPENAI_COMPAT_BASE_URL: 'http://127.0.0.1:9999/v1' },
                [{ role: 'user', content: 'ping' }],
                { model: 'openai-compat:local' }
            );
            assert.equal(text, 'bound ok');
        } finally {
            globalThis.fetch = originalFetch;
        }
    });

    it('streams and round-trips reasoning_content for deepseek-reasoner tool loops', async () => {
        const chunks = [
            'data: {"choices":[{"delta":{"reasoning_content":"Think first. "},"finish_reason":null}]}\n\n',
            'data: {"choices":[{"delta":{"reasoning_content":"Call weather tool."},"finish_reason":null}]}\n\n',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_r1","function":{"name":"get_weather","arguments":"{\\"city\\":\\"Shanghai\\"}"}}]},"finish_reason":"tool_calls"}]}\n\n',
            'data: [DONE]\n\n',
        ];
        const { fetch, requests } = createMockFetch((_req, index) => {
            if (index === 0) return createChunkedSseResponse(chunks);
            return createJsonResponse({
                choices: [
                    {
                        message: {
                            reasoning_content: 'Summarized.',
                            content: 'Shanghai is 18C.',
                        },
                        finish_reason: 'stop',
                    },
                ],
            });
        });

        const env = { DEEPSEEK_API_KEY: 'ds-key' };
        const events: StreamEvent[] = [];
        for await (const event of streamChat(env, [{ role: 'user', content: 'Shanghai weather?' }], {
            model: 'deepseek:deepseek-reasoner',
            tools: [WEATHER_TOOL],
            fetch,
        })) {
            events.push(event);
        }

        const done = events.find((e) => e.type === 'done');
        assert.ok(done && done.type === 'done');
        assert.equal(done.result.reasoning, 'Think first. Call weather tool.');
        assert.deepEqual(
            events.filter((e) => e.type === 'reasoning_delta'),
            [
                { type: 'reasoning_delta', text: 'Think first. ' },
                { type: 'reasoning_delta', text: 'Call weather tool.' },
            ]
        );

        const turn2 = await completeChatTurn(
            env,
            [
                { role: 'user', content: 'Shanghai weather?' },
                {
                    role: 'assistant',
                    content: '',
                    reasoning: done.result.reasoning,
                    toolCalls: done.result.toolCalls,
                },
                {
                    role: 'tool',
                    toolCallId: 'call_r1',
                    name: 'get_weather',
                    content: '{"tempC":18}',
                },
            ],
            { model: 'deepseek:deepseek-reasoner', tools: [WEATHER_TOOL], fetch }
        );

        assert.equal(turn2.text, 'Shanghai is 18C.');
        assert.equal(turn2.reasoning, 'Summarized.');
        const sentMessages = requests[1]?.body.messages as Array<Record<string, unknown>>;
        assert.equal(sentMessages[1]?.reasoning_content, 'Think first. Call weather tool.');
    });

    it('serializes user image attachments as image_url content blocks while leaving text-only turns as strings', async () => {
        const { fetch, requests } = createMockFetch(() =>
            createJsonResponse({
                choices: [{ message: { content: 'Looks good.' }, finish_reason: 'stop' }],
            })
        );

        await completeChatTurn(
            { OPENAI_API_KEY: 'sk-test' },
            [
                {
                    role: 'user',
                    content: 'Compare this lamp',
                    images: [{ mimeType: 'image/jpeg', data: '/9j/4AAQ' }],
                },
            ],
            { model: 'openai:gpt-4o', fetch }
        );

        const sentMessages = requests[0]?.body.messages as Array<Record<string, unknown>>;
        assert.deepEqual(sentMessages, [
            {
                role: 'user',
                content: [
                    { type: 'text', text: 'Compare this lamp' },
                    { type: 'image_url', image_url: { url: 'data:image/jpeg;base64,/9j/4AAQ' } },
                ],
            },
        ]);
    });
});
