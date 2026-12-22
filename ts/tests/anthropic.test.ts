import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
    completeChatTurn,
    streamChat,
    type StreamEvent,
    type ToolDefinition,
} from '../dist/index.js';
import { createChunkedSseResponse, createJsonResponse, createMockFetch } from './helpers.js';

const SEARCH_TOOL: ToolDefinition = {
    name: 'search_docs',
    description: 'Search internal docs.',
    parameters: {
        type: 'object',
        properties: { query: { type: 'string' } },
        required: ['query'],
    },
};

describe('Anthropic provider and Cursor lazy loading', () => {
    it('preserves claude-sonnet-5-5 thinking and claude-opus-5-5 default max_tokens', async () => {
        const { fetch, requests } = createMockFetch(() =>
            createJsonResponse({
                content: [{ type: 'text', text: 'Ready' }],
                stop_reason: 'end_turn',
            })
        );

        const env = { ANTHROPIC_API_KEY: 'ant-key' };
        await completeChatTurn(env, [{ role: 'user', content: 'a' }], {
            model: 'claude:claude-sonnet-5-5',
            fetch,
        });
        await completeChatTurn(env, [{ role: 'user', content: 'b' }], {
            model: 'anthropic:claude-opus-5-5',
            fetch,
        });

        assert.equal(requests[0]?.url, 'https://api.anthropic.com/v1/messages');
        assert.equal(requests[0]?.headers['x-api-key'], 'ant-key');
        assert.equal(requests[0]?.headers['anthropic-version'], '2023-06-01');
        assert.deepEqual(requests[0]?.body.thinking, { type: 'between_tools' });
        assert.equal(requests[0]?.body.max_tokens, 4096);

        assert.equal(requests[1]?.body.thinking, undefined);
        assert.equal(requests[1]?.body.max_tokens, 16000);
    });

    it('supports tool_use and merged tool_result round-trips', async () => {
        const { fetch, requests } = createMockFetch((_req, index) => {
            if (index === 0) {
                return createJsonResponse({
                    content: [
                        { type: 'text', text: 'Checking docs.' },
                        {
                            type: 'tool_use',
                            id: 'toolu_1',
                            name: 'search_docs',
                            input: { query: 'workers' },
                        },
                    ],
                    stop_reason: 'tool_use',
                });
            }
            return createJsonResponse({
                content: [{ type: 'text', text: 'Cloudflare Workers uses fetch.' }],
                stop_reason: 'end_turn',
            });
        });

        const env = { ANTHROPIC_API_KEY: 'ant-key' };
        const turn1 = await completeChatTurn(
            env,
            [
                { role: 'system', content: 'Rule 1.' },
                { role: 'system', content: 'Rule 2.' },
                { role: 'user', content: 'Does Workers support fetch?' },
            ],
            { model: 'claude-sonnet-4-6', tools: [SEARCH_TOOL], fetch }
        );

        assert.equal(requests[0]?.body.system, 'Rule 1.\n\nRule 2.');
        assert.deepEqual(requests[0]?.body.tools, [
            {
                name: 'search_docs',
                description: 'Search internal docs.',
                input_schema: SEARCH_TOOL.parameters,
            },
        ]);
        assert.equal(turn1.text, 'Checking docs.');
        assert.equal(turn1.stopReason, 'tool_calls');
        assert.deepEqual(turn1.toolCalls, [
            { id: 'toolu_1', name: 'search_docs', arguments: { query: 'workers' } },
        ]);

        const turn2 = await completeChatTurn(
            env,
            [
                { role: 'user', content: 'Does Workers support fetch?' },
                { role: 'assistant', content: turn1.text, toolCalls: turn1.toolCalls },
                { role: 'tool', toolCallId: 'toolu_1', content: 'Yes, Web Fetch API.' },
                { role: 'tool', toolCallId: 'toolu_2', content: 'Also ReadableStream.' },
            ],
            { model: 'claude-sonnet-4-6', tools: [SEARCH_TOOL], fetch }
        );

        assert.equal(turn2.text, 'Cloudflare Workers uses fetch.');
        assert.equal(turn2.stopReason, 'stop');

        const sentMessages = requests[1]?.body.messages as Array<{
            role: string;
            content: unknown;
        }>;
        assert.deepEqual(sentMessages[1], {
            role: 'assistant',
            content: [
                { type: 'text', text: 'Checking docs.' },
                {
                    type: 'tool_use',
                    id: 'toolu_1',
                    name: 'search_docs',
                    input: { query: 'workers' },
                },
            ],
        });
        assert.deepEqual(sentMessages[2], {
            role: 'user',
            content: [
                { type: 'tool_result', tool_use_id: 'toolu_1', content: 'Yes, Web Fetch API.' },
                { type: 'tool_result', tool_use_id: 'toolu_2', content: 'Also ReadableStream.' },
            ],
        });
    });

    it('streams Anthropic SSE text and partial tool JSON across chunks', async () => {
        const sse = [
            'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1"}}\n\n',
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Look"}}\n\n',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ing up"}}\n\n',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n',
            'event: content_block_start\ndata: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_9","name":"search_docs","input":{}}}\n\n',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"que"}}\n\n',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"ry\\":\\"sse\\"}"}}\n\n',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":1}\n\n',
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"tool_use"}}\n\n',
            'event: message_stop\ndata: {"type":"message_stop"}\n\n',
        ];
        const joined = sse.join('');
        const splitChunks = [joined.slice(0, 140), joined.slice(140, 420), joined.slice(420)];

        const { fetch, requests } = createMockFetch(() => createChunkedSseResponse(splitChunks));

        const events: StreamEvent[] = [];
        for await (const event of streamChat(
            { ANTHROPIC_API_KEY: 'ant-key' },
            [{ role: 'user', content: 'Find SSE docs' }],
            { model: 'anthropic:claude-sonnet-4-6', tools: [SEARCH_TOOL], fetch }
        )) {
            events.push(event);
        }

        assert.equal(requests[0]?.body.stream, true);
        assert.deepEqual(events, [
            { type: 'text_delta', text: 'Look' },
            { type: 'text_delta', text: 'ing up' },
            {
                type: 'tool_call',
                toolCall: { id: 'toolu_9', name: 'search_docs', arguments: { query: 'sse' } },
            },
            {
                type: 'done',
                result: {
                    text: 'Looking up',
                    toolCalls: [{ id: 'toolu_9', name: 'search_docs', arguments: { query: 'sse' } }],
                    stopReason: 'tool_calls',
                },
            },
        ]);
    });

    it('surfaces Anthropic non-2xx errors and defers @cursor/sdk import until cursorChat runs', async () => {
        const { fetch } = createMockFetch(
            () => new Response('overloaded', { status: 529 })
        );

        await assert.rejects(
            () =>
                completeChatTurn({ ANTHROPIC_API_KEY: 'ant' }, [{ role: 'user', content: 'hi' }], {
                    model: 'anthropic:claude-haiku-4-5',
                    fetch,
                }),
            /Anthropic request failed \(529\): overloaded/
        );

        const sseErrMock = createMockFetch(() =>
            createChunkedSseResponse([
                'event: error\ndata: {"type":"error","error":{"type":"overloaded_error","message":"try again"}}\n\n',
            ])
        );
        await assert.rejects(async () => {
            for await (const _ of streamChat(
                { ANTHROPIC_API_KEY: 'ant' },
                [{ role: 'user', content: 'hi' }],
                { model: 'anthropic:claude-haiku-4-5', fetch: sseErrMock.fetch }
            )) {
                assert.fail('Expected streamChat to reject on Anthropic error event');
            }
        }, /Anthropic stream error: try again/);

        await assert.rejects(
            () =>
                completeChatTurn(
                    { CURSOR_API_KEY: 'ck', CURSOR_LOCAL_CWD: '/tmp' },
                    [{ role: 'user', content: 'hi' }],
                    { model: 'cursor:composer-2.5', tools: [SEARCH_TOOL] }
                ),
            /Cursor provider does not support tool calling/
        );

        await assert.rejects(
            () =>
                completeChatTurn(
                    { CURSOR_API_KEY: 'ck', CURSOR_LLM_RUNTIME: 'local', CURSOR_LOCAL_CWD: '/tmp' },
                    [{ role: 'user', content: 'hi' }],
                    { model: 'cursor:composer-2.5' }
                ),
            /@cursor\/sdk/
        );
    });

    it('serializes user image attachments as Anthropic base64 image blocks', async () => {
        const { fetch, requests } = createMockFetch(() =>
            createJsonResponse({
                content: [{ type: 'text', text: 'Nice desk setup.' }],
                stop_reason: 'end_turn',
            })
        );

        const turn = await completeChatTurn(
            { ANTHROPIC_API_KEY: 'ant-key' },
            [
                {
                    role: 'user',
                    content: 'Check glare here',
                    images: [{ mimeType: 'image/webp', data: 'UklGRg==' }],
                },
            ],
            { model: 'anthropic:claude-sonnet-4-6', fetch }
        );

        assert.equal(turn.text, 'Nice desk setup.');
        assert.deepEqual(requests[0]?.body.messages, [
            {
                role: 'user',
                content: [
                    {
                        type: 'image',
                        source: { type: 'base64', media_type: 'image/webp', data: 'UklGRg==' },
                    },
                    { type: 'text', text: 'Check glare here' },
                ],
            },
        ]);
    });
});
