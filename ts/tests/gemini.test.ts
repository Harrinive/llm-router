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

const CALC_TOOL: ToolDefinition = {
    name: 'multiply',
    description: 'Multiply two numbers.',
    parameters: {
        type: 'object',
        properties: { a: { type: 'number' }, b: { type: 'number' } },
        required: ['a', 'b'],
    },
};

describe('Gemini provider', () => {
    it('sends x-goog-api-key header (never in query string), systemInstruction, and handles functionCall/functionResponse round-trip', async () => {
        const { fetch, requests } = createMockFetch((_req, index) => {
            if (index === 0) {
                return createJsonResponse({
                    candidates: [
                        {
                            content: {
                                role: 'model',
                                parts: [
                                    { thought: true, text: 'Internal reasoning' },
                                    { functionCall: { name: 'multiply', args: { a: 6, b: 7 } } },
                                ],
                            },
                            finishReason: 'STOP',
                        },
                    ],
                });
            }
            return createJsonResponse({
                candidates: [
                    {
                        content: {
                            role: 'model',
                            parts: [{ text: '6 times 7 is 42.' }],
                        },
                        finishReason: 'STOP',
                    },
                ],
            });
        });

        const env = { GOOGLE_API_KEY: 'goog-secret-key' };
        const turn1 = await completeChatTurn(
            env,
            [
                { role: 'system', content: 'Be exact.' },
                { role: 'user', content: 'What is 6 * 7?' },
            ],
            {
                model: 'google:gemini-2.5-flash',
                maxTokens: 256,
                temperature: 0.1,
                tools: [CALC_TOOL],
                fetch,
            }
        );

        assert.equal(
            requests[0]?.url,
            'https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent'
        );
        assert.equal(requests[0]?.url.includes('goog-secret-key'), false);
        assert.equal(requests[0]?.headers['x-goog-api-key'], 'goog-secret-key');
        assert.deepEqual(requests[0]?.body.systemInstruction, {
            parts: [{ text: 'Be exact.' }],
        });
        assert.deepEqual(requests[0]?.body.generationConfig, {
            maxOutputTokens: 256,
            temperature: 0.1,
        });
        assert.deepEqual(requests[0]?.body.tools, [{ functionDeclarations: [CALC_TOOL] }]);

        assert.equal(turn1.text, '');
        assert.equal(turn1.stopReason, 'tool_calls');
        assert.deepEqual(turn1.toolCalls, [
            { id: 'gemini_call_0', name: 'multiply', arguments: { a: 6, b: 7 } },
        ]);

        const turn2 = await completeChatTurn(
            env,
            [
                { role: 'system', content: 'Be exact.' },
                { role: 'user', content: 'What is 6 * 7?' },
                { role: 'assistant', content: '', toolCalls: turn1.toolCalls },
                { role: 'tool', toolCallId: 'gemini_call_0', content: '{"product":42}' },
                { role: 'tool', name: 'audit_log', content: 'recorded' },
            ],
            { model: 'gemini-2.5-flash', tools: [CALC_TOOL], fetch }
        );

        assert.equal(turn2.text, '6 times 7 is 42.');
        assert.equal(turn2.stopReason, 'stop');

        const contents = requests[1]?.body.contents as Array<{
            role: string;
            parts: Record<string, unknown>[];
        }>;
        assert.deepEqual(contents, [
            { role: 'user', parts: [{ text: 'What is 6 * 7?' }] },
            { role: 'model', parts: [{ functionCall: { name: 'multiply', args: { a: 6, b: 7 } } }] },
            {
                role: 'user',
                parts: [
                    { functionResponse: { name: 'multiply', response: { product: 42 } } },
                    { functionResponse: { name: 'audit_log', response: { result: 'recorded' } } },
                ],
            },
        ]);
    });

    it('streams Gemini SSE responses across chunk boundaries', async () => {
        const { fetch, requests } = createMockFetch(() =>
            createChunkedSseResponse([
                'data: {"candidates":[{"content":{"parts":[{"thought":true,"text":"skip"},{"text":"Hel"}]},"finishReason":null}]}\r\n\r\n',
                'data: {"candidates":[{"content":{"parts":[{"text":"lo "},{"functionCall":{"id":"fc_9","name":"multiply","args":{"a":2,"b":3}}}]},"finishReason":"STOP"}]}\n\n',
            ])
        );

        const events: StreamEvent[] = [];
        for await (const event of streamChat(
            { GEMINI_API_KEY: 'gem-key' },
            [{ role: 'user', content: 'Stream please' }],
            { model: 'gemini:gemini-2.5-pro', tools: [CALC_TOOL], fetch }
        )) {
            events.push(event);
        }

        assert.equal(
            requests[0]?.url,
            'https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse'
        );
        assert.equal(requests[0]?.url.includes('gem-key'), false);
        assert.equal(requests[0]?.headers['x-goog-api-key'], 'gem-key');

        assert.deepEqual(events, [
            { type: 'text_delta', text: 'Hel' },
            { type: 'text_delta', text: 'lo ' },
            {
                type: 'tool_call',
                toolCall: { id: 'fc_9', name: 'multiply', arguments: { a: 2, b: 3 } },
            },
            {
                type: 'done',
                result: {
                    text: 'Hello ',
                    toolCalls: [{ id: 'fc_9', name: 'multiply', arguments: { a: 2, b: 3 } }],
                    stopReason: 'tool_calls',
                },
            },
        ]);
    });

    it('supports completeChat and reports non-2xx errors', async () => {
        const okMock = createMockFetch(() =>
            createJsonResponse({
                candidates: [
                    { content: { parts: [{ text: '  Done  ' }] }, finishReason: 'MAX_TOKENS' },
                ],
            })
        );
        const text = await completeChat(
            { GEMINI_API_KEY: 'gem-key' },
            [{ role: 'user', content: 'Hi' }],
            { model: 'gemini-2.5-flash', fetch: okMock.fetch }
        );
        assert.equal(text, 'Done');

        const errMock = createMockFetch(() => new Response('invalid api key', { status: 403 }));
        await assert.rejects(
            () =>
                completeChatTurn({ GEMINI_API_KEY: 'bad' }, [{ role: 'user', content: 'Hi' }], {
                    model: 'gemini:gemini-2.5-flash',
                    fetch: errMock.fetch,
                }),
            /Gemini request failed \(403\): invalid api key/
        );
        await assert.rejects(async () => {
            for await (const _ of streamChat(
                { GEMINI_API_KEY: 'bad' },
                [{ role: 'user', content: 'Hi' }],
                { model: 'gemini:gemini-2.5-flash', fetch: errMock.fetch }
            )) {
                assert.fail('Expected streamChat to reject on HTTP 403');
            }
        }, /Gemini request failed \(403\): invalid api key/);
    });

    it('serializes user image attachments as inlineData parts alongside text', async () => {
        const { fetch, requests } = createMockFetch(() =>
            createJsonResponse({
                candidates: [
                    { content: { parts: [{ text: 'That is a lamp.' }] }, finishReason: 'STOP' },
                ],
            })
        );

        const turn = await completeChatTurn(
            { GEMINI_API_KEY: 'gem-key' },
            [
                {
                    role: 'user',
                    content: 'What is this?',
                    images: [{ mimeType: 'image/png', data: 'iVBORw0KGgo=' }],
                },
            ],
            { model: 'gemini:gemini-2.5-flash', fetch }
        );

        assert.equal(turn.text, 'That is a lamp.');
        assert.deepEqual(requests[0]?.body.contents, [
            {
                role: 'user',
                parts: [
                    { text: 'What is this?' },
                    { inlineData: { mimeType: 'image/png', data: 'iVBORw0KGgo=' } },
                ],
            },
        ]);
    });

    it('sanitizes unsupported JSON Schema keywords from tool parameters and preserves thoughtSignature', async () => {
        const strictTool: ToolDefinition = {
            name: 'search_docs',
            description: 'Search docs with strict schema.',
            parameters: {
                $schema: 'https://json-schema.org/draft/2020-12/schema',
                type: 'object',
                title: 'SearchDocsParams',
                additionalProperties: false,
                properties: {
                    query: {
                        type: 'string',
                        description: 'Keywords',
                        default: 'lamp',
                    },
                    filter: {
                        type: 'object',
                        additionalProperties: false,
                        properties: {
                            category: { type: ['string', 'null'], description: 'Optional category' },
                            tags: {
                                type: 'array',
                                items: { type: 'string', const: 'verified' },
                                uniqueItems: true,
                            },
                        },
                        required: ['category', 'nonexistent_key'],
                    },
                },
                required: ['query'],
            },
        };
        const noArgTool: ToolDefinition = {
            name: 'ping',
            description: 'No arguments.',
            parameters: {
                type: 'object',
                properties: {},
                additionalProperties: false,
            },
        };

        const { fetch, requests } = createMockFetch((_req, index) => {
            if (index === 0) {
                return createJsonResponse({
                    candidates: [
                        {
                            content: {
                                role: 'model',
                                parts: [
                                    {
                                        functionCall: {
                                            name: 'search_docs',
                                            args: { query: 'leader' },
                                        },
                                        thoughtSignature: 'sig-opaque-123',
                                    },
                                ],
                            },
                            finishReason: 'STOP',
                        },
                    ],
                });
            }
            return createJsonResponse({
                candidates: [
                    {
                        content: { role: 'model', parts: [{ text: 'Found it.' }] },
                        finishReason: 'STOP',
                    },
                ],
            });
        });

        const turn1 = await completeChatTurn(
            { GEMINI_API_KEY: 'gem-key' },
            [{ role: 'user', content: 'Find leader' }],
            { model: 'gemini:gemini-2.5-flash', tools: [strictTool, noArgTool], fetch }
        );

        assert.deepEqual(requests[0]?.body.tools, [
            {
                functionDeclarations: [
                    {
                        name: 'search_docs',
                        description: 'Search docs with strict schema.',
                        parameters: {
                            type: 'object',
                            properties: {
                                query: { type: 'string', description: 'Keywords' },
                                filter: {
                                    type: 'object',
                                    properties: {
                                        category: {
                                            type: 'string',
                                            nullable: true,
                                            description: 'Optional category',
                                        },
                                        tags: {
                                            type: 'array',
                                            items: { type: 'string', enum: ['verified'] },
                                        },
                                    },
                                    required: ['category'],
                                },
                            },
                            required: ['query'],
                        },
                    },
                    {
                        name: 'ping',
                        description: 'No arguments.',
                    },
                ],
            },
        ]);
        assert.deepEqual(turn1.toolCalls, [
            {
                id: 'gemini_call_0',
                name: 'search_docs',
                arguments: { query: 'leader' },
                thoughtSignature: 'sig-opaque-123',
            },
        ]);

        const turn2 = await completeChatTurn(
            { GEMINI_API_KEY: 'gem-key' },
            [
                { role: 'user', content: 'Find leader' },
                { role: 'assistant', content: '', toolCalls: turn1.toolCalls },
                { role: 'tool', toolCallId: 'gemini_call_0', content: '{"hits":1}' },
            ],
            { model: 'gemini:gemini-2.5-flash', tools: [strictTool], fetch }
        );

        assert.equal(turn2.text, 'Found it.');
        const contents = requests[1]?.body.contents as Array<{
            role: string;
            parts: Record<string, unknown>[];
        }>;
        assert.deepEqual(contents[1], {
            role: 'model',
            parts: [
                {
                    functionCall: { name: 'search_docs', args: { query: 'leader' } },
                    thoughtSignature: 'sig-opaque-123',
                },
            ],
        });
    });
});
