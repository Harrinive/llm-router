import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
    formatModel,
    formatModelLog,
    messagesToPrompt,
    normalizeModelId,
    parseModel,
    resolveModelSpec,
} from '../dist/index.js';

describe('parseModel and model formatting', () => {
    it('parses explicit provider prefixes for all 7 providers', () => {
        assert.deepEqual(parseModel('openai:gpt-4o'), { provider: 'openai', modelId: 'gpt-4o' });
        assert.deepEqual(parseModel('anthropic:claude-sonnet-4-6'), {
            provider: 'anthropic',
            modelId: 'claude-sonnet-4-6',
        });
        assert.deepEqual(parseModel('cursor:composer-2.5'), {
            provider: 'cursor',
            modelId: 'composer-2.5',
        });
        assert.deepEqual(parseModel('gemini:gemini-2.5-flash'), {
            provider: 'gemini',
            modelId: 'gemini-2.5-flash',
        });
        assert.deepEqual(parseModel('deepseek:deepseek-chat'), {
            provider: 'deepseek',
            modelId: 'deepseek-chat',
        });
        assert.deepEqual(parseModel('openrouter:anthropic/claude-sonnet-4'), {
            provider: 'openrouter',
            modelId: 'anthropic/claude-sonnet-4',
        });
        assert.deepEqual(parseModel('openai-compat:llama3.3'), {
            provider: 'openai-compat',
            modelId: 'llama3.3',
        });
    });

    it('normalizes provider aliases case-insensitively', () => {
        assert.deepEqual(parseModel('claude:claude-opus-5-5'), {
            provider: 'anthropic',
            modelId: 'claude-opus-5-5',
        });
        assert.deepEqual(parseModel('GOOGLE:gemini-2.5-pro'), {
            provider: 'gemini',
            modelId: 'gemini-2.5-pro',
        });
        assert.deepEqual(parseModel('openai_compat:qwen2.5'), {
            provider: 'openai-compat',
            modelId: 'qwen2.5',
        });
        assert.deepEqual(parseModel('compat:mistral-small'), {
            provider: 'openai-compat',
            modelId: 'mistral-small',
        });
    });

    it('splits on the first colon so OpenRouter and tagged model IDs keep remaining colons', () => {
        assert.deepEqual(parseModel('openrouter:google/gemini-2.5-flash:free'), {
            provider: 'openrouter',
            modelId: 'google/gemini-2.5-flash:free',
        });
        assert.deepEqual(parseModel('compat:qwen2.5:14b-instruct'), {
            provider: 'openai-compat',
            modelId: 'qwen2.5:14b-instruct',
        });
    });

    it('auto-detects bare model IDs', () => {
        assert.deepEqual(parseModel('composer-2.5'), { provider: 'cursor', modelId: 'composer-2.5' });
        assert.deepEqual(parseModel('auto'), { provider: 'cursor', modelId: 'auto' });
        assert.deepEqual(parseModel('claude-haiku-4-5'), {
            provider: 'anthropic',
            modelId: 'claude-haiku-4-5',
        });
        assert.deepEqual(parseModel('gemini-2.5-flash'), {
            provider: 'gemini',
            modelId: 'gemini-2.5-flash',
        });
        assert.deepEqual(parseModel('deepseek-reasoner'), {
            provider: 'deepseek',
            modelId: 'deepseek-reasoner',
        });
        assert.deepEqual(parseModel('gpt-6-luna'), { provider: 'openai', modelId: 'gpt-6-luna' });
    });

    it('rejects empty, malformed, and unknown provider strings', () => {
        assert.throws(() => parseModel('   '), /non-empty/);
        assert.throws(() => parseModel('openai:   '), /missing model name/);
        assert.throws(() => parseModel('bedrock:claude-3'), /Unknown model provider/);
        assert.throws(() => parseModel('toString:foo'), /Unknown model provider/);
    });

    it('formats model specs and resolves fallbacks', () => {
        const spec = parseModel('google:gemini-2.5-flash');
        assert.equal(formatModel(spec), 'gemini:gemini-2.5-flash');
        assert.equal(formatModelLog(spec), 'gemini/gemini-2.5-flash');
        assert.deepEqual(resolveModelSpec(undefined, 'deepseek-chat'), {
            provider: 'deepseek',
            modelId: 'deepseek-chat',
        });
        assert.throws(() => resolveModelSpec(undefined), /No LLM model specified/);
    });

    it('normalizes model IDs against an allowlist', () => {
        const allowed = ['gemini:gemini-2.5-flash', 'openrouter:google/gemini-2.5-flash:free'];
        assert.equal(
            normalizeModelId({ GEMINI_API_KEY: 'k' }, 'google:gemini-2.5-flash', allowed),
            'gemini:gemini-2.5-flash'
        );
        assert.equal(
            normalizeModelId({ OPENROUTER_API_KEY: 'k' }, 'google/gemini-2.5-flash:free', allowed),
            'openrouter:google/gemini-2.5-flash:free'
        );
        assert.equal(normalizeModelId({ OPENROUTER_API_KEY: 'k' }, 'free', allowed), undefined);
        assert.equal(normalizeModelId({}, 'unknown:model', allowed), undefined);
    });

    it('formats chat messages into a prompt string', () => {
        const prompt = messagesToPrompt([
            { role: 'system', content: ' Be brief. ' },
            { role: 'user', content: 'Hi' },
            {
                role: 'assistant',
                content: 'Checking',
                toolCalls: [{ id: 'tc1', name: 'get_weather', arguments: { b: 2, a: 1 } }],
            },
        ]);
        assert.equal(
            prompt,
            '[System instructions]\nBe brief.\n\nHi\n\n[assistant]\nChecking\n[tool_call:get_weather({"a":1,"b":2})]'
        );
    });
});
