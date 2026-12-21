import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
    anyLlmProviderConfigured,
    isModelConfigured,
    isProviderConfigured,
    requireApiKey,
    resolveCursorRuntime,
} from '../dist/index.js';

describe('config and environment resolution', () => {
    it('detects provider configuration for every provider including GOOGLE_API_KEY fallback', () => {
        assert.equal(anyLlmProviderConfigured({}), false);
        assert.equal(isProviderConfigured({ OPENAI_API_KEY: '   ' }, 'openai'), false);

        assert.equal(isProviderConfigured({ OPENAI_API_KEY: 'sk-1' }, 'openai'), true);
        assert.equal(isProviderConfigured({ ANTHROPIC_API_KEY: 'ak-1' }, 'anthropic'), true);
        assert.equal(isProviderConfigured({ CURSOR_API_KEY: 'ck-1' }, 'cursor'), true);
        assert.equal(isProviderConfigured({ GEMINI_API_KEY: 'gk-1' }, 'gemini'), true);
        assert.equal(isProviderConfigured({ GOOGLE_API_KEY: 'gk-2' }, 'gemini'), true);
        assert.equal(isProviderConfigured({ DEEPSEEK_API_KEY: 'dk-1' }, 'deepseek'), true);
        assert.equal(isProviderConfigured({ OPENROUTER_API_KEY: 'ok-1' }, 'openrouter'), true);

        assert.equal(
            isProviderConfigured({ OPENAI_COMPAT_API_KEY: 'only-key' }, 'openai-compat'),
            false
        );
        assert.equal(
            isProviderConfigured(
                { OPENAI_COMPAT_BASE_URL: 'http://localhost:11434/v1' },
                'openai-compat'
            ),
            true
        );

        assert.equal(anyLlmProviderConfigured({ GOOGLE_API_KEY: 'gk-2' }), true);
        assert.equal(
            anyLlmProviderConfigured({ OPENAI_COMPAT_BASE_URL: 'http://localhost:11434/v1' }),
            true
        );
    });

    it('checks model configuration via aliases and bare slugs', () => {
        assert.equal(isModelConfigured({ GOOGLE_API_KEY: 'gk' }, 'gemini-2.5-flash'), true);
        assert.equal(isModelConfigured({ DEEPSEEK_API_KEY: 'dk' }, 'deepseek-chat'), true);
        assert.equal(
            isModelConfigured(
                { OPENROUTER_API_KEY: 'ok' },
                'openrouter:google/gemini-2.5-flash:free'
            ),
            true
        );
        assert.equal(isModelConfigured({}, 'deepseek:deepseek-chat'), false);
        assert.equal(isModelConfigured({}, 'unknown:foo'), false);
        assert.equal(isModelConfigured({}, undefined), true);
    });

    it('returns required API keys and throws descriptive errors when missing', () => {
        assert.equal(
            requireApiKey({ GEMINI_API_KEY: 'primary', GOOGLE_API_KEY: 'fallback' }, 'gemini'),
            'primary'
        );
        assert.equal(requireApiKey({ GOOGLE_API_KEY: 'fallback' }, 'gemini'), 'fallback');
        assert.equal(requireApiKey({ DEEPSEEK_API_KEY: 'dk' }, 'deepseek'), 'dk');
        assert.equal(requireApiKey({ OPENROUTER_API_KEY: 'ok' }, 'openrouter'), 'ok');
        assert.equal(requireApiKey({ OPENAI_COMPAT_API_KEY: 'ck' }, 'openai-compat'), 'ck');

        assert.throws(() => requireApiKey({}, 'openai'), /OPENAI_API_KEY/);
        assert.throws(() => requireApiKey({}, 'anthropic'), /ANTHROPIC_API_KEY/);
        assert.throws(() => requireApiKey({}, 'cursor'), /CURSOR_API_KEY/);
        assert.throws(() => requireApiKey({}, 'gemini'), /GEMINI_API_KEY or GOOGLE_API_KEY/);
        assert.throws(() => requireApiKey({}, 'deepseek'), /DEEPSEEK_API_KEY/);
        assert.throws(() => requireApiKey({}, 'openrouter'), /OPENROUTER_API_KEY/);
        assert.throws(() => requireApiKey({}, 'openai-compat'), /OPENAI_COMPAT_API_KEY/);
    });

    it('resolves Cursor runtime safely even when globalThis.process is absent (Workers)', () => {
        assert.equal(resolveCursorRuntime({ CURSOR_LLM_RUNTIME: 'cloud' }), 'cloud');
        assert.equal(resolveCursorRuntime({ CURSOR_LLM_RUNTIME: 'local', NODE_ENV: 'production' }), 'local');
        assert.equal(resolveCursorRuntime({ CURSOR_CLOUD_REPO: 'https://github.com/a/b' }), 'cloud');
        assert.equal(resolveCursorRuntime({ NODE_ENV: 'production' }), 'cloud');

        const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'process');
        Object.defineProperty(globalThis, 'process', {
            value: undefined,
            configurable: true,
            writable: true,
        });
        try {
            assert.equal(resolveCursorRuntime({}), 'local');
        } finally {
            if (descriptor) {
                Object.defineProperty(globalThis, 'process', descriptor);
            }
        }
    });
});
