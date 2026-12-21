export type CapturedRequest = {
    url: string;
    method: string;
    headers: Record<string, string>;
    body: Record<string, unknown>;
    signal?: AbortSignal | null;
};

function normalizeHeaders(headersInit: RequestInit['headers']): Record<string, string> {
    const out: Record<string, string> = {};
    if (!headersInit) return out;
    if (headersInit instanceof Headers) {
        headersInit.forEach((value, key) => {
            out[key.toLowerCase()] = value;
        });
        return out;
    }
    if (Array.isArray(headersInit)) {
        for (const [key, value] of headersInit) {
            out[key.toLowerCase()] = value;
        }
        return out;
    }
    for (const [key, value] of Object.entries(headersInit)) {
        if (value !== undefined) {
            out[key.toLowerCase()] = value;
        }
    }
    return out;
}

export function createJsonResponse(payload: unknown, status = 200): Response {
    return new Response(JSON.stringify(payload), {
        status,
        headers: { 'Content-Type': 'application/json' },
    });
}

export function createChunkedSseResponse(chunks: readonly (string | Uint8Array)[], status = 200): Response {
    const encoder = new TextEncoder();
    const stream = new ReadableStream<Uint8Array>({
        start(controller) {
            for (const chunk of chunks) {
                controller.enqueue(typeof chunk === 'string' ? encoder.encode(chunk) : chunk);
            }
            controller.close();
        },
    });
    return new Response(stream, {
        status,
        headers: { 'Content-Type': 'text/event-stream' },
    });
}

export function createMockFetch(
    handler: (request: CapturedRequest, index: number) => Response | Promise<Response>
): { fetch: typeof globalThis.fetch; requests: CapturedRequest[] } {
    const requests: CapturedRequest[] = [];
    const mockFetch: typeof globalThis.fetch = async (input, init) => {
        const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
        const bodyText = typeof init?.body === 'string' ? init.body : '';
        const body = bodyText ? (JSON.parse(bodyText) as Record<string, unknown>) : {};
        const captured: CapturedRequest = {
            url,
            method: init?.method ?? 'GET',
            headers: normalizeHeaders(init?.headers),
            body,
            signal: init?.signal,
        };
        const index = requests.length;
        requests.push(captured);
        return handler(captured, index);
    };
    return { fetch: mockFetch, requests };
}
