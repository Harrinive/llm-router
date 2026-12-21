export type SseEvent = {
    event?: string;
    data: string;
};

export function isRecord(value: unknown): value is Record<string, unknown> {
    return typeof value === 'object' && value !== null && !Array.isArray(value);
}

export function stripTrailingSlashes(url: string): string {
    return url.replace(/\/+$/, '');
}

export function parseToolArguments(raw: string, toolName: string): Record<string, unknown> {
    const trimmed = raw.trim();
    if (!trimmed) return {};
    let parsed: unknown;
    try {
        parsed = JSON.parse(trimmed);
    } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        throw new Error(`Invalid JSON arguments for tool "${toolName}": ${message}`);
    }
    if (!isRecord(parsed)) {
        throw new Error(`Expected JSON object arguments for tool "${toolName}".`);
    }
    return parsed;
}

export async function* parseSseStream(body: ReadableStream<Uint8Array>): AsyncGenerator<SseEvent> {
    const reader = body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';
    let eventName: string | undefined;
    let dataLines: string[] = [];
    let finished = false;

    const processLine = (rawLine: string): SseEvent | undefined => {
        const line = rawLine.endsWith('\r') ? rawLine.slice(0, -1) : rawLine;
        if (line === '') {
            if (dataLines.length === 0) {
                eventName = undefined;
                return undefined;
            }
            const event: SseEvent =
                eventName !== undefined
                    ? { event: eventName, data: dataLines.join('\n') }
                    : { data: dataLines.join('\n') };
            eventName = undefined;
            dataLines = [];
            return event;
        }
        if (line.startsWith(':')) {
            return undefined;
        }
        const colon = line.indexOf(':');
        const field = colon === -1 ? line : line.slice(0, colon);
        let value = colon === -1 ? '' : line.slice(colon + 1);
        if (value.startsWith(' ')) {
            value = value.slice(1);
        }
        if (field === 'event') {
            eventName = value;
        } else if (field === 'data') {
            dataLines.push(value);
        }
        return undefined;
    };

    try {
        while (true) {
            const { value, done } = await reader.read();
            if (done) {
                finished = true;
                break;
            }
            buffer += decoder.decode(value, { stream: true });

            let newlineIndex = buffer.indexOf('\n');
            while (newlineIndex !== -1) {
                const line = buffer.slice(0, newlineIndex);
                buffer = buffer.slice(newlineIndex + 1);
                const event = processLine(line);
                if (event) yield event;
                newlineIndex = buffer.indexOf('\n');
            }
        }

        buffer += decoder.decode();
        if (buffer.length > 0) {
            const remainingLines = buffer.split('\n');
            for (const line of remainingLines) {
                const event = processLine(line);
                if (event) yield event;
            }
        }
        if (dataLines.length > 0) {
            yield eventName !== undefined
                ? { event: eventName, data: dataLines.join('\n') }
                : { data: dataLines.join('\n') };
        }
    } finally {
        if (!finished) {
            await reader.cancel().catch(() => {});
        }
        reader.releaseLock();
    }
}
