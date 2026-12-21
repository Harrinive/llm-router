import type { ChatMessage } from './types.js';

export function messagesToPrompt(messages: readonly ChatMessage[]): string {
    const parts: string[] = [];
    for (const message of messages) {
        const content = message.content.trim();
        if (message.role === 'system') {
            if (content) {
                parts.push(`[System instructions]\n${content}`);
            }
        } else if (message.role === 'user') {
            if (content) {
                parts.push(content);
            }
        } else {
            const bodyParts: string[] = [];
            if (content) {
                bodyParts.push(content);
            }
            if (message.toolCalls) {
                for (const toolCall of message.toolCalls) {
                    const sortedArgs = Object.fromEntries(
                        Object.entries(toolCall.arguments).sort(([a], [b]) => a.localeCompare(b))
                    );
                    bodyParts.push(`[tool_call:${toolCall.name}(${JSON.stringify(sortedArgs)})]`);
                }
            }
            if (bodyParts.length > 0) {
                parts.push(`[${message.role}]\n${bodyParts.join('\n')}`);
            }
        }
    }
    return parts.join('\n\n');
}
