/** Stands in for the services of language models: the same short answer, word by word, in the format of each of them. */
import { createReadStream } from 'node:fs';
import { createServer } from 'node:http';

const ANSWER = 'Vì ánh sáng xanh bị tán xạ nhiều hơn các màu khác, nên nhìn về phía nào ta cũng thấy một màu xanh.';
const pieces = ANSWER.match(/\S+\s*/g);
const now = 1766500000;

const chat = (delta, finish = null) => ({ id: 'c1', object: 'chat.completion.chunk', created: now, model: 'test', choices: [{ index: 0, delta, finish_reason: finish }] });
const response = (status) => ({ id: 'r1', object: 'response', created_at: now, status, model: 'test', output: [], parallel_tool_calls: true, tool_choice: 'auto', tools: [] });
const FORMATS = [
  [/\/chat\/completions$/, () => [chat({ role: 'assistant', content: '' }), ...pieces.map((content) => chat({ content })), chat({}, 'stop'), '[DONE]']],
  [/\/responses$/, () => [
    { type: 'response.created', sequence_number: 0, response: response('in_progress') },
    ...pieces.map((delta, i) => ({ type: 'response.output_text.delta', sequence_number: i + 1, item_id: 'm1', output_index: 0, content_index: 0, delta, logprobs: [] })),
    { type: 'response.completed', sequence_number: 99, response: response('completed') },
  ]],
  [/\/v1\/messages$/, () => [
    { type: 'message_start', message: { id: 'm1', type: 'message', role: 'assistant', model: 'test', content: [], stop_reason: null, stop_sequence: null, usage: { input_tokens: 5, output_tokens: 1 } } },
    { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
    ...pieces.map((text) => ({ type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text } })),
    { type: 'content_block_stop', index: 0 },
    { type: 'message_delta', delta: { stop_reason: 'end_turn', stop_sequence: null }, usage: { output_tokens: 30 } },
    { type: 'message_stop' },
  ]],
  [/:streamGenerateContent/, () => pieces.map((text, i) => ({ candidates: [{ index: 0, content: { role: 'model', parts: [{ text }] }, ...(i === pieces.length - 1 ? { finishReason: 'STOP' } : {}) }], modelVersion: 'test' }))],
];

/** Starts the server; gives its address and how to stop it. */
export async function providers() {
  const server = createServer(async (request, answer) => {
    for await (const _ of request); // read it to its end
    const { pathname } = new URL(request.url, 'http://localhost');
    if (pathname.startsWith('/giong-doc/')) return createReadStream(new URL(`../../../js/src/${pathname.slice(11)}`, import.meta.url)).pipe(answer);
    if (pathname === '/api/hoi') {
      answer.writeHead(200, { 'Content-Type': 'text/plain; charset=utf-8' });
      for (const piece of pieces) answer.write(piece);
      return answer.end();
    }
    const [, events] = FORMATS.find(([path]) => path.test(pathname)) ?? [];
    if (!events) return answer.writeHead(404).end(`{"error": {"message": "there is no ${pathname}"}}`);
    answer.writeHead(200, { 'Content-Type': 'text/event-stream' });
    for (const event of events()) {
      if (event.type) answer.write(`event: ${event.type}\n`);
      answer.write(`data: ${typeof event === 'string' ? event : JSON.stringify(event)}\n\n`);
      await new Promise((resolve) => setTimeout(resolve, 5));
    }
    answer.end();
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  return { address: `http://127.0.0.1:${server.address().port}`, stop: () => server.close() };
}
