/** The streams of language models, by the shapes that their clients give them. */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Texts, textOf } from '../src/pieces.js';

async function read(source) {
  let text = '';
  for await (const piece of new Texts(source)) text += piece;
  return text;
}
async function* gives(...pieces) {
  for (const piece of pieces) yield piece;
}

const answer = (body, type = 'text/plain') => new Response(body, { headers: { 'content-type': type } });

const STREAMS = {
  'strings': gives('Xin ', 'chào'),
  'a list': ['Xin ', Promise.resolve('chào')],
  'OpenAI, chat completions': gives({ choices: [{ delta: { role: 'assistant', content: '' } }] }, { choices: [{ delta: { content: 'Xin ' } }] },
    { choices: [{ delta: { content: 'chào' } }] }, { choices: [{ delta: {}, finish_reason: 'stop' }] }, { choices: [], usage: { total_tokens: 3 } }),
  'OpenAI, responses': gives({ type: 'response.created', response: {} }, { type: 'response.reasoning_text.delta', delta: 'Hmm' },
    { type: 'response.output_text.delta', delta: 'Xin ' }, { type: 'response.output_text.delta', delta: 'chào' }, { type: 'response.output_text.done', text: 'Xin chào' }),
  'Anthropic': gives({ type: 'message_start', message: {} }, { type: 'content_block_delta', delta: { type: 'thinking_delta', thinking: 'Hmm' } },
    { type: 'content_block_delta', delta: { type: 'text_delta', text: 'Xin ' } }, { type: 'text', text: 'Xin ' },
    { type: 'content_block_delta', delta: { type: 'text_delta', text: 'chào' } }, { type: 'message_stop' }),
  'Gemini': gives({ text: 'Xin ' }, { text: undefined, candidates: [{ content: { parts: [{ text: 'Hmm', thought: true }, { text: 'chào' }] } }] }, { text: undefined }),
  'Gemini, interactions': gives({ event_type: 'interaction.created', interaction: { status: 'in_progress' } }, { event_type: 'step.start', index: 0, step: { type: 'thought' } },
    { event_type: 'step.delta', index: 0, delta: { type: 'thought_summary', content: { type: 'text', text: 'Hmm' } } }, { event_type: 'step.delta', index: 1, delta: { type: 'text', text: 'Xin ' } },
    { event_type: 'step.delta', index: 1, delta: { type: 'text', text: 'chào' } }, { event_type: 'interaction.completed', interaction: { status: 'completed' } }),
  'Gemini, the older client': { stream: gives({ text: () => 'Xin ' }, { text: () => 'chào' }), response: Promise.resolve() },
  'Vercel AI SDK': { textStream: gives('only the full stream tells of errors'), fullStream: gives({ type: 'start' }, { type: 'text-delta', text: 'Xin ' }, { type: 'text-delta', text: 'chào' }) },
  'something with a textStream': { textStream: ReadableStream.from(['Xin ', 'chào']) },
  'Vercel AI SDK, all parts': gives({ type: 'start' }, { type: 'reasoning-delta', text: 'Hmm' }, { type: 'text-delta', text: 'Xin ' }, { type: 'text-delta', textDelta: 'chào' }),
  'Ollama, generate': gives({ response: 'Xin ', done: false }, { response: 'chào', done: true }),
  'Ollama over HTTP': answer('{"message":{"content":"Xin "}}\n{"message":{"content":"chào"},"done":true}', 'application/x-ndjson'),
  'Cloudflare Workers AI, the bytes of events': answer('data: {"response":"Xin "}\n\ndata: {"response":"chào"}\n\ndata: [DONE]\n\n').body,
  'a server that sends every piece as JSON': answer('data: "Xin "\n\ndata: "ch\\u00e0o"\n\n', 'text/event-stream'),
  'Ollama': gives({ message: { role: 'assistant', content: 'Xin ' } }, { message: { content: 'chào' }, done: true }),
  'LangChain': gives({ type: 'ai', content: '' }, { type: 'ai', content: 'Xin ' }, { type: 'ai', content: [{ type: 'reasoning', reasoning: 'Hmm' }, { type: 'text', text: 'chào' }] }),
  'LangChain before version 1': gives({ content: 'Xin ' }, { content: [{ type: 'text', text: 'chào' }] }),
  'LangGraph, messages': gives([{ type: 'human', content: 'Ai đó?' }, {}], [{ type: 'ai', content: 'Xin ' }, { langgraph_node: 'm' }], [{ type: 'tool', content: '{}' }, {}], [{ type: 'ai', content: 'chào' }, {}]),
  'the lines that toReadableStream() of a client makes': new Response(ReadableStream.from(['{"choices":[{"delta":{"content":"Xin "}}]}\n', '{"choices":[{"delta":{"content":"chào"}}]}\n'].map((line) => new TextEncoder().encode(line)))),
  'events as texts': gives('event: message\ndata: {"type":"content_block_delta","delta":{"type":"text_', 'delta","text":"Xin chào"}}\n\n'),
  'events after a comment': answer(': OPENROUTER PROCESSING\n\ndata: {"choices":[{"delta":{"content":"Xin chào"}}]}\n\n').body,
  'a file that was read without its encoding': new TextEncoder().encode('Xin chào'),
  'the text of an HTTP answer': new Response('Xin chào', { headers: { 'content-type': 'text/plain; charset=utf-8' } }),
  'an HTTP answer in a browser that has textStream()': Object.assign(answer('Xin chào'), { textStream: () => {} }),
  'the events of an HTTP answer': new Response('event: x\ndata: {"choices":[{"delta":{"content":"Xin "}}]}\n\ndata: {"choices":[{"delta":{"content":"chào"}}]}\n\ndata: [DONE]\n\n',
    { headers: { 'content-type': 'text/event-stream' } }),
};

for (const [name, stream] of Object.entries(STREAMS)) {
  test(name, async () => assert.equal(await read(stream), 'Xin chào'));
}

// LangGraph with streamMode "messages" gives [message, metadata]. A message of LangChain has `type` since version 1,
// before that only `_getType()` and a getter `text`; over the network it is what JSON.stringify makes of it.
const about = { langgraph_step: 1, langgraph_node: 'agent', tags: [] };
const old = (kind, content) => ({ content, additional_kwargs: {}, _getType: () => kind, get text() { return typeof content === 'string' ? content : ''; } });
const saved = (name, content) => ({ lc: 1, type: 'constructor', id: ['langchain_core', 'messages', name], kwargs: { content } });
const call = { name: 'weather', args: '{"city":', index: 0, type: 'tool_call_chunk' };
const GRAPHS = {
  'version 1': (type, content) => ({ type, content, tool_call_chunks: [] }),
  'the names of Python': (type, content) => ({ type: { ai: 'AIMessageChunk', tool: 'tool', human: 'human' }[type], content }),
  'before version 1': old,
  'as JSON': (type, content) => saved({ ai: 'AIMessageChunk', tool: 'ToolMessage', human: 'HumanMessage' }[type], content),
};
for (const [name, message] of Object.entries(GRAPHS)) {
  test(`LangGraph, ${name}`, async () => {
    const pieces = [message('human', 'Ai đó?'), { ...message('ai', ''), tool_call_chunks: [call] },
      message('ai', [{ type: 'tool_use', id: 't', name: 'weather', input: '' }, { type: 'input_json_delta', input: '{' }]),
      message('tool', '31 độ'), message('ai', 'Xin '), message('ai', [{ type: 'thinking', thinking: 'Hmm' }, { type: 'text', text: 'chào', index: 0 }])];
    assert.equal(await read(gives(...pieces.map((piece) => [piece, about]))), 'Xin chào'); // the graph
    assert.equal(await read(gives(...pieces)), 'Xin chào'); // the model alone
  });
}

test('other shapes that must not end in silence', async () => {
  assert.equal(textOf({ type: 'content-delta', delta: { message: { content: { text: 'Xin chào' } } } }), 'Xin chào');
  assert.equal(textOf({ choices: [{ delta: { content: null, refusal: 'Xin chào' } }] }), 'Xin chào');
  assert.equal(textOf({ type: 'refusal.delta', delta: 'Xin chào' }), 'Xin chào');
  const message = { type: 'ai', content: 'Xin chào' };
  for (const unknown of [{ agent: { messages: [message] } }, ['messages', [message, about]], [{ foo: 1 }, about], [[], [message, about]]]) {
    await assert.rejects(read(gives(unknown)), /no text in this piece.*stream of a language model.*iterable of strings/);
  }
});

const FAILURES = {
  'Vercel AI SDK': [gives({ type: 'start' }, { type: 'error', error: new RangeError('Invalid API key') }), RangeError, /^Invalid API key$/],
  'Vercel AI SDK, messages for a page': [gives({ type: 'error', errorText: 'An error occurred.' }), Error, /reported an error: An error occurred/],
  'OpenAI, chat completions': [gives({ error: { message: 'Overloaded', type: 'server_error' } }), Error, /reported an error: Overloaded/],
  'OpenAI, responses': [gives({ type: 'error', code: 'server_error', message: 'Overloaded' }), Error, /reported an error: Overloaded/],
  'OpenAI, a response that failed': [gives({ type: 'response.failed', response: { error: { message: 'Overloaded' } } }), Error, /reported an error: Overloaded/],
  'OpenRouter': [gives({ choices: [{ delta: { content: '' }, finish_reason: 'error' }], error: { code: 502, message: 'Overloaded' } }), Error, /reported an error: Overloaded/],
  'Anthropic': [gives({ type: 'error', error: { type: 'overloaded_error', message: 'Overloaded' } }), Error, /reported an error: Overloaded/],
  'Gemini, interactions': [gives({ event_type: 'error', error: { code: 'x', message: 'Overloaded' } }), Error, /reported an error: Overloaded/],
  'Gemini, an interaction that failed': [gives({ event_type: 'interaction.completed', interaction: { status: 'failed' } }), Error, /reported an error: the interaction failed/],
  'Ollama': [gives({ error: 'model not found' }), Error, /reported an error: model not found/],
  'an event with this name': [answer('event: error\ndata: Internal Server Error\n\n', 'text/event-stream'), Error, /reported an error: Internal Server Error/],
  'nobody knows why': [gives({ type: 'error' }), Error, /reported an error: it gave no reason/],
};

for (const [name, [stream, kind, message]] of Object.entries(FAILURES)) {
  test(`an error in the stream is an error: ${name}`, async () => {
    const error = await read(stream).then(() => null, (e) => e);
    assert.ok(error instanceof kind, String(error));
    assert.match(error.message, message);
  });
}

test('a tool that failed is no error of the stream, the model goes on', async () => {
  assert.equal(await read(gives({ type: 'tool-error', error: new Error('no such city') }, { type: 'text-delta', text: 'Xin chào' })), 'Xin chào');
});

test('letters that are cut between two packets of bytes', async () => {
  const bytes = new TextEncoder().encode('Đường về'), cut = Array.from(bytes, (b) => Uint8Array.of(b));
  assert.equal(await read(gives(...cut)), 'Đường về');
  assert.equal(await read(ReadableStream.from(cut)), 'Đường về');
  const events = new TextEncoder().encode('data: {"type":"response.output_text.delta","delta":"Đường về"}\r\n\r\n');
  assert.equal(await read(new Response(ReadableStream.from(Array.from(events, (b) => Uint8Array.of(b))), { headers: { 'content-type': 'text/event-stream' } })), 'Đường về');
});

test('line breaks and quotation marks in the text of events', async () => {
  assert.equal(await read(answer('data: Chào\ndata: bạn.\n\ndata: "Vâng", tôi nói.\n\ndata:  Hết', 'text/event-stream')), 'Chào\nbạn."Vâng", tôi nói. Hết');
});

test('what is no text says so', async () => {
  for (const wrong of [undefined, null, 5, {}, { a: 1 }, () => 'x']) assert.throws(() => new Texts(wrong), /ViVut can read a string, an iterable of strings or the stream/);
  await assert.rejects(read(answer('data: {"choices":[{"del', 'text/event-stream')), /has broken off, or it is no JSON: \{"choices":\[\{"del/);
  assert.throws(() => new Texts({ id: 'x', choices: [] }), /an object with id, choices. If this is the whole answer of a language model, ask it for a stream/);
  assert.throws(() => new Texts(answer('{}', 'application/json; charset=utf-8')), /answered with application\/json.*ask the language model for a stream/);
  assert.throws(() => new Texts(answer('<!DOCTYPE html>', 'text/html')), /answered with text\/html.*is the address right/);
  await assert.rejects(read(gives({ foo: 1, bar: 2 })), /no text in this piece.*foo, bar/);
  await assert.rejects(read(gives(5)), /no text in this piece.*number/);
  await assert.rejects(read([1, 2]), /no text in this piece.*number/);
  assert.equal(await read(gives(':D Chào bạn', ' {vui}')), ':D Chào bạn {vui}'); // this is text
  assert.throws(() => new Texts(new Response('no', { status: 401 })), /answered 401/);
  assert.equal(textOf(null), '');
});

test('to stop frees the language model at once, also when it stalls', async () => {
  const never = new Promise(() => {}), freed = [];
  const web = new Texts(new ReadableStream({ pull: () => never, cancel: () => freed.push('web stream') }));
  const client = Object.assign((async function* () { yield 'Xin'; await never; })(), { controller: { abort: () => freed.push('client') } });
  const own = { [Symbol.asyncIterator]: () => ({ next: () => never, return: async () => freed.push('own') }) };
  for (const texts of [web, new Texts(client), new Texts(own)]) {
    const reading = (async () => { for await (const _ of texts); })();
    await new Promise((resolve) => setTimeout(resolve, 5));
    texts.stop();
    texts.stop(); // once is enough
    void reading;
  }
  assert.deepEqual(freed, ['web stream', 'client', 'own']);
});

test('a promise of a text is one, too', async () => {
  assert.equal(await read(Promise.resolve('Xin chào')), 'Xin chào');
  assert.equal(await read(Promise.resolve(answer('data: {"choices":[{"delta":{"content":"Xin chào"}}]}\n\n', 'text/event-stream'))), 'Xin chào');
  await assert.rejects(read(Promise.resolve(new Response('no', { status: 500 }))), /answered 500/);
  await assert.rejects(read(Promise.reject(new TypeError('no network'))), /no network/);
  await assert.rejects(read(Promise.resolve({ id: 1 })), /an object with id/);
  // Whoever stops before it has come: it is freed when it comes.
  const seen = [], late = new Texts(new Promise((resolve) => setTimeout(resolve, 20, new ReadableStream({ cancel: () => seen.push('freed') })))), reading = read(late);
  late.stop();
  assert.equal(await reading, '');
  new Texts(Promise.resolve(new ReadableStream({ cancel: () => seen.push('never read') }))).stop();
  new Texts(Promise.reject(new Error('nobody wants to know'))).stop();
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.deepEqual(seen, ['freed', 'never read']);
});

test('to stop before it has begun asks nothing of the source, and frees it', async () => {
  const seen = [], web = new ReadableStream({ pull: () => seen.push('asked'), cancel: () => seen.push('web stream') }, { highWaterMark: 0 });
  const client = { controller: { abort: () => seen.push('client') }, [Symbol.asyncIterator]: () => ({ next: () => seen.push('asked') }) };
  const generator = (function* () { seen.push('asked'); yield 'Xin'; })();
  for (const source of [web, client, generator]) new Texts(source).stop();
  assert.deepEqual(seen, ['web stream', 'client']);
  assert.equal(generator.next().done, true);
  const ended = new Texts(Object.assign(gives('Xin'), { controller: { abort: () => seen.push('too late') } }));
  for await (const _ of ended);
  ended.stop();
  assert.equal(seen.length, 2);
});
