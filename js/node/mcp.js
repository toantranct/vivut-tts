/**
 * ViVút for AI assistants: `vivut mcp`, a server of the Model Context Protocol on the standard input and output.
 * With `--edition pro` it is ViVút Pro that speaks.
 *
 * It speaks both kinds of the protocol. Since revision 2026-07-28 every request tells the version and the abilities
 * of its client in `_meta`, and nothing is remembered between two of them; before that a connection began with
 * `initialize`. https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning
 *
 * The standard output belongs to the protocol alone. The voice is loaded when it is needed for the first time.
 */
import { readFileSync } from 'node:fs';
import { Tools } from './tools.js';

const MODERN = ['2026-07-28'], EARLIER = ['2025-11-25', '2025-06-18', '2025-03-26', '2024-11-05'];
const META = 'io.modelcontextprotocol/';
const LONGEST = 10e6; // bytes in a message
const INTRODUCTION = {
  light: ['reads Vietnamese aloud, on this computer, without a network or a key', 'It only reads Vietnamese, written with its tone marks: translate other languages first.'],
  pro: ['reads Vietnamese and English aloud, also both in one sentence, on this computer, without a key', 'It only reads these two, Vietnamese with its tone marks: translate other languages first.'],
};
const instructions = ([does, only]) => `ViVút ${does}. Use speak when the user wants to hear something (đọc to, đọc cho tôi nghe, phát âm), \
save_speech for a sound file (tạo file giọng nói, lồng tiếng, thuyết minh, text to speech), stop for silence. ${only} You cannot hear the result: when a number, date or abbreviation matters, look at normalize_text first. The voices are synthetic; do not use them to pretend to be a real person.`;

/** An error of the protocol, not of a tool. */
class Fault extends Error {
  constructor(code, message, data) {
    super(message);
    Object.assign(this, { code, data });
  }
}
const invalid = (message) => new Fault(-32602, message);

/** Answer the messages that come through `input` until it ends. */
export function serve({ input = process.stdin, output = process.stdout, edition = 'light' } = {}) {
  const { version } = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'));
  const me = { name: 'vivut', title: 'ViVút', version, websiteUrl: 'https://vivut.org' };
  const INSTRUCTIONS = instructions(INTRODUCTION[edition]), tools = new Tools(edition), open = new Map(); // id of a request -> what ends it
  let earlier = null; // the version of a connection that began with `initialize`

  const send = (message) => output.write(`${JSON.stringify(message)}\n`);
  const notify = (method, params) => send({ jsonrpc: '2.0', method, params });

  function answerTo(method, params, id, signal) {
    const { _meta: meta = {} } = params, wanted = meta?.[`${META}protocolVersion`], modern = wanted !== undefined;
    if (modern) {
      if (!MODERN.includes(wanted)) throw new Fault(-32022, 'Unsupported protocol version', { supported: MODERN, requested: wanted });
      if (typeof meta[`${META}clientCapabilities`] !== 'object' || !meta[`${META}clientCapabilities`]) throw invalid(`params._meta needs ${META}clientCapabilities.`);
    }
    // What a result needs besides itself since 2026-07-28. Lists may be kept for an hour: they never change.
    const complete = (result, list) => (modern ? { resultType: 'complete', ...result, ...(list && { ttlMs: 3600000, cacheScope: 'public' }), _meta: { [`${META}serverInfo`]: me } } : result);
    switch (method) {
      case 'tools/list':
        if (params.cursor !== undefined) throw invalid('There is only one page of tools: leave out the cursor.');
        return complete({ tools: tools.list }, true);
      case 'tools/call': {
        if (!tools.list.some((tool) => tool.name === params.name)) throw invalid(`Unknown tool: ${params.name}`);
        const token = meta?.progressToken;
        const progress = token === undefined ? null : (done, total, message) => signal.aborted || notify('notifications/progress', { progressToken: token, progress: done, total, message });
        return tools.call(params.name, params.arguments, { signal, progress }).then((result) => complete(result));
      }
      case 'server/discover':
        if (!modern) throw invalid(`params._meta needs ${META}protocolVersion and ${META}clientCapabilities.`);
        return complete({ supportedVersions: MODERN, capabilities: { tools: {} }, instructions: INSTRUCTIONS }, true);
      case 'subscriptions/listen': // nothing here ever changes, so this stays silent until it is cancelled
        if (!modern) break;
        notify('notifications/subscriptions/acknowledged', { _meta: { [`${META}subscriptionId`]: id }, notifications: {} });
        return new Promise(() => {});
      case 'initialize':
        if (modern) break;
        earlier = EARLIER.includes(params.protocolVersion) ? params.protocolVersion : EARLIER[0];
        return { protocolVersion: earlier, capabilities: { tools: {} }, serverInfo: me, instructions: INSTRUCTIONS };
      case 'ping':
        if (!modern) return {};
    }
    throw new Fault(-32601, `Method not found: ${method}`);
  }

  /** The answer to a message, or null if it wants none. */
  async function answer(message) {
    const { jsonrpc, id, method, params = {} } = message ?? {};
    const known = typeof id === 'string' || typeof id === 'number', named = known ? { id } : {};
    if (jsonrpc === '2.0' && method === undefined && ('result' in message || 'error' in message)) return null; // we never ask anything
    if (jsonrpc !== '2.0' || typeof method !== 'string' || (id !== undefined && !known) || typeof params !== 'object' || !params || Array.isArray(params)) {
      return { jsonrpc: '2.0', ...named, error: { code: -32600, message: 'This is no request of JSON-RPC 2.0.' } };
    }
    if (!known) {
      if (method === 'notifications/cancelled') open.get(params.requestId)?.abort();
      return null;
    }
    const end = new AbortController(), ended = new Promise((resolve) => end.signal.addEventListener('abort', () => resolve(null)));
    open.set(id, end);
    try {
      const result = await Promise.race([answerTo(method, params, id, end.signal), ended]);
      return end.signal.aborted ? null : { jsonrpc: '2.0', id, result };
    } catch (error) {
      if (end.signal.aborted) return null;
      const { code = -32603, message: text, data } = error instanceof Fault ? error : { message: error?.message ?? String(error) };
      return { jsonrpc: '2.0', id, error: { code, message: text, ...(data && { data }) } };
    } finally {
      if (open.get(id) === end) open.delete(id);
    }
  }

  async function take(line) {
    let message;
    try {
      message = JSON.parse(line);
    } catch {
      return send({ jsonrpc: '2.0', error: { code: -32700, message: 'This line is no JSON.' } });
    }
    let reply;
    if (!Array.isArray(message)) reply = await answer(message);
    else if (earlier === '2025-03-26' && message.length) { // the only revision with several messages in one
      const replies = (await Promise.all(message.map(answer))).filter(Boolean);
      reply = replies.length ? replies : null;
    } else reply = { jsonrpc: '2.0', error: { code: -32600, message: 'Send one message at a time.' } };
    if (reply && !leaving) send(reply);
  }

  let rest = [], size = 0, leaving = false; // bytes of a line whose end has not come
  input.on('data', (data) => {
    const bytes = Buffer.from(data); // some programs that start servers have an input of their own, which may give text
    for (let from = 0; from < bytes.length;) {
      const end = bytes.indexOf(10, from), piece = bytes.subarray(from, end < 0 ? undefined : end);
      from = end < 0 ? bytes.length : end + 1;
      size += piece.length;
      if (size <= LONGEST) rest.push(piece);
      if (end < 0) return;
      const line = Buffer.concat(rest).toString('utf8').replace(/^\uFEFF/, '').trim();
      if (size > LONGEST) send({ jsonrpc: '2.0', error: { code: -32600, message: `A message may have ${LONGEST / 1e6} MB at most.` } });
      else if (line) take(line);
      rest = [];
      size = 0;
    }
  });

  /** The client is gone: silence, no half files, and nothing of us stays. */
  async function leave() {
    if (leaving) return;
    leaving = true;
    for (const request of open.values()) request.abort();
    await Promise.race([tools.end(), new Promise((resolve) => setTimeout(resolve, 1000))]);
    process.exit(0);
  }
  input.on('end', leave).on('close', leave).on('error', leave);
  output.on('error', leave);
  for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.on(signal, leave);
  if (input.isTTY) process.stderr.write('This is the ViVút server for AI assistants. Programs talk to it, not people: see https://vivut.org/docs/ai/\n');
}
