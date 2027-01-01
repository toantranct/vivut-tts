/** For the tests of the command and of its MCP server: a loudspeaker that writes down what it hears, and a client. */
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { delimiter, join } from 'node:path';
import { after } from 'node:test';
import { fileURLToPath } from 'node:url';

export const command = fileURLToPath(new URL('../bin/vivut.js', import.meta.url));
export const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** A folder with a name that is hard for programs. It is gone after the tests. */
export function newFolder() {
  const folder = mkdtempSync(join(tmpdir(), 'vivut thử & nghiệm '));
  process.on('exit', () => rmSync(folder, { recursive: true, force: true, maxRetries: 5 }));
  return folder;
}

const PLAYER = `import { appendFileSync, existsSync } from 'node:fs';
const [file, speed, hold] = process.argv.slice(2), note = (what) => appendFileSync(file + '.log', JSON.stringify({ what, pid: process.pid, time: Date.now() }) + '\\n');
note('begin');
let due = performance.now();
for await (const data of process.stdin) {
  appendFileSync(file, data);
  due = Math.max(due, performance.now()) + data.length / 48 / speed;
  const early = due - performance.now() - 200;
  if (early > 0) await new Promise((r) => setTimeout(r, early));
}
await new Promise((r) => setTimeout(r, Math.max(due - performance.now(), 0)));
for (let i = 0; hold && i < 3000 && !existsSync(file + '.go'); i++) await new Promise((r) => setTimeout(r, 20)); // a minute at most
note('end');`;
let players = 0;

/**
 * Stands for a loudspeaker that hears `speed` times as fast as people. `env` makes the command use it. One that has to
 * `hold` does not come to the end of a sound before `go()`: then a test need not be faster than it.
 */
export function loudspeaker(folder, speed = 20, hold = false) {
  const program = join(folder, 'player.mjs'), file = join(folder, `heard ${++players}`);
  writeFileSync(program, PLAYER);
  return Object.assign(heardIn(file), { env: { VIVUT_PLAYER: `"${process.execPath}" "${program}" "${file}" ${speed}${hold ? ' hold' : ''}` }, go: () => writeFileSync(`${file}.go`, '') });
}

const AFPLAY = `import { appendFileSync, readFileSync } from 'node:fs';
const [heard, speed, file] = process.argv.slice(2), bytes = readFileSync(file).subarray(44);
const note = (what) => appendFileSync(heard + '.log', JSON.stringify({ what, pid: process.pid, time: Date.now() }) + '\\n');
note('begin');
appendFileSync(heard, bytes);
setTimeout(note, bytes.length / 48 / speed, 'end');`;

/** The command as on a Mac, wherever there is a shell: `args` for Node, and an `afplay` that writes down what it hears. */
export function mac(folder, speed = 20, afplay) {
  const home = join(folder, `mac ${++players}`), file = join(home, 'heard'), temporary = join(home, 'tmp');
  mkdirSync(temporary, { recursive: true });
  writeFileSync(join(home, 'afplay.mjs'), AFPLAY);
  writeFileSync(join(home, 'afplay'), `#!/bin/sh\n${afplay ?? `exec "${process.execPath}" "${join(home, 'afplay.mjs')}" "${file}" ${speed} "$1"`}\n`, { mode: 0o755 });
  return Object.assign(heardIn(file), {
    args: ['--import', "data:text/javascript,Object.defineProperty(process,'platform',{value:'darwin'})", command],
    env: { ...process.env, PATH: `${home}${delimiter}${process.env.PATH}`, TMPDIR: temporary, TEMP: temporary, TMP: temporary },
    temporary,
  });
}

function heardIn(file) {
  return {
    file,
    /** The samples that arrived, 16 bits each. */
    get samples() {
      const bytes = existsSync(file) ? readFileSync(file) : Buffer.alloc(0);
      return new Int16Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + 2 * (bytes.length >> 1)));
    },
    get log() {
      return existsSync(`${file}.log`) ? readFileSync(`${file}.log`, 'utf8').trim().split('\n').map((line) => JSON.parse(line)) : [];
    },
  };
}

/** Run the command to its end. `program` is another copy of it. */
export function run(args, { input = '', env = {}, cwd, program = command } = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [program, ...args], { env: { ...process.env, ...env }, cwd, windowsHide: true }), out = [];
    let err = '';
    child.stdout.on('data', (data) => out.push(data));
    child.stderr.setEncoding('utf8').on('data', (data) => (err += data));
    child.on('error', reject);
    child.on('close', (code) => resolve({ code, out: Buffer.concat(out), text: Buffer.concat(out).toString('utf8'), err }));
    child.stdin.on('error', () => {});
    child.stdin.end(input);
  });
}

export const alive = (pid) => {
  try {
    return process.kill(pid, 0);
  } catch {
    return false;
  }
};

const META = { 'io.modelcontextprotocol/protocolVersion': '2026-07-28', 'io.modelcontextprotocol/clientCapabilities': {} };

/** A test that fails leaves its server alone, and the tests would never end. */
const servers = new Set();
after(() => servers.forEach((child) => child.kill('SIGKILL')));

/** A client of `vivut mcp` that can also misbehave. All that comes back has to be JSON-RPC, line by line. */
export class Client {
  messages = []; // what came without being an answer to `request`
  errors = '';
  #answers = new Map();
  #last = 0;

  /** `version`: null for clients from before 2026-07-28, whose requests have no `_meta`. */
  constructor({ env = {}, version = META['io.modelcontextprotocol/protocolVersion'], args = [command, 'mcp'] } = {}) {
    this.meta = version ? { ...META, 'io.modelcontextprotocol/protocolVersion': version } : null;
    this.child = spawn(process.execPath, args, { env: { ...process.env, ...env }, windowsHide: true });
    servers.add(this.child);
    this.gone = new Promise((resolve) => this.child.on('exit', (code, signal) => {
      servers.delete(this.child);
      resolve({ code, signal });
    }));
    this.child.on('close', () => this.#answers.forEach((answer, id) => answer({ error: { message: `The server ended without an answer to ${id}. ${this.errors}` } })));
    this.child.stdin.on('error', () => {});
    this.child.stderr.setEncoding('utf8').on('data', (text) => (this.errors += text));
    let rest = '';
    this.child.stdout.setEncoding('utf8').on('data', (text) => {
      const lines = (rest + text).split('\n');
      rest = lines.pop();
      for (const line of lines) {
        const message = JSON.parse(line); // or the test fails
        for (const one of Array.isArray(message) ? message : [message]) {
          if (one.jsonrpc !== '2.0') throw new Error(`no message of JSON-RPC: ${line}`);
          const waiting = this.#answers.get(one.id);
          if (waiting && !Array.isArray(message)) {
            this.#answers.delete(one.id);
            waiting(one);
          } else this.messages.push(one);
        }
      }
    });
  }

  /** Write a line, or bytes as they are. */
  write(line) {
    this.child.stdin.write(typeof line === 'string' || line instanceof Uint8Array ? line : `${JSON.stringify(line)}\n`);
  }

  /** The whole answer to a request. The promise has its `id`. */
  request(method, params = {}, meta = {}) {
    const id = `r${++this.#last}`, answer = new Promise((resolve) => this.#answers.set(id, resolve));
    this.write({ jsonrpc: '2.0', id, method, params: this.meta || Object.keys(meta).length ? { ...params, _meta: { ...this.meta, ...meta } } : params });
    return Object.assign(answer, { id });
  }

  /** The result of a tool. */
  async call(name, args = {}, meta = {}) {
    const { result, error } = await this.request('tools/call', { name, arguments: args }, meta);
    if (error) throw new Error(error.message);
    return { ...result, said: result.content[0].text, given: result.structuredContent };
  }

  close() {
    this.child.stdin.end();
    return this.gone;
  }
}
