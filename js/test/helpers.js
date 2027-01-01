import { createHash } from 'node:crypto';
import { cpSync, mkdtempSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Core, Speech } from '../src/core.js';
import { unzip } from '../src/file.js';
import { resolve } from '../src/options.js';

export const file = async (path) => unzip(readFileSync(new URL(path, import.meta.url)));
export const data = (name) => readFileSync(new URL(`../src/${name}`, import.meta.url));

let core;
/** The real model, loaded once. */
export const theCore = () => (core ??= Core.load(data));

export function join(chunks) {
  const all = new Float32Array(chunks.reduce((n, c) => n + c.length, 0));
  chunks.reduce((at, c) => (all.set(c, at), at + c.length), 0);
  return all;
}

/** For sounds and files: when long ones differ, assert.deepEqual writes a report that needs memory with the square of their length. */
export function same(a, b) {
  return a.length === b.length && a.every((x, i) => Object.is(x, b[i]) || x === b[i]);
}

/** The largest and the usual difference of two sounds. */
export function difference(a, b) {
  let most = 0, sum = 0;
  for (let i = 0; i < a.length; i++) {
    most = Math.max(most, Math.abs(a[i] - b[i]));
    sum += (a[i] - b[i]) ** 2;
  }
  return { most, rms: Math.sqrt(sum / a.length) };
}

/**
 * A folder with a copy of the package's source, which has the small random model of ViVút Pro instead of the real one and looks
 * for it at `address`. `far` are the bytes of the files that belong there. With `command` it is the whole package, whose source
 * is in `src`.
 */
export function smallPro(address, { command = false } = {}) {
  const folder = mkdtempSync(`${tmpdir()}${sep}vivut-pro-`), own = new URL('fixtures/pro/', import.meta.url), src = new URL('../src/', import.meta.url), code = command ? `${folder}/src` : folder;
  cpSync(fileURLToPath(src), code, { recursive: true, filter: (path) => !/pro[\\/](model|sounds-[\w-]+)\.bin$/.test(path) });
  for (const name of command ? ['bin', 'node', 'package.json'] : []) cpSync(fileURLToPath(new URL(`../${name}`, import.meta.url)), `${folder}/${name}`, { recursive: true });
  const far = Object.fromEntries(readdirSync(own).filter((name) => name !== 'expected.bin').map((name) => [name, readFileSync(new URL(name, own))]));
  const files = Object.fromEntries(Object.entries(far).map(([name, bytes]) => [name, { bytes: bytes.length, sha256: createHash('sha256').update(bytes).digest('hex') }]));
  const text = { bytes: statSync(new URL('pro/text.bin', src)).size };
  writeFileSync(`${code}/pro/sizes.js`, `export const ADDRESS = ${JSON.stringify(address)}, FILES = ${JSON.stringify(files)}, TEXT = ${JSON.stringify(text)};`);
  return { folder, far };
}

/** `follow` for a text that comes at given times, with a listener who hears every piece at once. */
export async function listen(live, events, tell = () => {}) {
  let now = 0, end = 0, waited = 0;
  tell(() => now);
  const chunks = [], left = [...events], come = () => left.length && left[0][0] <= now;
  const get = async (seconds) => {
    if (!come()) {
      if (left[0][0] > now + seconds) {
        now += seconds + 1e-6;
        return undefined;
      }
      now = left[0][0];
    }
    let text = '';
    let empty = false;
    while (come() && left[0][1] !== null) {
      text += left[0][1];
      empty = left.shift()[1] === '';
    }
    return text || (empty ? '' : null);
  };
  for await (const audio of live.follow(get, () => live.made - Math.max(end - now, 0) * 24000, () => now)) {
    if (chunks.length) waited += Math.max(now - end, 0);
    end = Math.max(end, now) + audio.length / 24000;
    chunks.push(audio);
  }
  return { audio: join(chunks), waited };
}

/** The sound of a text: whole, or as if a language model wrote it in pieces, `size` letters each. */
export async function say(core, text, options = {}, size = 0) {
  const speech = new Speech(core, resolve(core.voices, options), size ? null : text), chunks = [];
  if (size) {
    for (let i = 0; i < text.length; i += size) speech.push(text.slice(i, i + size));
    speech.close();
  }
  for await (const chunk of speech.pieces()) chunks.push(chunk);
  return Object.assign(join(chunks), { words: chunks.flatMap((c) => c.words), live: speech.live });
}
