import { readFileSync } from 'node:fs';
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
