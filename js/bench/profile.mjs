/**
 * Where does the time go? node bench/profile.mjs [relaxed|simd|plain]
 *
 * Milliseconds per second of speech that each function takes for itself, by the sampling profiler of V8. (Clocks around
 * every call would tell another story: there are thousands of calls that take less time than a clock.)
 */
import inspector from 'node:inspector/promises';
import { readFileSync } from 'node:fs';
import { cpus } from 'node:os';
import { Core, Speech } from '../src/core.js';
import { names } from '../tools/build_kernels.mjs';
import { TEXTS } from './texts.mjs';

const read = (name) => readFileSync(new URL(name, import.meta.url));
const core = await Core.load((name) => read(`../src/${name}`), process.argv[2] ?? '');
const speak = async () => {
  let samples = 0;
  for (const text of TEXTS) for await (const chunk of new Speech(core, { voice: core.voices[0].id }, text).pieces()) samples += chunk.length;
  return samples / core.sampleRate;
};
for (let i = 0; i < 25; i++) await speak(); // until everything is compiled

const session = new inspector.Session();
session.connect();
await session.post('Profiler.enable');
await session.post('Profiler.setSamplingInterval', { interval: 100 });
await session.post('Profiler.start');
let seconds = 0;
const start = performance.now();
while (performance.now() - start < 6000) seconds += await speak();
const all = performance.now() - start, { profile } = await session.post('Profiler.stop');

const nodes = new Map(profile.nodes.map((node) => [node.id, node.callFrame])), own = new Map();
profile.samples.forEach((id, i) => {
  const { functionName, url, lineNumber } = nodes.get(id), kernel = /wasm-function\[(\d+)\]/.exec(functionName)?.[1];
  const name = kernel ? `kernel ${names[kernel]}` : `${functionName || '(no name)'}, ${url.split('/').pop()} ${lineNumber + 1}`;
  own.set(name, (own.get(name) ?? 0) + profile.timeDeltas[i] / 1000);
});
console.log(`${cpus()[0].model.trim()}, ${process.arch}, ${process.version}, kernels "${core.engine.kind}", ${core.engine.bits} bits: ${(all / seconds).toFixed(1)} ms per second of speech`);
for (const [name, ms] of [...own].sort((a, b) => b[1] - a[1]).slice(0, 25)) {
  console.log(`${(ms / seconds).toFixed(2).padStart(6)} ms ${((100 * ms) / all).toFixed(1).padStart(5)} %  ${name}`);
}
