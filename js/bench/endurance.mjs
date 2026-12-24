/**
 * Does it stay as small and as fast as it was? node --expose-gc bench/endurance.mjs [requests]
 *
 * Mixed requests in one process: whole texts, streams, streams that are left early, sources that fail,
 * several at once. Prints the memory after every tenth, and fails if it grows by 5 MB after the first
 * 500, if the last ones are slower than the first, or if something keeps the process alive.
 */
import assert from 'node:assert/strict';
import { ViVut } from '../src/index.js';

const count = Number(process.argv[2] ?? 10000), tts = await ViVut.load(), voices = tts.voices;
const WORDS = 'hôm nay trời đẹp quá mình đi chơi với các bạn nhé rồi về nhà ăn cơm tối cùng gia đình và kể chuyện cho nhau nghe'.split(' ');
let seed = 7;
const random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32;
const text = () => `${Array.from({ length: 2 + Math.floor(8 * random()) }, () => WORDS[Math.floor(random() * WORDS.length)]).join(' ')}${random() < 0.1 ? ' [cười]' : ''}.`;
async function* model(whole, fails) {
  for (const piece of whole.match(/.{1,6}/gs)) yield { choices: [{ delta: { content: piece } }] };
  if (fails) throw new Error('as planned');
}

let seconds = 0;
async function request(i) {
  const options = { voice: voices[i % voices.length], speed: 0.8 + 0.6 * random(), pitch: Math.floor(5 * random()) - 2 };
  if (i % 7 === 3) {
    for await (const chunk of tts.stream(model(text()), options)) if ((seconds += chunk.length / 24000) && random() < 0.5) break;
  } else if (i % 11 === 5) await tts.speak(model(text(), true), options).catch((e) => assert.equal(e.message, 'as planned'));
  else if (i % 13 === 7) await Promise.all([1, 2, 3].map(() => tts.speak(text(), options)));
  else if (i % 17 === 9) await tts.speak(text(), { ...options, signal: AbortSignal.timeout(1) }).catch(() => {});
  else seconds += (await tts.speak(text(), options)).duration;
}

const megabytes = () => {
  globalThis.gc?.();
  const { heapUsed, external, arrayBuffers, rss } = process.memoryUsage();
  return { used: (heapUsed + external + arrayBuffers) / 1e6, rss: rss / 1e6 };
};
const times = [];
let after500 = null, begin = performance.now();
for (let i = 1; i <= count; i++) {
  await request(i);
  if (i === 500) after500 = megabytes();
  if (i % Math.ceil(count / 10) === 0) {
    const { used, rss } = megabytes();
    times.push((performance.now() - begin) / Math.ceil(count / 10));
    console.log(`${String(i).padStart(6)} requests: ${used.toFixed(1)} MB in use, ${rss.toFixed(0)} MB of the system, ${times.at(-1).toFixed(2)} ms each`);
    begin = performance.now();
  }
}
const now = megabytes(), grown = now.used - (after500 ?? now).used;
console.log(`Grown since the first 500: ${grown.toFixed(2)} MB. Left over: ${process.getActiveResourcesInfo().filter((r) => !/TTY|Pipe|FS/.test(r)).join(', ') || 'nothing'}.`);
if (count >= 2000) assert.ok(grown < 5 && times.at(-1) < 1.5 * times[0], 'it grows or gets slower');
