/** The JavaScript package for systems.py: a sentence in each line that comes in, its times in each line that goes out. */
import { readFileSync } from 'node:fs';
import { createInterface } from 'node:readline';

const began = performance.now(), here = (path) => new URL(`../../js/${path}`, import.meta.url);
const { ViVut } = await import(here('src/index.js')), tts = await ViVut.load({ voice: 'mai-anh' });
const say = (answer) => process.stdout.write(`${JSON.stringify(answer)}\n`);
for (let i = 0; i < 2; i++) await tts.speak('xin chào các bạn, hôm nay trời đẹp quá.');
say({ version: JSON.parse(readFileSync(here('package.json'), 'utf8')).version, runtime: `WebAssembly (${tts.engine}), Node ${process.versions.node}`, streams: true, ready_s: Math.round((performance.now() - began) / 10) / 100 });
for await (const line of createInterface({ input: process.stdin })) {
  const text = JSON.parse(line);
  let start = performance.now(), first = 0;
  for await (const _ of tts.stream(text)) {
    first = performance.now() - start;
    break;
  }
  start = performance.now();
  const { duration } = await tts.speak(text), whole = performance.now() - start;
  say({ first: first / 1000, whole: whole / 1000, speech: duration, memory_mb: process.resourceUsage().maxRSS / 1000 });
}
