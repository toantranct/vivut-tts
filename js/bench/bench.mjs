/**
 * How fast is it here? node bench/bench.mjs [relaxed|simd|plain]
 *
 * Prints how long it takes until the first word can be asked for, until the first sound is there, and how
 * much work a second of speech is, on one core. Run it on an idle machine; the medians and the best times
 * are far apart otherwise.
 */
import { readFileSync } from 'node:fs';
import { cpus, loadavg } from 'node:os';

const TEXTS = [
  'Xin chào các bạn, hôm nay trời đẹp quá.',
  'Đơn hàng số 1234 trị giá 2.500.000 đồng sẽ được giao vào ngày 24/12/2026.',
  'Theo dự báo của trung tâm khí tượng, từ chiều tối nay đến hết ngày mai, khu vực đồng bằng và ven biển phía Bắc sẽ có mưa rào và dông.',
  'Bạn có biết vì sao bầu trời lại có màu xanh không?',
];
const kernels = process.argv[2] ?? '', ROUNDS = 12;
const median = (x) => [...x].sort((a, b) => a - b)[x.length >> 1], best = (x) => Math.min(...x);
const row = (name, value) => console.log(`${name.padEnd(46)}${value}`);
const file = (name) => readFileSync(new URL(`../src/${name}`, import.meta.url));

for (const name of ['model.bin', 'voices.bin', 'text.bin']) file(name); // the disk is not what we measure
const t0 = performance.now(), { ViVut } = await import('../src/index.js'), t1 = performance.now();
const tts = await ViVut.load({ kernels }), t2 = performance.now();
const { Core } = await import('../src/core.js'), core = await Core.load(file, kernels);

const first = [], work = [], words = [];
for (let i = 0; i < ROUNDS; i++) {
  let seconds = 0, spent = 0;
  for (const text of TEXTS) {
    const start = performance.now();
    let samples = 0;
    for await (const chunk of tts.stream(text)) {
      if (!samples) first.push(performance.now() - start);
      samples += chunk.length;
    }
    spent += performance.now() - start;
    seconds += samples / tts.sampleRate;
  }
  work.push(spent / seconds);
  const start = performance.now();
  for (const text of TEXTS) for (const s of core.language.text.sentences(text)) core.language.text.ids(s.text);
  words.push((performance.now() - start) / seconds);
}
row('Processor', `${cpus()[0].model.trim()}, ${process.version}, kernels "${core.engine.kind}"${loadavg()[0] ? `, load ${loadavg()[0].toFixed(1)}` : ''}`);
row('Import', `${(t1 - t0).toFixed(0)} ms`);
row('Ready after that', `${(t2 - t1).toFixed(0)} ms`);
row('First sound of the first text', `${first[0].toFixed(1)} ms`);
row('First sound later, median and best', `${median(first).toFixed(1)} and ${best(first).toFixed(1)} ms`);
row('Work per second of speech, median and best', `${median(work).toFixed(1)} and ${best(work).toFixed(1)} ms`);
row('  of that for the text', `${median(words).toFixed(1)} and ${best(words).toFixed(1)} ms`);
row('Memory of the engine', `${((4 * core.engine.F.length) / 1e6).toFixed(1)} MB`);
