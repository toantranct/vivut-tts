/**
 * Draws the measured pitch of the voice as brush strokes, one for every stretch of voice, for the pictures of the brand:
 *
 *     node brand/tools/melody.mjs
 *
 * writes brand/source/melody-slogan.svg and melody-name.svg. To be run again only when the voice or the slogan changes.
 * Uses the npm package in js/ and the pitch measurement of the site.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { BEFORE, Melody, STEP } from '../../web/src/js/pitch.js';

const { ViVut } = await import(new URL(JSON.parse(readFileSync(new URL('../../js/package.json', import.meta.url))).main, new URL('../../js/', import.meta.url)));
const tts = await ViVut.load();

const range = (n, f) => Array.from({ length: n }, (_, i) => f(i));
const median = (a) => [...a].sort((x, y) => x - y)[a.length >> 1];
const medians = (a, by) => a.map((_, i) => median(a.slice(Math.max(0, i - by), i + by + 1)));
/** Gauss, with the ends continued by point reflection so that they keep their slope. */
function smooth(a, sigma) {
  const by = Math.ceil(3 * sigma), n = a.length, weights = range(2 * by + 1, (k) => Math.exp(-((k - by) ** 2) / (2 * sigma ** 2)));
  const at = (i) => (i < 0 ? 2 * a[0] - a[Math.min(-i, n - 1)] : i >= n ? 2 * a[n - 1] - a[Math.max(0, 2 * n - 2 - i)] : a[i]);
  const sum = weights.reduce((x, y) => x + y);
  return a.map((_, i) => weights.reduce((x, w, k) => x + w * at(i + k - by), 0) / sum);
}

/** The stretches of voice of one word: { t, y: semitones, level }. A single value without pitch does not end a stretch. */
function stretches({ pitch, level }, start, end, quiet = 0.22) {
  const inside = pitch.map((_, i) => i).filter((i) => pitch[i] && i * STEP + BEFORE >= start && i * STEP + BEFORE < end), runs = [];
  for (const i of inside) if (runs.length && i - runs.at(-1).at(-1) <= 2) runs.at(-1).push(i); else runs.push([i]);
  return runs.map((run) => {
    const loud = quiet * Math.max(...run.map((i) => level[i]));
    while (level[run[0]] < loud) run.shift();
    while (level[run.at(-1)] < loud) run.pop();
    return run;
  }).filter((run) => run.length >= 4 && Math.max(...run.map((i) => level[i])) > 0.35 * Math.max(...inside.map((i) => level[i]))).map((run) => {
    let y = run.map((i) => 12 * Math.log2(pitch[i] / 100));
    y = medians(y.map((v, k) => v - 12 * Math.round((v - medians(y, 3)[k]) / 12)), 2); // an octave off is a mistake
    return { t: run.map((i) => i * STEP + BEFORE), y: smooth(y, Math.min(2.2, run.length / 6)), level: smooth(run.map((i) => level[i]), 2) };
  });
}

/** Outline of a stroke: thick where the voice is loud, running out at both ends. */
function brush({ t, y, level }, X, Y, thick, power = 0.5) {
  const n = 48, last = t.length - 1, top = Math.max(...level);
  const value = (a, s) => { const i = Math.min(Math.floor(s * last), last - 1), r = s * last - i; return a[i] * (1 - r) + a[i + 1] * r; };
  const line = smooth(range(n + 1, (i) => value(y, i / n)), 2.5);
  const points = line.map((v, i) => [X(value(t, i / n)), Y(v)]), up = [], down = [];
  thick = Math.min(thick, 0.42 * points.slice(1).reduce((sum, p, i) => sum + Math.hypot(p[0] - points[i][0], p[1] - points[i][1]), 0)); // short ones are thin
  points.forEach(([x, h], i) => {
    const [a, b] = [points[Math.max(0, i - 1)], points[Math.min(n, i + 1)]], long = Math.hypot(b[0] - a[0], b[1] - a[1]);
    const half = (thick / 2) * (value(level, i / n) / top) ** power * Math.sin(Math.PI * (i / n) ** 0.9) ** 0.8 || 0;
    up.push([x + (half * (b[1] - a[1])) / long, h - (half * (b[0] - a[0])) / long]);
    down.push([x - (half * (b[1] - a[1])) / long, h + (half * (b[0] - a[0])) / long]);
  });
  const all = [...up, ...down.slice(1, -1).reverse()], f = (v) => String(Math.round(v * 10) / 10);
  const middle = (p, q) => `${f((p[0] + q[0]) / 2)} ${f((p[1] + q[1]) / 2)}`;
  // Sharp at the two ends, smooth in between
  const side = (s) => s.slice(1, -1).map((p, i, m) => `Q${f(p[0])} ${f(p[1])} ${i === m.length - 1 ? `${f(s.at(-1)[0])} ${f(s.at(-1)[1])}` : middle(p, m[i + 1])}`).join('');
  return `M${f(all[0][0])} ${f(all[0][1])}${side(up)}${side([...down].reverse())}Z`;
}

async function draw(file, text, voice, { width, height, thick, shown = text, whole = false }) {
  const melody = new Melody(), words = [];
  let seconds = 0;
  for await (const samples of tts.stream(text, { voice })) {
    melody.add(samples);
    seconds += samples.length / 24000;
    words.push(...samples.words);
  }
  // `whole`: one unbroken line through all words, a hairline where a consonant is quiet
  const found = whole ? [stretches(melody, 0, seconds, 0.3)] : words.map((word, i) => stretches(melody, word.start - 0.005, words[i + 1]?.start ?? seconds));
  const all = found.flat(), heights = all.flatMap(({ y }) => y), high = Math.max(...heights), low = Math.min(...heights);
  const first = all[0].t[0], end = all.at(-1).t.at(-1);
  const X = (t) => thick / 2 + ((t - first) / (end - first)) * (width - thick), Y = (v) => thick / 2 + ((high - v) / (high - low)) * (height - thick);
  const names = whole ? [shown] : shown.split(' ');
  const groups = found.map((parts, i) => {
    const from = X(Math.min(...parts.map(({ t }) => t[0]))), to = X(Math.max(...parts.map(({ t }) => t.at(-1))));
    return `  <g data-word="${names[i]}" data-x="${((from + to) / 2).toFixed(1)}">${parts.map((p) => `<path d="${brush(p, X, Y, thick, whole ? 0.8 : 0.5)}"/>`).join('')}</g>`;
  });
  const day = new Date().toLocaleDateString('sv');
  writeFileSync(new URL(`../source/${file}`, import.meta.url), `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" fill="#d02f14">
  <!-- Pitch of the voice ${voice} saying "${text}", measured on ${day}; ${(high - low).toFixed(1)} semitones from top to bottom, ${(end - first).toFixed(2)} s -->
${groups.join('\n')}\n</svg>\n`);
  console.log(file, `${(high - low).toFixed(1)} semitones, ${(end - first).toFixed(2)} s`, found.map((p, i) => `${names[i]}:${p.length}`).join(' '));
}

await draw('melody-slogan.svg', 'Nhẹ tựa gió, nhanh như chớp, rõ từng dấu.', 'mai-anh', { width: 1000, height: 170, thick: 21 });
await draw('melody-name.svg', 'Vi vút.', 'duc-tri', { width: 220, height: 200, thick: 30, shown: 'Vi vút', whole: true });
