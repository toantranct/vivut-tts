/**
 * How much the sound of this package differs from another one: node js/tools/compare.mjs DIRECTORY [largest rms]
 *
 * The directory has model.bin and voices.bin, and for case n of cases.json the other sound as n.f32 and the
 * times of its words as n.json. compare.py makes it with the Python package.
 */
import { readFileSync } from 'node:fs';
import { Core } from '../src/core.js';
import { HOP, RATE } from '../src/engine.js';
import { spectrum } from '../src/fft.js';
import { data, difference, say } from '../test/helpers.js';

const [directory, limit = '1e-3'] = process.argv.slice(2), DB = 0.05; // of the average band
let failed = 0;

const read = (name) => readFileSync(`${directory}/${name}`);
const floats = (bytes) => new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length));

/** Energies in 40 mel bands of every frame, in dB. */
function bands(audio) {
  const mel = (hz) => Math.log10(1 + hz / 700) / Math.log10(1 + RATE / 2 / 700), out = [];
  const x = new Float64Array(512), re = new Float64Array(257), im = new Float64Array(257);
  for (let t = 0; t + 512 <= audio.length; t += HOP) {
    for (let i = 0; i < 512; i++) x[i] = audio[t + i] * (0.5 - 0.5 * Math.cos((Math.PI * i) / 256));
    spectrum(x, re, im);
    const energy = new Float64Array(41).fill(1e-4);
    re.forEach((r, k) => (energy[Math.floor(40 * mel((k * RATE) / 512))] += r * r + im[k] * im[k]));
    out.push(...energy.subarray(0, 40).map((e) => 10 * Math.log10(e)));
  }
  return out;
}

const cases = JSON.parse(readFileSync(new URL('cases.json', import.meta.url)));
for (const kind of ['relaxed', 'simd', 'plain']) { // in 32-bit numbers: with whole ones the phase drifts, which test/engine.test.js looks after
  const core = await Core.load((name) => (name === 'text.bin' || name.startsWith('sounds-') ? data(name) : read(name)), `${kind}:float`).catch(() => null);
  if (!core) {
    console.log(`${kind}: not available here`);
    continue;
  }
  for (const [n, { text, ...options }] of cases.entries()) {
    const other = floats(read(`${n}.f32`)), audio = await say(core, text, options), same = audio.length === other.length;
    let result = `${audio.length} samples and not ${other.length}`, fine = false;
    if (same) {
      const { most, rms } = difference(audio, other), a = bands(audio), b = bands(other);
      const dB = a.reduce((sum, x, i) => sum + Math.abs(x - b[i]), 0) / a.length;
      const words = JSON.parse(read(`${n}.json`)), late = audio.words.map(({ text, start, end }, i) => (words[i]?.[0] === text ? Math.max(Math.abs(start - words[i][1]), Math.abs(end - words[i][2])) : Infinity));
      const apart = words.length === late.length ? Math.max(...late) : Infinity;
      fine = rms < Number(limit) && dB < DB && apart < 0.013; // one frame
      result = `largest ${most.toFixed(4)}  rms ${rms.toExponential(1)}  ${dB.toFixed(3)} dB  words ${(1000 * apart).toFixed(1)} ms`;
    }
    if (!fine) failed++;
    console.log(`${fine ? 'ok    ' : 'FAILED'} ${kind.padEnd(7)} ${(audio.length / RATE).toFixed(1).padStart(4)} s  ${result}  ${Object.values(options).join(' ')}: ${text.slice(0, 40).replaceAll('\n', ' ')}`);
  }
}
console.log(failed ? `${failed} FAILED` : 'All fine.');
process.exitCode = failed ? 1 : 0;
