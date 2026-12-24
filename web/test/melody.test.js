import assert from 'node:assert/strict';
import { test } from 'node:test';
import { BEFORE, Melody, STEP } from '../src/js/pitch.js';
import { outline, strokes } from '../src/js/score.js';

const RATE = 24000;
/** A voice in its simplest form: ten harmonics, each weaker than the one before. `hertz(seconds)` is its pitch. */
function voice(hertz, seconds, loud = 0.2) {
  let phase = 0;
  return Float32Array.from({ length: Math.round(seconds * RATE) }, (_, i) => {
    phase += (2 * Math.PI * hertz(i / RATE)) / RATE;
    let sum = 0;
    for (let k = 1; k <= 10; k++) sum += Math.sin(k * phase) * 0.7 ** (k - 1);
    return loud * sum;
  });
}
function measure(samples, size = samples.length) {
  const melody = new Melody();
  for (let i = 0; i < samples.length; i += size) melody.add(samples.subarray(i, i + size));
  return melody;
}

test('the pitch of a voice is right within one per cent, from a low man to a high woman', () => {
  for (const hertz of [60, 70, 110, 180, 260, 310, 390, 440]) {
    const { pitch } = measure(voice(() => hertz, 0.5));
    assert.ok(pitch.length > 40);
    for (const found of pitch.slice(2)) assert.ok(Math.abs(found / hertz - 1) < 0.01, `${found} instead of ${hertz}`);
  }
});

test('a rising tone is followed at the right time', () => {
  const rise = (seconds) => 150 * 2 ** (seconds / 0.4), { pitch } = measure(voice(rise, 0.4));
  pitch.forEach((found, i) => assert.ok(Math.abs(12 * Math.log2(found / rise(i * STEP + BEFORE))) < 0.6, `${i}: ${found}`));
});

test('silence and noise have no pitch', () => {
  assert.ok(measure(new Float32Array(RATE / 2)).pitch.every((hz) => hz === 0));
  let seed = 1;
  const noise = Float32Array.from({ length: RATE / 2 }, () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.4);
  const { pitch } = measure(noise);
  assert.ok(pitch.filter(Boolean).length < pitch.length * 0.1);
});

test('the size of the pieces changes nothing', () => {
  const samples = voice((s) => 200 + 60 * Math.sin(9 * s), 0.6), { pitch, level } = measure(samples);
  for (const size of [1, 7, 300, 4801]) {
    const again = measure(samples, size);
    assert.deepEqual([again.pitch, again.level], [pitch, level]);
  }
});

const flat = (n, hz = 200) => Array(n).fill(hz), loud = (n) => Array(n).fill(0.5);

test('one stroke for each stretch of voice, cut where a word begins', () => {
  const pitch = [0, 0, ...flat(20), 0, 0, 0, ...flat(30), 0], found = strokes(pitch, loud(pitch.length), 0, pitch.length, [37]);
  assert.deepEqual(found.map(({ from, y }) => [from, y.length]), [[2, 20], [25, 12], [37, 18]]);
});

test('the end of a word that is still heard in the next one is no stroke of its own', () => {
  const pitch = [...flat(24), 0, 0, 0], found = strokes(pitch, loud(27), 0, 27, [20]);
  assert.deepEqual(found.map(({ y }) => y.length), [24]);
});

test('single mistakes by an octave are put right, a real octave is kept', () => {
  const [{ y }] = strokes([...flat(8), 400, 400, ...flat(8)], loud(18));
  assert.ok(Math.max(...y) - Math.min(...y) < 0.01);
  const rise = Array.from({ length: 24 }, (_, i) => 180 * 2 ** (i / 23)), [stroke] = strokes(rise, loud(24));
  assert.ok(stroke.y.at(-1) - stroke.y[0] > 9.5);
});

test('quiet ends are left out, and what is too short is no stroke', () => {
  const [{ from, y }] = strokes(flat(20), [0.02, 0.02, 0.02, ...loud(14), 0.02, 0.02, 0.02]);
  assert.deepEqual([from, y.length], [3, 14]);
  assert.deepEqual(strokes([0, 200, 200, 200, 0], loud(5)), []);
});

test('the outline of a stroke is a closed path of numbers', () => {
  const [stroke] = strokes(flat(12), loud(12)), d = outline(stroke, { x: (s) => s * 200, toY: (y) => 100 - 5 * y, thick: 12 });
  assert.match(d, /^M[-\d. ]+(Q[-\d. ]+)+Z$/);
});
