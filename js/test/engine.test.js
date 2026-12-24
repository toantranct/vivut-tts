/** The engine: kernels, numbers, and the network against PyTorch (tools/make_fixture.py). */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { loadEngine, Turn } from '../src/engine.js';
import { signal, spectrum } from '../src/fft.js';
import { openFile } from '../src/file.js';
import { FFT, makeKernels } from '../src/kernels.js';
import * as simd from '../src/simd.js';
import { assembled } from '../tools/build_kernels.mjs';
import { difference, file, join, same } from './helpers.js';

const works = (kind) => makeKernels(8, kind).then(() => true, () => false);
const KINDS = ['plain', 'simd', ...(await works('relaxed') ? ['relaxed'] : [])]; // Node 20 does not know the last one

test('simd.js is what tools/build_kernels.mjs writes', () => {
  assert.deepEqual({ simd: simd.SIMD, relaxed: simd.RELAXED }, assembled);
});

test('WebAssembly does what the JavaScript does, for all kinds of sizes', async () => {
  const size = 1 << 15, plain = await makeKernels(size, 'plain');
  let seed = 1;
  const random = Float32Array.from({ length: size }, () => (seed = (seed * 16807) % 2147483647) / 2 ** 29 - 2);
  for (const kind of KINDS.slice(1)) {
    const fast = await makeKernels(size, kind), start = random.slice();
    const check = (name, ...args) => {
      for (const { F, kernels } of [plain, fast]) {
        F.set(start);
        kernels[name](...args);
      }
      for (const [from, to] of scratch) for (const { F } of [plain, fast]) F.fill(0, from, to);
      const worst = fast.F.reduce((most, x, i) => Math.max(most, Math.abs(x - plain.F[i]) / (1 + Math.abs(plain.F[i]))), 0);
      assert.ok(worst < (name === 'shape' ? 2e-4 : 1e-5), `${kind} ${name}(${args}): ${worst}`); // also where nothing should be written; `shape` multiplies by up to e^6
    };
    let scratch = []; // places in which a kernel may leave what it wants
    for (const [rows, inputs, outputs] of [[1, 1, 8], [2, 5, 3], [3, 96, 40], [4, 7, 16], [9, 40, 24], [32, 13, 257]]) {
      check('dense', 0, 264, 10000, 100, 14000, 8 * inputs, 13500, 0, rows, inputs, outputs);
      check('dense', 0, 264, 10000, 100, 14000, 8 * inputs + 16, 0, 264, rows, inputs, outputs); // adds to y
    }
    for (const n of [8, 24, 36, 38]) {
      check('norm', 0, 48, 1000, 40, 5000, 5100, 5200, 5, n);
      check('add', 0, 48, 1000, 40, 5, n);
      check('silu', 0, 48, 0, 5, n);
      check('silu', 0, 88, 40, 5, n);
      check('gelu', 0, 48, 5, n);
      check('conv', 0, 48, 1000, 40, 80, 5000, 40, 5400, 5, n);
    }
    for (const [first, last, n] of [[0, 8, 8], [3, 29, 32], [0, 1, 8], [7, 128, 128]]) check('softmax', 0, first, last, n, 1000, 2, 40);
    for (const n of [8, 24, 36, 38]) check('without', 0, 48, 1000, 40, 2000, 56, 5, n);
    for (const half of [4, 5, 12, 20]) check('remember', 0, 160, 1000, 2000, 5003, 12008, 16, 600, 4, half);
    for (const [to, from, n] of [[0, 600, 24], [8, 600, 21], [8, 40, 200]]) check('copy', to, from, n);
    start.set(FFT.tables(), 0);
    scratch = [[1680, FFT.size]];
    check('spectrum', 0, 3000, 4000, 4264);
    scratch.push([5257, 5264], [5521, 5528]); // behind the 257 bins
    check('signal', 0, 5000, 5264, 6000);
    start.fill(0, 5257, 5264).fill(0, 5521, 5528);
    check('shape', 5000, 5264, 7000, 8000, 8600, 9000, 9600, 0.9, 0.1, 0.8, 0.7);
    check('shape', 5000, 5264, 7000, 8000, 8600, 9000, 9600, 1, 0, 0, 40); // large angles
    scratch = [];
    check('lap', 3000, 4000, 5000, 6000);
    const r = 0.93, end = r ** 80, sound = (n) => 0.3 + 0.031 * n + 1e-6 * n * n, P = new Float64Array(start.buffer, 8 * 5000, 43);
    const angles = (at, far, many) => {
      for (let i = 0; i < 4; i++) {
        [P[at + i], P[at + 4 + i]] = [Math.cos(many * sound(i)), Math.sin(many * sound(i))];
        const step = many * (sound(i + 4) - sound(i));
        [P[at + 8 + i], P[at + 12 + i]] = [Math.cos(step), Math.sin(step)];
      }
      [P[far], P[far + 1]] = [Math.cos(many * 32e-6), Math.sin(many * 32e-6)];
    };
    angles(0, 32, 1);
    angles(16, 34, 80);
    P.set([r, r * r, end * r, end * r * r, 0.7, 2 * r, 1 + r * r], 36);
    scratch = [[10000, 10086]];
    check('chirp', 3000, 4000, 5000, 360);
    const { F } = plain, sum = (n) => { let x = 0; for (let k = 1; k <= 80; k++) x += r ** k * Math.cos(k * sound(n)); return 0.7 * x * F[4000 + n]; };
    for (const n of [0, 1, 77, 359]) assert.ok(Math.abs(F[3000 + n] - sum(n)) < 1e-5, `sample ${n}: ${F[3000 + n]} and not ${sum(n)}`); // all harmonics
  }
});

test('the Fourier transform and back', () => {
  const x = Float64Array.from({ length: 512 }, (_, i) => Math.sin(i * i) + 0.1), re = new Float64Array(257), im = new Float64Array(257);
  spectrum(x, re, im);
  for (const k of [0, 1, 77, 255, 256]) {
    const sum = (f) => x.reduce((s, v, n) => s + v * f((-2 * Math.PI * ((k * n) % 512)) / 512), 0);
    assert.ok(Math.abs(re[k] - sum(Math.cos)) + Math.abs(im[k] - sum(Math.sin)) < 1e-11);
  }
  const back = new Float64Array(512);
  signal(re, im, back);
  assert.ok(difference(x, back).most < 1e-14);
});

const small = async (kind) => loadEngine(await file('fixtures/small/model.bin'), kind);
const { info: { cases, vectors, colours }, tensor } = openFile(await file('fixtures/small/expected.bin'));
const voiceOf = (i) => ({ vector: Float32Array.from(vectors[i]), colour: Float32Array.from(colours[i]) });

/** The sound of a case, taken in pieces of so many frames, with the tokens coming a few at a time. */
function speak(engine, { voice, speed, parts }, frames = 1000, tokens = 1000) {
  const pieces = [], take = () => { for (let a; (a = engine.take(frames)).length;) pieces.push(a); };
  parts.forEach(({ ids, start, stop }, i) => {
    engine.begin({ ...voiceOf(voice), speed, start, goOn: i > 0 });
    engine.stop = stop;
    for (let at = 0; at < ids.length; at += tokens) {
      engine.add(ids.slice(at, at + tokens));
      take();
    }
    engine.end();
    take();
  });
  return join(pieces);
}

for (const kind of KINDS) {
  test(`the network does what PyTorch does, whatever its sizes (${kind})`, async () => {
    const engine = await small(kind);
    assert.equal(engine.kind, kind);
    for (const one of cases) {
      const audio = speak(engine, one), { data } = tensor(one.name);
      assert.equal(audio.length, data.length, one.name);
      const { most, rms } = difference(audio, data);
      assert.ok(rms < 4e-4 && most < 0.02, `${one.name}: rms ${rms}, most ${most}`);
      // The same bit for bit, however it is taken and whenever the tokens come.
      for (const [frames, tokens] of [[1, 1000], [7, 1], [33, 5]]) assert.ok(same(speak(engine, one, frames, tokens), audio), `${one.name} ${frames} ${tokens}`);
    }
  });
}

test('tokens that have not been heard can be taken back', async () => {
  const engine = await small(), { ids } = cases[0].parts[0], other = [9, 11, 30, 0];
  const whole = speak(engine, { voice: 0, speed: 1, parts: [{ ids: [...ids.slice(0, 12), ...other], start: 0, stop: 16 }] });
  engine.begin(voiceOf(0));
  engine.stop = 12;
  engine.add(ids.slice(0, 12));
  engine.add(other); // what the first 12 look ahead at
  engine.end();
  const first = engine.take(1000);
  engine.takeBack(12);
  engine.add(ids.slice(12));
  engine.stop = Infinity;
  engine.settle(12);
  assert.ok(engine.reaches(13));
  engine.takeBack(12);
  engine.add(other);
  engine.end();
  const rest = join([first, engine.take(1000)]);
  assert.ok(same(rest, whole));
});

test('several can speak with one engine at the same time', async () => {
  const engine = await small(), alone = cases.map((one) => speak(engine, { ...one, parts: one.parts.slice(0, 1) }));
  const speakers = cases.map(({ voice, speed, parts: [{ ids, stop }] }) => {
    const turn = new Turn(engine);
    turn.engine.begin({ ...voiceOf(voice), speed });
    turn.engine.stop = stop;
    turn.engine.add(ids);
    turn.engine.end();
    return { turn, pieces: [], over: false };
  });
  for (let i = 0; speakers.some((s) => !s.over); i++) {
    const s = speakers[(i * 7) % speakers.length];
    const audio = s.over ? [] : s.turn.engine.take(1 + (i % 9));
    s.over ||= !audio.length;
    s.pieces.push(audio);
  }
  speakers.forEach((s, i) => assert.ok(same(join(s.pieces), alone[i]), cases[i].name));
});

test('a file that is not a model says so', async () => {
  await assert.rejects(loadEngine(new Uint8Array(100)), /not a data file of ViVut/);
  const bytes = await file('fixtures/small/model.bin');
  await assert.rejects(loadEngine(bytes.slice(0, 5000)), /not complete/);
  const engine = await small();
  assert.throws(() => engine.begin({ vector: new Float32Array(3) }), /A voice has 68 numbers, not 3/);
});
