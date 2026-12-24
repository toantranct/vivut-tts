/** What users of the package see. */
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { createServer } from 'node:http';
import { relative } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import * as vivut from '../src/index.js';
import { SIZES } from '../src/sizes.js';
import { data, join, same } from './helpers.js';

const { normalize, ViVut } = vivut, tts = await ViVut.load();
const TEXT = 'Xin chào! Hôm nay trời đẹp quá, mình đi chơi nhé.';
const collect = async (stream) => { const chunks = []; for await (const chunk of stream) chunks.push(chunk); return chunks; };
const never = new Promise(() => {});

test('the public names', () => {
  assert.deepEqual(Object.keys(vivut).sort(), ['Audio', 'ViVut', 'normalize']);
  const own = (c) => Object.getOwnPropertyNames(c.prototype).filter((n) => n !== 'constructor').sort();
  assert.deepEqual(own(ViVut), ['close', 'engine', 'play', 'sampleRate', 'speak', 'stream', 'voices']);
  assert.deepEqual(own(vivut.Audio), ['duration', 'toWav']);
  const stream = tts.stream(''), fields = (x) => Object.keys(x).sort();
  assert.deepEqual([fields(stream), typeof stream.next, typeof stream.return], [['stop'], 'function', 'function']);
  assert.deepEqual(fields(new vivut.Audio(new Float32Array(0), 24000)), ['sampleRate', 'samples', 'words']);
  assert.ok(['relaxed-simd', 'simd', 'javascript'].includes(tts.engine));
});

test('the voices', () => {
  assert.deepEqual(tts.voices.map(({ id, name, gender, region }) => [id, name, gender, region]), [
    ['mai-anh', 'Mai Anh', 'female', 'north'], ['duc-tri', 'Đức Trí', 'male', 'north'],
    ['kim-thanh', 'Kim Thanh', 'female', 'south'], ['adam', 'Adam', 'male', 'south']]);
  const { moods } = tts.voices[0]; // which ones there are is up to the model
  assert.ok(moods.every((mood) => /^[a-z]+(-[a-z]+)*$/.test(mood)));
  tts.voices[0].moods.push('mine'); // a copy
  assert.deepEqual(tts.voices[0].moods, moods);
});

test('a text as one sound', async () => {
  const audio = await tts.speak(TEXT);
  assert.ok(audio instanceof vivut.Audio && audio.samples instanceof Float32Array);
  assert.equal(audio.sampleRate, 24000);
  assert.equal(audio.duration, audio.samples.length / 24000);
  assert.ok(audio.duration > 2 && audio.duration < 5);
  assert.ok(audio.samples.every((x) => Math.abs(x) <= 1));
  assert.equal(audio.words.map((w) => w.text).join(' '), TEXT);
  assert.ok(same((await tts.speak(TEXT)).samples, audio.samples)); // every time
  const other = await tts.speak(TEXT, { speed: 1.5 });
  assert.ok(Math.abs(other.duration / audio.duration - 1 / 1.5) < 0.12);
});

test('a WAV file', async () => {
  const audio = new vivut.Audio(Float32Array.of(0, 1, -1, 0.5, 2), 24000), bytes = audio.toWav(), view = new DataView(bytes.buffer);
  assert.ok(bytes instanceof Uint8Array);
  assert.equal(new TextDecoder().decode(bytes.subarray(0, 16)), `RIFF${String.fromCharCode(46, 0, 0, 0)}WAVEfmt `);
  assert.deepEqual([view.getUint32(24, true), view.getUint16(22, true), view.getUint32(40, true)], [24000, 1, 10]);
  assert.deepEqual([...new Int16Array(bytes.buffer, 44)], [0, 32767, -32767, 16384, 32767]);
  const blob = audio.toWav('blob');
  assert.deepEqual([blob.type, blob.size], ['audio/wav', 54]);
});

test('voices and moods by all their names', async () => {
  const sound = async (options) => (await tts.speak('Chào bạn.', options)).samples, one = await sound({ voice: 'kim-thanh', mood: 'an-can' });
  for (const voice of ['Kim Thanh', 'vf_kim_thanh', 'KIM-THANH', tts.voices[2]]) {
    for (const mood of ['ân cần', 'an_can', 'caring']) assert.ok(same(await sound({ voice, mood }), one));
  }
  assert.ok(!same(await sound({ voice: 'kim-thanh' }), one));
  const own = await ViVut.load({ voice: 'adam' });
  assert.ok(same((await own.speak('Chào bạn.')).samples, await sound({ voice: 'adam' })));
  assert.ok(same((await own.speak('Chào bạn.', { voice: 'mai-anh', mood: 'neutral' })).samples, await sound()));
});

test('wrong wishes fail before any sound and say what there is', async () => {
  assert.throws(() => tts.stream('a', { voice: 'nobody' }), /Unknown voice "nobody". Available: mai-anh, duc-tri, kim-thanh, adam/);
  assert.throws(() => tts.stream('a', { mood: 'angry?' }), /mai-anh has no mood "angry\?". Available: .*vui/);
  for (const speed of [0.4, 3, NaN, '1']) assert.throws(() => tts.stream('a', { speed }), /speed must be a number from 0.5 to 2/);
  for (const pitch of [-11, 10.5, NaN, '1']) assert.throws(() => tts.stream('a', { pitch }), /pitch must be a number of semitones from -10 to 10/);
  await assert.rejects(tts.speak(), /ViVut can read a string/);
  await assert.rejects(tts.speak(5), TypeError);
  for (const phrasing of [-0.1, 1.1, NaN, '1']) assert.throws(() => tts.stream('a', { phrasing }), /phrasing must be a number from 0 \(no added pauses\) to 1/);
  await assert.rejects(ViVut.load({ voice: 'nobody' }), /Unknown voice/);
  assert.throws(() => tts.stream('a', { rate: 1.2 }), /Unknown option "rate". There are voice, mood, speed, pitch, phrasing and signal/);
  assert.throws(() => tts.stream('a', 'adam'), /Unknown option "0".*as in \{ voice: "adam"/);
  await assert.rejects(ViVut.load({ lang: 'vi' }), /Unknown option "lang". There are voice, baseUrl, worker and onProgress/);
  await assert.rejects(ViVut.load({ worker: true }), /could not start its Worker.*leave out \{ worker: true \}/);
  await assert.rejects(ViVut.load({ baseUrl: new URL('nowhere/', import.meta.url).href }), /model.bin|ENOENT/);
  await assert.rejects(normalize(5), /normalize needs a string, not number/);
  await assert.rejects(tts.play('a').finished, /play\(\) needs a browser/);
  assert.throws(() => tts.stream('a', { signal: new AbortController() }), /signal must be an AbortSignal, such as controller.signal/);
});

test('the progress of loading', async () => {
  for (const [name, size] of Object.entries(SIZES)) assert.equal(data(name).length, size, `${name}: run tools/sizes.mjs`);
  const seen = [];
  await ViVut.load({ onProgress: (p) => seen.push(p) });
  assert.ok(seen.length >= 3 && seen.every(({ loaded, total }, i) => loaded <= total && loaded >= (seen[i - 1]?.loaded ?? 0)));
  assert.equal(seen.at(-1).loaded, seen.at(-1).total);
  const folder = fileURLToPath(new URL('../src', import.meta.url)); // of the disk, whole or from here on
  for (const baseUrl of [folder, relative(process.cwd(), folder), new URL('../src/', import.meta.url)]) assert.equal((await ViVut.load({ baseUrl })).voices.length, 4);
  const size = (seen.at(-1).total / 1e6).toFixed(1); // what people are told about it
  for (const [name, said] of [['README.md', size], ['README.vi.md', size.replace('.', ',')], ['package.json', size]]) {
    assert.ok(readFileSync(new URL(`../${name}`, import.meta.url), 'utf8').includes(`${said} MB`), `${name}: it is ${said} MB now`);
  }
});

test('a download that breaks off says so', async () => {
  const server = createServer((request, response) => {
    response.writeHead(200, { 'content-length': 1000 });
    response.write('x'.repeat(400), () => setTimeout(() => response.destroy(), 50));
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  try {
    await assert.rejects(ViVut.load({ baseUrl: `http://127.0.0.1:${server.address().port}/` }), /\.bin broke off after 400 bytes: .*Is the network there/);
  } finally {
    server.close();
  }
  await assert.rejects(ViVut.load({ baseUrl: 'http://127.0.0.1:9/' }), /model.bin|voices.bin|text.bin/);
});

test('a text piece by piece', async () => {
  const chunks = await collect(tts.stream(TEXT)), { samples, words } = await tts.speak(TEXT);
  assert.ok(chunks.length > 4 && chunks[0].length <= 24000 * 0.2);
  assert.ok(same(join(chunks), samples));
  assert.deepEqual(chunks.flatMap((c) => c.words), words);
  let at = 0;
  for (const chunk of chunks) { // a word comes with the piece in which it begins, or earlier
    at += chunk.length / 24000;
    const known = chunks.slice(0, chunks.indexOf(chunk) + 1).flatMap((c) => c.words).length;
    assert.ok(known >= words.filter((w) => w.start < at).length);
  }
});

test('the stream of a language model', async () => {
  async function* model() {
    for (const letter of `**${TEXT}**`) yield { choices: [{ delta: { content: letter } }] };
  }
  assert.ok(same(join(await collect(tts.stream(model()))), (await tts.speak(TEXT)).samples));
  assert.ok(same((await tts.speak(model())).samples, (await tts.speak(TEXT)).samples));
});

test('leaving the loop frees the source', async () => {
  let freed = false, read = 0;
  async function* model() {
    try {
      for (;;) {
        read++;
        yield 'xin chào các bạn, ';
        await new Promise((resolve) => setTimeout(resolve, 1));
      }
    } finally { freed = true; }
  }
  for await (const chunk of tts.stream(model())) if (chunk.length) break;
  await new Promise((resolve) => setTimeout(resolve, 20));
  const then = read;
  assert.ok(freed);
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(read, then);
});

test('stop() and signals end a stream that waits for a stalled source', async () => {
  const stalled = () => ({ [Symbol.asyncIterator]: () => ({ next: () => never }) });
  const stream = tts.stream(stalled()), next = stream.next();
  stream.stop();
  assert.deepEqual(await next, { value: undefined, done: true });
  assert.deepEqual(await stream.next(), { value: undefined, done: true });
  const abort = new AbortController(), speaking = tts.speak(stalled(), { signal: abort.signal });
  setTimeout(() => abort.abort(), 5);
  await assert.rejects(speaking, { name: 'AbortError' });
  await assert.rejects(tts.speak(TEXT, { signal: AbortSignal.abort(new Error('no more')) }), /no more/);
  await tts.speak(TEXT, { signal: new AbortController().signal });
});

test('the error of the source arrives unchanged, after what could be read', async () => {
  const broken = new Error('the model fell over');
  async function* model() {
    yield 'Xin chào các bạn, hôm nay trời đẹp quá. ';
    throw broken;
  }
  const chunks = [];
  await assert.rejects(async () => { for await (const chunk of tts.stream(model())) chunks.push(chunk); }, (error) => error === broken);
  assert.ok(join(chunks).length > 24000);
});

test('64 at the same time sound like one after the other', async () => {
  const jobs = Array.from({ length: 64 }, (_, i) => [
    `Câu số ${'ba bốn năm sáu bảy tám'.split(' ')[i % 6]} của mình đây, ${'xin chào nhé '.repeat(1 + (i % 4))}.`,
    { voice: ['mai-anh', 'duc-tri', 'kim-thanh', 'adam'][i % 4], mood: ['', 'vui', 'buon'][i % 3], speed: 1 + (i % 5) / 10 }]);
  const alone = [];
  for (const [text, options] of jobs.slice(0, 12)) alone.push((await tts.speak(text, options)).samples);
  const together = await Promise.all(jobs.map(([text, options]) => tts.speak(text, options)));
  alone.forEach((samples, i) => assert.ok(same(together[i].samples, samples), `${i}`));
  const [a, b] = [tts.stream(jobs[0][0], jobs[0][1]), tts.stream(jobs[1][0], jobs[1][1])], mixed = [[], []];
  for (let i = 0; i < 100; i++) {
    const { value } = await [a, b][i % 2].next();
    if (value) mixed[i % 2].push(value);
  }
  mixed.forEach((chunks, i) => assert.ok(same(join(chunks), alone[i])));
});

test('data files can come from elsewhere', async () => {
  const seen = [], real = globalThis.fetch;
  globalThis.fetch = async (url) => {
    seen.push(url);
    const name = url.split('/').at(-1);
    if (url.includes('broken')) return new Response('no', { status: 404, statusText: 'Not Found' });
    return new Response(data(name));
  };
  try {
    const other = await ViVut.load({ baseUrl: 'https://example.org/voice/1.0' });
    assert.deepEqual(seen.sort(), ['model.bin', 'text.bin', 'voices.bin'].map((f) => `https://example.org/voice/1.0/${f}`));
    const audio = await other.speak('[cười] Chào.');
    assert.equal(seen.at(-1), 'https://example.org/voice/1.0/sounds-mai-anh.bin');
    assert.ok(same(audio.samples, (await tts.speak('[cười] Chào.')).samples));
    await assert.rejects(ViVut.load({ baseUrl: 'https://example.org/broken/' }), /https:\/\/example.org\/broken\/\w+.bin could not be loaded: 404 Not Found/);
  } finally { globalThis.fetch = real; }
});

test('the words of a text', async () => {
  assert.equal(await normalize('Xin chào! Bạn khoẻ không?\nVâng.'), 'xin chào! bạn khoẻ không?\nvâng.');
  assert.equal(await normalize(''), '');
});

test('it can be imported where there is no window, and imports nothing from elsewhere', () => {
  const src = new URL('../src/', import.meta.url);
  for (const name of readdirSync(src).filter((f) => f.endsWith('.js'))) {
    const code = readFileSync(new URL(name, src), 'utf8');
    for (const [, from] of code.matchAll(/^(?:import|export) .*from '([^']+)'/gm)) assert.match(from, /^\.\//);
    assert.doesNotMatch(code, /console\.|\beval\(|new Function/, name);
  }
});

test('every chunk tells how much work it was, without the time that the text took', async () => {
  async function* model() {
    for (const word of 'Chào bạn, hôm nay trời đẹp quá nhỉ, mình đi chơi nhé.'.split(' ')) {
      await new Promise((resolve) => setTimeout(resolve, 60));
      yield `${word} `;
    }
  }
  const start = performance.now(), chunks = await collect(tts.stream(model())), all = performance.now() - start;
  const work = chunks.reduce((sum, chunk) => sum + chunk.work, 0);
  assert.ok(chunks.every((chunk) => chunk.work >= 0) && work > 5 && work < all - 500, `${work} of ${all} ms`);
});

test('after close() nothing is said, and whoever waits hears why', async () => {
  const own = await ViVut.load(), long = own.speak('Xin chào các bạn. '.repeat(200)), stream = own.stream('Xin chào các bạn. '.repeat(200));
  await stream.next();
  own.close();
  own.close();
  await assert.rejects(long, /ViVut was closed/);
  await assert.rejects(stream.next().then(() => stream.next()), /ViVut was closed/);
  await assert.rejects(own.speak('Xin chào'), /This ViVut was closed. ViVut.load\(\) gives you another one/);
  assert.throws(() => own.stream('Xin chào'), /This ViVut was closed/);
  assert.ok((await tts.speak('Xin chào')).duration > 0.4); // others are not touched
});

test('what is in the package', () => {
  const windows = process.platform === 'win32';
  const [{ files, unpackedSize }] = JSON.parse(execFileSync(windows ? 'npm.cmd' : 'npm', ['pack', '--dry-run', '--json', '--ignore-scripts'], { cwd: fileURLToPath(new URL('..', import.meta.url)), encoding: 'utf8', shell: windows, stdio: ['ignore', 'pipe', 'ignore'] }));
  const names = files.map(({ path }) => path);
  for (const name of ['LICENSE', 'NOTICE', 'README.md', 'README.vi.md', 'index.d.ts', 'src/index.js', 'src/worker.js', 'src/global.js', ...Object.keys(SIZES).map((file) => `src/${file}`)]) assert.ok(names.includes(name), name);
  assert.ok(!names.some((name) => /test|tools|bench|\.map$/.test(name)), names.join(' '));
  assert.ok(unpackedSize < 2.6e6, `${unpackedSize} bytes`);
});
