/** What users of the package see. */
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { createServer } from 'node:http';
import { relative } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { gzipSync } from 'node:zlib';
import * as vivut from '../src/index.js';
import { Core } from '../src/core.js';
import { unzip } from '../src/file.js';
import { SIZES } from '../src/sizes.js';
import { TextFrontend } from '../src/text/text.js';
import { data, join, same } from './helpers.js';

const { normalize, ViVut } = vivut, tts = await ViVut.load();
const TEXT = 'Xin chào! Hôm nay trời đẹp quá, mình đi chơi nhé.';
const collect = async (stream) => { const chunks = []; for await (const chunk of stream) chunks.push(chunk); return chunks; };
const never = new Promise(() => {});

test('the public names', () => {
  assert.deepEqual(Object.keys(vivut).sort(), ['Audio', 'ViVut', 'normalize']);
  const own = (c) => Object.getOwnPropertyNames(c.prototype).filter((n) => n !== 'constructor').sort();
  assert.deepEqual(own(ViVut), ['close', 'edition', 'engine', 'play', 'sampleRate', 'speak', 'stream', 'voices']);
  assert.deepEqual(own(vivut.Audio), ['duration', 'toWav']);
  const stream = tts.stream(''), fields = (x) => Object.keys(x).sort();
  assert.deepEqual([fields(stream), typeof stream.next, typeof stream.return], [['stop'], 'function', 'function']);
  assert.deepEqual(fields(new vivut.Audio(new Float32Array(0), 24000)), ['sampleRate', 'samples', 'words']);
  assert.ok(['relaxed-simd', 'simd', 'javascript'].includes(tts.engine));
  assert.equal(tts.edition, 'light');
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
  assert.throws(() => tts.stream('a', { mood: 'constructor' }), /has no mood "constructor"/);
  for (const speed of [0.4, 3, NaN, '1']) assert.throws(() => tts.stream('a', { speed }), /speed must be a number from 0.5 to 2/);
  for (const pitch of [-11, 10.5, NaN, '1']) assert.throws(() => tts.stream('a', { pitch }), /pitch must be a number of semitones from -10 to 10/);
  await assert.rejects(tts.speak(), /ViVut can read a string/);
  await assert.rejects(tts.speak(5), TypeError);
  for (const phrasing of [-0.1, 1.1, NaN, '1']) assert.throws(() => tts.stream('a', { phrasing }), /phrasing must be a number from 0 \(no added pauses\) to 1/);
  await assert.rejects(ViVut.load({ voice: 'nobody' }), /Unknown voice/);
  assert.throws(() => tts.stream('a', { rate: 1.2 }), /Unknown option "rate". There are voice, mood, speed, pitch, phrasing and signal/);
  assert.throws(() => tts.stream('a', 'adam'), /Unknown option "0".*as in \{ voice: "adam"/);
  await assert.rejects(ViVut.load({ lang: 'vi' }), /Unknown option "lang". There are voice, edition, baseUrl, worker and onProgress/);
  await assert.rejects(ViVut.load({ worker: true }), /could not start its Worker.*leave out \{ worker: true \}/);
  await assert.rejects(ViVut.load({ baseUrl: new URL('nowhere/', import.meta.url).href }), /model.bin|ENOENT/);
  await assert.rejects(normalize(5), /normalize needs a string, not number/);
  await assert.rejects(tts.play('a').finished, /play\(\) needs a browser/);
  assert.throws(() => tts.stream('a', { signal: new AbortController() }), /signal must be an AbortSignal, such as controller.signal/);
});

test('the progress of loading', async () => {
  for (const [name, size] of Object.entries(SIZES)) assert.equal(data(name).length, size, `${name}: run tools/sizes.mjs`);
  const seen = [];
  const loud = await ViVut.load({ onProgress: (p) => seen.push(p) }), before = seen.length;
  // The recordings come later. They are nobody's progress, and are heard all the same.
  assert.equal((await loud.speak('Xin chào [cười] bạn.')).samples.length, (await tts.speak('Xin chào [cười] bạn.')).samples.length);
  assert.ok((await loud.speak('Xin chào [cười] bạn.')).duration > (await loud.speak('Xin chào bạn.')).duration + 0.3);
  assert.equal(seen.length, before);
  assert.ok(seen.length >= 3 && seen.every(({ loaded, total }, i) => loaded <= total && loaded >= (seen[i - 1]?.loaded ?? 0)));
  assert.equal(seen.at(-1).loaded, seen.at(-1).total);
  const folder = fileURLToPath(new URL('../src', import.meta.url)); // of the disk, whole or from here on
  for (const baseUrl of [folder, relative(process.cwd(), folder), new URL('../src/', import.meta.url)]) assert.equal((await ViVut.load({ baseUrl })).voices.length, 4);
  globalThis.location = { href: 'http://localhost:3000/', origin: 'http://localhost:3000' }; // programs that build web sites can have one
  try {
    if (process.platform === 'win32') assert.equal((await ViVut.load({ baseUrl: folder })).voices.length, 4);
    assert.equal((await ViVut.load({ baseUrl: pathToFileURL(folder).href })).voices.length, 4);
  } finally {
    delete globalThis.location;
  }
  const size = seen.at(-1).total / 1e6; // what people are told about it
  for (const name of ['README.md', 'README.vi.md', 'package.json']) {
    const said = Number(/(\d[.,]\d) MB/.exec(readFileSync(new URL(`../${name}`, import.meta.url), 'utf8'))[1].replace(',', '.'));
    assert.ok(Math.abs(said - size) < 0.1, `${name} says ${said} MB, it is ${size.toFixed(2)} MB`);
  }
});

test('whoever hangs up does not disturb the others', async () => {
  const TEXTS = [TEXT, 'Đơn hàng 1234 sẽ được giao ngày 25/12.', 'Vì sao bầu trời màu xanh? [cười] Mình không biết.'], right = [];
  for (const [i, text] of TEXTS.entries()) right.push(await tts.speak(text, { voice: tts.voices[i].id }));
  // In the worst moment: the one has asked for his next piece, and waits until it is his turn.
  for (const before of [0, 1, 3]) {
    const one = tts.stream(TEXTS[1]), other = tts.stream(TEXTS[0], { voice: tts.voices[0].id }), chunks = [];
    for (let i = 0; i < before; i++) await one.next();
    chunks.push((await other.next()).value);
    const pending = one.next();
    await null;
    one.stop();
    assert.equal((await pending).done, true);
    assert.ok(same(join([...chunks, ...await collect(other)]), right[0].samples), `after ${before} pieces`);
  }
  // Many, at any moment: with a signal, by leaving the loop, while text is still coming.
  let seed = 3, whole = 0;
  const random = (n) => (seed = (seed * 48271) % 2147483647) % n;
  await Promise.all(Array.from({ length: 12 }, async (_, user) => {
    for (let round = 0; round < 8; round++) {
      const i = random(3), options = { voice: tts.voices[i].id }, text = random(2) ? TEXTS[i] : [TEXTS[i].slice(0, 9), TEXTS[i].slice(9)];
      if (user % 3 === 0) {
        const control = new AbortController();
        setTimeout(() => control.abort(), random(60));
        await tts.speak(text, { ...options, signal: control.signal }).catch((error) => assert.equal(error.name, 'AbortError'));
      } else if (user % 3 === 1) {
        let n = random(4);
        for await (const _ of tts.stream(text, options)) if (!n--) break;
      } else if (typeof text === 'string') {
        assert.ok(same((await tts.speak(text, options)).samples, right[i].samples));
        whole++;
      }
    }
  }));
  assert.ok(whole > 8);
});

test('the buffer of a chunk holds nothing but its samples', async () => {
  for (const { id } of tts.voices) {
    const chunks = await collect(tts.stream('Xin chào. Hôm nay [cười] trời đẹp quá! [nghỉ 300ms] Mình đi chơi nhé, các bạn ơi.', { voice: id }));
    for (const chunk of chunks) assert.equal(chunk.buffer.byteLength, chunk.byteLength);
  }
});

test('many speeches at once leave time for everything else', async () => {
  let made = 0, most = 0, over = false; // chunks between two turns of the program
  (async () => { while (!over) { made = 0; await new Promise((resolve) => setImmediate(resolve)); most = Math.max(most, made); } })();
  await Promise.all(Array.from({ length: 20 }, async (_, i) => {
    for await (const _ of tts.stream(i % 2 ? TEXT : [TEXT.slice(0, 20), TEXT.slice(20)])) made++;
  }));
  over = true;
  assert.ok(most <= 2, `${most} chunks in one turn`);
});

test('the sound of speak() does not depend on when the text comes', async () => {
  async function* late() {
    const words = TEXT.split(/(?<= )/);
    for (const [i, word] of words.entries()) {
      yield word;
      await new Promise((resolve) => setTimeout(resolve, i === 5 ? 1500 : 100));
    }
  }
  const { samples, words } = await tts.speak(late()), whole = await tts.speak([TEXT]);
  assert.ok(same(samples, whole.samples));
  assert.deepEqual(words, whole.words);
});

test('a text without an end is not read long before it is spoken', async () => {
  let taken = 0, freed = false, seconds = 0;
  function* model() {
    try { for (;;) { taken += 18; yield 'Xin chào các bạn. '; } } finally { freed = true; }
  }
  for await (const chunk of tts.stream(model())) {
    seconds += chunk.length / 24000;
    if (seconds > 60) break;
  }
  assert.ok(freed && taken < 40000, `${taken} letters for ${seconds} s`);
});

test('all files tell the version of the package', () => {
  execFileSync(process.execPath, [fileURLToPath(new URL('../tools/version.mjs', import.meta.url)), 'check'], { stdio: 'pipe' });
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
  for (const name of ['LICENSE', 'NOTICE']) assert.equal(readFileSync(new URL(`../${name}`, import.meta.url), 'utf8'), readFileSync(new URL(`../../${name}`, import.meta.url), 'utf8'), `js/${name} is a copy`);
  const windows = process.platform === 'win32';
  const [{ files, unpackedSize }] = JSON.parse(execFileSync(windows ? 'npm.cmd' : 'npm', ['pack', '--dry-run', '--json', '--ignore-scripts'], { cwd: fileURLToPath(new URL('..', import.meta.url)), encoding: 'utf8', shell: windows, stdio: ['ignore', 'pipe', 'ignore'] }));
  const names = files.map(({ path }) => path);
  for (const name of ['LICENSE', 'NOTICE', 'README.md', 'README.vi.md', 'index.d.ts', 'src/index.js', 'src/worker.js', 'src/global.js', ...Object.keys(SIZES).map((file) => `src/${file}`)]) assert.ok(names.includes(name), name);
  assert.ok(!names.some((name) => /^(test|tools|bench)\/|\.map$/.test(name)), names.join(' '));
  assert.deepEqual(names.filter((name) => /^src\/pro\/.*\.bin$/.test(name)), ['src/pro/text.bin'], 'the model of ViVút Pro is fetched when somebody asks for it');
  assert.ok(unpackedSize < 2.9e6, `${unpackedSize} bytes`);
});

test('the words are those of the text: none is added, and a sign belongs to the word before it', async () => {
  for (const text of ['Ăn & uống ở Hà Nội.', 'Anh ấy làm data engineer ở Singapore 5 năm.', 'STK 19036666888 tại Techcombank.', 'Tên miền .vn mắc hơn .com nhé',
    'C2H5OH là rượu etylic.', "Cao 5'10 nhé bạn.", 'Nhấn Ctrl + Shift + T để mở.', '20% & ABC - 5 kg', 'Học, học nữa – học mãi', 'Vui quá 😊 nhé', '[GẤP] Cần bán nhà']) {
    const { words } = await tts.speak(text);
    assert.equal(words.map((w) => w.text).join(' '), text);
    words.forEach(({ start, end }, i) => assert.ok(start < end && start >= (words[i - 1]?.end ?? 0) - 1e-6, `${text}: ${JSON.stringify(words)}`));
  }
  for (const text of ['Tôi học 5 năm.', 'Kế hoạch 5 năm 2026-2030.', 'Mua 3 ba lô.', 'Ở đó 5 năm, về 5 năm.']) { // the reading of the number is also the word after it
    assert.deepEqual((await tts.speak(text)).words.map((w) => w.text), text.split(' '));
  }
  const text = 'Học, học nữa – học mãi, 16 - 18 tiếng mỗi ngày!!', { words } = await tts.speak(text);
  assert.deepEqual((await tts.speak([...text])).words, words); // also when it comes letter by letter
});

test('HTML, Markdown and formulas are not read, in a string neither', async () => {
  for (const [marked, plain] of [['Lưu ý: xem <b>trang</b> này.', 'Lưu ý: xem trang này.'], ['Đây là **chữ đậm** nhé.', 'Đây là chữ đậm nhé.'], ['Công thức $x^2$ đây.', 'công thức ích bình phương đây.']]) {
    assert.ok(same((await tts.speak(marked)).samples, (await tts.speak(plain)).samples), marked);
  }
  assert.equal((await tts.speak('Nếu x<y và y>z thì x khác z.')).words.at(-2).text, 'khác');
  assert.ok((await tts.speak('Nếu x<y và y>z thì x khác z.')).duration > (await tts.speak('Nếu xz thì x khác z.')).duration + 1); // this was no tag
});

test('the Worker names all modules that it needs, so that they come together', () => {
  const imports = (name) => [...readFileSync(new URL(`../src/${name}`, import.meta.url), 'utf8').matchAll(/^(?:import|export)\b[^;']*'(\.[^']+)';/gm)]
    .map(([, to]) => new URL(to, `file:///${name}`).pathname.slice(1));
  const named = imports('worker.js'), needed = new Set();
  const visit = (name) => imports(name).forEach((to) => !needed.has(to) && needed.add(to) && visit(to));
  visit('worker.js');
  assert.deepEqual([...needed].sort(), [...new Set(named)].sort());
  assert.ok(needed.size > 20 && needed.has('text/python.js'));
});

test('packed files are read where a Blob is no stream, as in the jsdom of many tests', async () => {
  const { Blob } = globalThis, plain = new TextEncoder().encode('Xin chào! '.repeat(1000)), packed = gzipSync(plain);
  globalThis.Blob = class {};
  try {
    assert.ok(same(await unzip(new Uint8Array(packed)), plain));
    assert.equal((await ViVut.load()).voices.length, 4);
  } finally {
    globalThis.Blob = Blob;
  }
});

test('while the model is on its way, the text part is opened and practises, and not when all is here', async () => {
  const { split } = TextFrontend.prototype, read = [], wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  TextFrontend.prototype.split = function (text, ...rest) {
    read.push(text);
    return split.call(this, text, ...rest);
  };
  try {
    await Core.load(data);
    assert.deepEqual(read, []);
    let arrive;
    const steps = [], model = new Promise((resolve) => (arrive = resolve)), core = Core.load((name) => (name === 'model.bin' ? model : data(name)), '', () => steps.push(read.length));
    for (let i = 0; i < 500 && read.length < 3; i++) await wait(10);
    assert.ok(read.length >= 3 && read.some((text) => /\d/.test(text)), read.join());
    arrive(data('model.bin'));
    assert.equal((await core).voices.length, 4);
    assert.deepEqual(steps, [0, 3, 3]); // the text, then the model and the voices: signs of life for the page
    await assert.rejects(Core.load((name) => (name === 'text.bin' ? Promise.reject(new Error('no text')) : data(name))), /no text/);
  } finally {
    TextFrontend.prototype.split = split;
  }
});
