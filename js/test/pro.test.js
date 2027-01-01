/** ViVút Pro: its kernels, random numbers and networks against NumPy and PyTorch (tools/make_pro_fixture.py), its text against Python, and how it speaks. */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { Speech } from '../src/core.js';
import { openFile } from '../src/file.js';
import { ProCore } from '../src/pro/core.js';
import { noSimd, PRO } from '../src/pro/edition.js';
import { loadPro, Reading } from '../src/pro/engine.js';
import { findProKernels } from '../src/pro/kernels.js';
import { Luck } from '../src/pro/random.js';
import * as simd from '../src/pro/simd.js';
import { loadProText } from '../src/pro/text.js';
import { Alphabet, BOUNDARY, LONGEST, partOf, Score, spelled, toUnits, wordRows } from '../src/pro/units.js';
import { assembled } from '../tools/build_pro_kernels.mjs';
import { difference, file, join, listen, same } from './helpers.js';

const works = (kind) => findProKernels(kind).then(() => true, () => false);
const ALL = ['plain', 'simd', ...(await works('relaxed') ? ['relaxed:pairs', 'relaxed:quads'] : [])]; // Node 20 does not know the last ones
const { info: expected, tensor } = openFile(await file('fixtures/pro/expected.bin'));
const text = loadProText(await file('../src/text.bin'), await file('../src/pro/text.bin'));
let asked = []; // files
const core = await ProCore.load((name) => {
  asked.push(name);
  return readFileSync(new URL(/text\.bin$/.test(name) ? `../src/${name}` : name.replace('pro/', 'fixtures/pro/'), import.meta.url));
}, '');

/** The sound of a text: whole, or as if a language model wrote it in pieces, `size` letters each. */
async function say(words, options = {}, size = 0) {
  const speech = new Speech(core, { ...PRO.resolve(core.voices, { seed: 1, ...options }), ...(size ? { patient: true } : {}) }, size ? null : words), chunks = [];
  if (size) {
    for (let i = 0; i < words.length; i += size) speech.push(words.slice(i, i + size));
    speech.close();
  }
  for await (const chunk of speech.pieces()) chunks.push(chunk);
  return Object.assign(join(chunks), { words: chunks.flatMap((c) => c.words), chunks, live: speech.live });
}
const seconds = (n) => n / 24000, silent = (samples) => samples.every((x) => x === 0);

test('simd.js is what tools/build_pro_kernels.mjs writes', () => {
  assert.deepEqual({ simd: simd.SIMD, relaxed: simd.RELAXED }, assembled);
});

test('WebAssembly does what the JavaScript does', async () => {
  const size = 1 << 15, [plain, ...others] = await Promise.all(ALL.map(async (kind) => {
    const { quads, make } = await findProKernels(kind);
    return { kind, quads, ...await make(size) };
  }));
  let seed = 1;
  const start = Float32Array.from({ length: size }, () => (seed = (seed * 16807) % 2147483647) / 2 ** 29 - 2);
  new Int8Array(start.buffer, 4 * 14000, 4 * 6000).forEach((_, i, steps) => (steps[i] = ((i * 7919) % 255) - 127));
  for (const fast of others) {
    const check = (name, from, to, ...args) => {
      for (const { F, kernels } of [plain, fast]) {
        F.set(start);
        kernels[name](...args);
      }
      const worst = fast.F.subarray(from, to).reduce((most, x, i) => Math.max(most, Math.abs(x - plain.F[from + i]) / (1 + Math.abs(plain.F[from + i]))), 0);
      assert.ok(worst < 1e-5, `${fast.kind} ${name}(${args}): ${worst}`);
    };
    for (const [inputs, outputs] of [[1, 8], [5, 24], [96, 40], [40, 257], [300, 16]]) check('line', 0, (outputs + 7) & -8, 0, 10000, 21000, 8 * inputs, 13500, inputs, outputs);
    for (const [rows, inputs, outputs] of [[1, 8, 8], [2, 48, 24], [3, 96, 40], [4, 16, 16], [9, 40, 24], [32, 48, 136]]) {
      check('small', 0, rows * 264, 0, 264, 10000, 100, 4 * 14000, 13000, 13500, rows, inputs, outputs, 8000, 9000);
      if (!fast.quads) continue;
      new Int32Array(start.buffer, 4 * 25000, outputs).forEach((_, o, sums) => { // `tiny` takes four inputs at a time
        sums[o] = 0;
        for (let i = 0; i < inputs; i++) sums[o] += 8192 * new Int8Array(start.buffer)[4 * 14000 + (o & -8) * inputs + (i & -4) * 8 + (o & 7) * 4 + (i & 3)];
      });
      check('tiny', 0, rows * 264, 0, 264, 10000, 100, 4 * 14000, 13000, 25000, 13500, rows, inputs, outputs, 9000);
    }
  }
});

test('the random numbers of NumPy', () => {
  for (const [seeds, numbers] of expected.luck) {
    assert.deepEqual(new Luck(...seeds).next(numbers.length, []).map(Math.fround), numbers.map(Math.fround), JSON.stringify(seeds));
    const luck = new Luck(...seeds), bit = [];
    for (let i = 0; i < numbers.length; i++) luck.next(1, bit); // it does not matter how many are asked for at once
    assert.deepEqual(bit.map(Math.fround), numbers.map(Math.fround));
  }
});

test('the networks do what PyTorch does', async () => {
  const bytes = await file('fixtures/pro/model.bin');
  for (const kind of [...ALL, 'simd:float']) {
    const engine = await loadPro(bytes, kind), { reader, mouth } = engine, [least, usual] = engine.bits === 32 ? [1e-3, 1e-4] : [0.03, 3e-3]; // of 0.06
    for (const [n, c] of expected.cases.entries()) {
      const voice = engine.voices.find((v) => v.id === c.voice), units = { token: c.tok, tone: c.tone, role: c.role, first: c.start, word: c.tok.map((_, i) => i) };
      const luck = new Luck(...c.seed).next(c.tok.length * reader.noise, []), { data: pitch } = tensor(`pitch${n}`);
      reader.begin();
      reader.encode(units, (i) => c.words[i], voice.row, c.knobs);
      c.kind.forEach((k, i) => {
        const { length, points } = reader.draw(k, luck, i * reader.noise);
        assert.deepEqual([length, points.length], [c.lengths[i], c.points[i]], `${kind}, case ${n}, unit ${i}`);
        points.forEach((x, j) => assert.ok(Math.abs(x - pitch[i * expected.points + j]) < 1e-3, `${kind}, case ${n}, unit ${i}: ${x}, not ${pitch[i * expected.points + j]}`));
      });
      // The sound, in pieces of all sizes. The pitch is given in the middle of every frame, so that it is just that of PyTorch.
      const semitones = [...tensor(`semitones${n}`).data], wanted = tensor(`sound${n}`).data;
      for (const size of [1000, 7, 1]) {
        const score = Object.assign(new Score(engine.alphabet(text.vocab)), { units: { token: [] }, closed: true, at: semitones.map((_, i) => i + 0.5), points: semitones });
        c.ids.forEach((id, i) => score.say(id, c.lasts[i]));
        mouth.sing({ vector: voice.vector }, score, () => false);
        mouth.listen();
        const chunks = [];
        for (let audio; (audio = mouth.take(size)).length;) chunks.push(audio);
        const sound = join(chunks), { most, rms } = difference(sound, wanted);
        assert.equal(sound.length, wanted.length);
        assert.ok(most < least && rms < usual, `${kind}, case ${n}, ${size} frames at a time: ${most}, ${rms}`);
        assert.equal(mouth.ready, score.frames);
      }
    }
  }
});

// After a change of the Python rules: python js/tools/build_pro_text.py
for (const [kind, texts] of Object.entries(JSON.parse(readFileSync(new URL('pro.json', import.meta.url), 'utf8')))) {
  test(`the tokens of Python: ${kind}`, () => {
    const names = Object.fromEntries(Object.entries(text.vocab).map(([token, id]) => [id, token])), spell = (ids) => ids.map((id) => names[id] ?? '|').join(' ');
    for (const [written, sentences] of texts) {
      const own = text.sentences(written).map((s) => ({ said: s.text, ...text.read(s.text) }));
      assert.deepEqual(own.map(({ said, ids, words }) => [said, spell(ids), words.join(' ')]), sentences.map(([said, ids, words]) => [said, spell(ids), words]), written);
    }
  });
}

test('what is certain of a text stays as it is, whatever comes next', () => {
  for (const all of ['Chiều nay team mình có meeting về deadline của project mới, mọi người nhớ mang laptop.', 'Mr. Smith paid $25 at 5 pm, and then he went home to his family.', 'Gửi file PDF lúc 3pm cho anh nhé, em cảm ơn anh nhiều.']) {
    const read = (part) => text.sentences(part).map((s) => text.read(s.text).ids.slice(1, -2)).flat(), whole = read(all).join(' ');
    let most = 0;
    for (let n = 1; n < all.length; n++) {
      const end = text.certain(all.slice(0, n));
      assert.ok(end >= most && end <= n, `${end} of ${n}`); // it never takes anything back
      most = end;
      assert.ok(whole.startsWith(read(all.slice(0, end)).join(' ')), all.slice(0, end));
    }
    assert.ok(most > all.length / 2);
  }
});

test('from tokens to units', () => {
  const alphabet = new Alphabet(text.vocab, core.engine.info), { ids, words } = text.read('chào em, okay nhé.'), units = toUnits(ids, alphabet), names = Object.fromEntries(Object.entries(text.vocab).map(([t, id]) => [id, t]));
  const show = (i) => `${names[units.token[i]] ?? '|'}${units.tone[i]}${units.role[i]}${units.first[i]}${units.kind[i]}`;
  assert.deepEqual([words, alphabet.words(ids).length, units.word.at(-2), units.kind.filter((k) => k === BOUNDARY).length], [['chào', 'em', 'okay', 'nhé'], 4, 3, 4]);
  assert.deepEqual([units.token.length, units.token[0], units.token.at(-1), units.word[0], units.word.at(-1)], [units.kind.length, 0, 0, -1, -1]);
  assert.match(units.token.map((_, i) => show(i)).join(' '), /^\|0011 .*,0012 .* \.0012 \|0011$/);
  const open = toUnits([...ids.slice(0, -2), alphabet.space], alphabet, false);
  assert.deepEqual(open.token, units.token.slice(0, -2).concat(alphabet.space), 'more words may follow: no mark, and no silence at the end');
  assert.deepEqual(wordRows('chào', 61).every((row) => row > 0 && row < 61), true);
  assert.deepEqual(spelled(['"Chào', 'em,', 'read-only', '…']), ['chào', 'em', 'read', 'only']);
  const long = text.read('một hai ba bốn, '.repeat(60)).ids, ends = [];
  for (let first = 0; first < alphabet.words(long).length;) ends.push((first = partOf(long, alphabet, first)));
  assert.ok(ends.length > 2 && ends.slice(0, -1).every((end) => end % 4 === 0), `parts end at commas: ${ends}`);
  assert.ok(ends.every((end, i) => toUnits([0, ...long.slice(alphabet.words(long)[ends[i - 1] ?? 0][0], alphabet.words(long)[end]?.[0])], alphabet, false).token.length <= LONGEST + 2));
});

test('the voices, and what can be asked of them', () => {
  assert.deepEqual(core.voices, [['bao-trang', 'Bảo Trang', 'female', 'north'], ['tien-dat', 'Tiến Đạt', 'male', 'north'], ['kim-oanh', 'Kim Oanh', 'female', 'south'], ['gia-huy', 'Gia Huy', 'male', 'south']]
    .map(([id, name, gender, region]) => ({ id, name, gender, region, moods: ['vui', 'buon'] })));
  const of = (options) => PRO.resolve(core.voices, options);
  assert.deepEqual(of({ voice: 'Gia Huy', mood: 'happy', strength: 0.5, seed: 0 }), { voice: 'gia-huy', mood: 'vui', strength: 0.5, speed: 1, pitch: 0, phrasing: null, pace: 0, liveliness: 0, seed: 0 });
  assert.ok(Number.isInteger(of({}).seed) && of({}).seed !== of({}).seed);
  for (const [options, message] of [[{ voice: 'mai-anh' }, /Unknown voice "mai-anh". Available: bao-trang, tien-dat, kim-oanh, gia-huy/], [{ mood: 'gap' }, /has no mood "gap". Available: vui, buon/],
    [{ strength: 2 }, /strength must be a number from 0/], [{ pace: 4 }, /pace must be a number from -3 to 3/], [{ liveliness: '1' }, /liveliness must be/], [{ seed: -1 }, /seed must be a whole number/],
    [{ seed: 1.5 }, /seed must be/], [{ speed: 3 }, /speed must be/], [{ pitch: 11 }, /pitch must be/], [{ phrasing: 2 }, /phrasing must be/]]) assert.throws(() => of(options), message);
  assert.throws(() => of({ breath: true }), /Unknown option "breath". There are voice, mood, strength, speed, pitch, phrasing, pace, liveliness, seed and signal/);
  assert.equal(noSimd().code, 'NO_SIMD');
  assert.doesNotThrow(() => PRO.check({}));
});

const TEXT = 'Chiều nay team mình có meeting về deadline của project mới, mọi người nhớ mang laptop nhé! See you at 5 pm.\n\nĐoạn hai: xin cảm ơn.';

test('a seed always gives the same reading, and another one another', async () => {
  const a = await say(TEXT, { seed: 5 }), b = await say(TEXT, { seed: 5 }), c = await say(TEXT, { seed: 6 });
  assert.ok(same(a, b) && !same(a, c) && a.length > 24000);
  assert.deepEqual(a.words, b.words);
  assert.ok(a.every(Number.isFinite));
});

test('the words of the text, and where they are', async () => {
  const { words, length } = await say(TEXT);
  assert.equal(words.map((w) => w.text).join(' '), TEXT.replace(/\s+/g, ' '));
  words.forEach(({ start, end }, i) => assert.ok(start < end && start >= (words[i - 1]?.end ?? 0) - 1e-6 && end <= seconds(length), JSON.stringify(words)));
});

test('the first sound comes soon, in pieces that grow', async () => {
  const { chunks } = await say(TEXT);
  assert.deepEqual(chunks.slice(0, 5).map((c) => c.length / 300), [12, 18, 27, 40, 40]);
  assert.ok(chunks.every((c) => c.work >= 0));
});

test('several who speak at the same time do not hear of each other', async () => {
  const how = [{ seed: 1, voice: 'gia-huy' }, { seed: 2, mood: 'buon' }, { seed: 3, speed: 1.4, pitch: 3 }], alone = [];
  for (const options of how) alone.push(await say(TEXT, options));
  const speeches = how.map((options) => new Speech(core, PRO.resolve(core.voices, options), TEXT)), runs = speeches.map((s) => s.pieces()), got = how.map(() => []);
  for (let left = runs.length; left;) {
    left = 0;
    for (const [i, run] of runs.entries()) { // one piece each
      const { value, done } = await run.next();
      if (!done) left++;
      if (value) got[i].push(value);
    }
  }
  got.forEach((chunks, i) => assert.ok(same(join(chunks), alone[i]), `speech ${i}`));
});

test('speed, pitch, pace, liveliness and phrasing', async () => {
  const usual = await say(TEXT), of = async (options) => (await say(TEXT, options)).length / usual.length;
  assert.ok(Math.abs((await of({ speed: 1.25 })) - 1 / 1.25) < 0.08, `${await of({ speed: 1.25 })}`);
  assert.equal(await of({ pitch: 4 }), 1, 'only the pitch');
  assert.ok(!same(await say(TEXT, { pitch: 4 }), usual));
  assert.notEqual(await of({ pace: 2 }), 1);
  assert.notEqual(await of({ liveliness: 3 }), 1);
  assert.ok((await of({ phrasing: 0 })) <= 1);
});

test('a mood changes how something is read, and its strength how much', async () => {
  const plain = await say('Xin chào các bạn.'), happy = await say('Xin chào các bạn.', { mood: 'vui' });
  assert.ok(!same(plain, happy));
  assert.ok(same(await say('Xin chào các bạn.', { mood: 'vui', strength: 0 }), plain));
  assert.ok(same(await say('[vui] Xin chào các bạn.'), happy));
  assert.ok(same(await say('[vui] Xin chào các bạn.', { strength: 0 }), plain));
  assert.ok(!same(await say('Xin chào các bạn.', { mood: 'vui', strength: 0.5 }), happy));
  const wish = (mood, strength) => core.engine.wish(core.engine.voices[0], { mood, strength }), { knobs, faster, higher, wider, colour } = wish('buon', 1);
  assert.deepEqual([knobs, higher, wider], [[-3, -1.4286, -3, 3].map((x, i) => (i === 1 ? knobs[1] : x)), -1 + 3 * core.engine.voices[0].effect[2], 1], 'the rest is done to what was read');
  assert.ok(faster < 1 && colour.length === 6);
  assert.deepEqual(wish('', 1), { knobs: [0, 0, 0, 0], faster: 1, higher: 0, wider: 1, colour: null });
  for (const voice of core.engine.voices) { // two read faster by themselves, and what the knob has no room for is done evenly
    const hurry = { 'kim-oanh': 2.5, 'gia-huy': 1.5 }[voice.id] ?? 0, [usual, fast, slow] = [0, 3, -3].map((pace) => core.engine.wish(voice, { pace }));
    assert.deepEqual([usual.knobs[0], fast.knobs[0], slow.knobs[0], usual.faster, slow.faster], [hurry, 3, hurry - 3, 1, 1], voice.id);
    assert.equal(fast.faster > 1, hurry > 0);
  }
});

test('laughs come when a text needs them, and only then', async () => {
  asked = [];
  await say('Xin chào [vui] các bạn.', { voice: 'kim-oanh' });
  assert.deepEqual(asked, []);
  const { words } = await say('Ôi [cười] vui quá! [thở dài] Thôi, về nhé.', { voice: 'kim-oanh' });
  await say('[cười to] Lại nữa.', { voice: 'kim-oanh' });
  assert.deepEqual(asked, ['pro/sounds-kim-oanh.bin']);
  assert.equal(words.map((w) => w.text).join(' '), 'Ôi vui quá! Thôi, về nhé.');
  assert.ok(words[1].start - words[0].end > 1200 / 24000); // the shortest laugh is in between
});

test('a pause is as long as it says', async () => {
  for (const [asks, least] of [['[nghỉ 2s]', 2], ['[nghỉ 500ms]', 0.5], ['[pause 1s]', 1]]) {
    // Between sentences 0.08 s of it are the silence with which a sentence begins, and this random model hurries there.
    for (const [between, lead] of [[`Chờ một chút ${asks} rồi nói tiếp.`, 0], [`Chờ một chút. ${asks} Rồi nói tiếp.`, 0.08]]) {
      const { words } = await say(between), gap = words[3].start - words[2].end;
      assert.ok(gap >= least - lead - 0.013 && gap < least + 0.15, `${between}: ${gap}`);
    }
  }
  assert.ok(silent((await say('[nghỉ 1s] Chào.')).slice(0, 24000 - 0.1 * 24000)));
});

test('brackets that are no tags are read', async () => {
  for (const title of ['[GẤP] Cần bán nhà.', '[A] Đáp án đúng.']) assert.equal((await say(title)).words.map((w) => w.text).join(' '), title);
});

test('a text that comes in pieces is read to its end, whatever their size', async () => {
  for (const size of [1, 3, 11, 1000]) {
    const { words, length } = await say(TEXT, {}, size);
    assert.equal(words.map((w) => w.text).join(' '), TEXT.replace(/\s+/g, ' '), `${size} letters at a time`);
    assert.ok(length > 24000 && words.at(-1).end <= seconds(length));
  }
  assert.ok(same(await say(TEXT, {}, 1000), await say(TEXT)), 'all of it at once is the whole text');
});

test('the sound does not depend on the size of its pieces', async () => {
  const voice = core.engine.voices[1], { ids, words } = text.read(text.sentences('Hôm nay mình có meeting lúc 9:00 AM, nhớ đến sớm nhé!')[0].text), sounds = [];
  for (const size of [1e4, 40, 5, 1]) {
    const reading = new Reading(core.language.alphabet, voice, { wish: core.engine.wish(voice, { mood: 'vui' }), luck: new Luck(3) }), chunks = [];
    core.engine.turn = null;
    reading.know(core.engine, ids, words);
    for (let audio; (audio = core.engine.mouth.take(size)).length;) chunks.push(audio);
    sounds.push(join(chunks));
  }
  for (const sound of sounds) assert.ok(difference(sound, sounds[0]).most < 1e-3 && sound.length === sounds[0].length);
});

test('a live speech says what is certain, pauses when the text is late, and goes on', () => {
  const speech = new Speech(core, PRO.resolve(core.voices, { seed: 9 }), null), { live } = speech, sounds = [];
  const feed = (part) => { const own = [...live.feed(part)]; sounds.push(...own); return own.reduce((n, c) => n + c.length, 0); };
  assert.equal(feed('Hôm nay'), 0);
  assert.ok(feed(' trời đẹp quá nên mình muốn đi dạo với') > 0, 'two words before the end');
  const before = join(sounds);
  const paused = [...live.pause()];
  sounds.push(...paused);
  assert.ok(paused.length > 0, 'the rest of the phrase');
  assert.deepEqual([...live.pause()], []);
  feed(' các bạn ở công viên.');
  sounds.push(...live.finish());
  const all = join(sounds), { words } = Object.assign(all, { words: sounds.flatMap((c) => c.words) });
  assert.ok(same(all.slice(0, before.length), before));
  assert.equal(words.map((w) => w.text).join(' '), 'Hôm nay trời đẹp quá nên mình muốn đi dạo với các bạn ở công viên.');
  assert.equal(live.heard(all.length), 'Hôm nay trời đẹp quá nên mình muốn đi dạo với các bạn ở công viên.');
  assert.equal(live.heard(0), '');
  speech.stop();
});

/** What is said, sound by sound, of a text that comes in these pieces: [when, words]. */
async function saidOf(events, options = {}) {
  const speech = new Speech(core, PRO.resolve(core.voices, { seed: 3, ...options }), null), { live } = speech, { between, english } = core.language.alphabet, tokens = [], { say: spoken } = Score.prototype;
  Score.prototype.say = function (token, length) {
    if (!between.has(token)) tokens.push(token % english);
    return spoken.call(this, token, length);
  };
  try {
    return { live, tokens, ...await listen(live, events) };
  } finally {
    Score.prototype.say = spoken;
    speech.stop();
  }
}
const readOf = (written) => written.split('\n\n').flatMap((part) => core.language.split(part)).flatMap((s) => core.language.tokens(s).ids.filter((id) => !core.language.alphabet.between.has(id)));

test('a language model of any speed: nothing is lost or said twice', async () => {
  const written = 'Chào bạn! Mình có meeting lúc 9:30, see you at the office. Giá là 1.250.000 đồng một tháng, giảm 10% nếu đăng ký sớm.\n\nBạn cần gì nữa không?';
  for (const gap of [0.01, 0.1, 0.35, 0.9, 2]) {
    const words = written.split(/(?<= )/), { live, tokens, audio } = await saidOf([...words.map((w, i) => [gap * i, w]), [gap * words.length, null]]);
    assert.deepEqual(tokens, readOf(written), `a word every ${gap} s`);
    assert.equal(live.heard(live.made), written);
    assert.deepEqual([live.log.length, live.log.at(-1) <= audio.length], [live.spoken, true]);
  }
  for (const pieces of [['Giá', ' 1', '.', '250', '.', '000', ' đồng', '.'], ['Hẹn', ' lúc', ' 7', ':', '30', ' nhé', '.'], ['It', ' costs', ' $', '25', '.50', ' today', '.']]) {
    for (const gap of [0.05, 0.5, 1.2]) {
      const { tokens } = await saidOf([...pieces.map((piece, i) => [i * gap, piece]), [99, null]]), wanted = readOf(pieces.join(''));
      assert.deepEqual(tokens.slice(-wanted.length), wanted, `${pieces.join('|')} every ${gap} s`);
    }
  }
});

test('what is there is said while a language model is silent', async () => {
  for (const first of ['Dạ vâng.', 'Để mình xem lịch cho bạn nhé', 'Let me check that for you']) {
    const { live, tokens, waited } = await saidOf([[0, `${first} `], [9, 'Rồi, xong rồi nhé.'], [9, null]]), last = live.log[first.split(' ').length - 1];
    assert.equal(live.heard(last), first);
    assert.ok(waited > 9 - seconds(last) - 1.6, `${waited} s of silence before the rest: so all of the first part was said before that`);
    assert.deepEqual(tokens, [...readOf(first), ...readOf('Rồi, xong rồi nhé.')]);
    assert.equal(live.heard(live.made), `${first} Rồi, xong rồi nhé.`);
  }
});

test('texts of every kind, and never a crash', async () => {
  for (const odd of ['', ' ', '...', '😊', '[cười]', '[nghỉ 1s]', '[vui]', '\n\n', '?!', 'a'.repeat(700), 'không '.repeat(130), '12345678901234567890', '<b>', '[', '[ngh', 'x'.repeat(40) + '.'.repeat(400), '\ud800', 'Привет мир', '你好']) {
    for (const size of [0, 5]) assert.ok((await say(odd, {}, size)).every(Number.isFinite), JSON.stringify(odd.slice(0, 20)));
  }
});
