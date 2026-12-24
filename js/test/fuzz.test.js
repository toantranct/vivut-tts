/** Any text at all: sound or silence, never a crash, a hang, or a number that is none. The seed is fixed. */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { resolve } from '../src/options.js';
import { Speech } from '../src/core.js';
import { join, same, say, theCore } from './helpers.js';

const core = await theCore();
let seed = 20261224;
const random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32;
const pick = (list) => list[Math.floor(random() * list.length)];
const many = (n, f) => Array.from({ length: Math.floor(random() * n) }, f);

const WORDS = 'xin chào các bạn mình đi học Đường phở nghiêng khuỷu ngoằn ngoèo quýt giặt gì ghế nghỉ yêu oái ủa hello OpenAI TP. HCM 25/12 1.234.567,89 0912345678 8h30 100% 5kg $20 a b c z ww'.split(' ');
const BITS = [' ', '  ', '\n', '\n\n', '\t', '\r\n', ', ', '. ', '...', '?!', ' - ', '(', ')', '[', ']', '"', '“', '*', '**', '_', '`', '```\n', '# ', '- ', '1. ', '> ', '| ', '\\', '/', ':', ';', '@', '&', '<b>', '&amp;',
  '[cười]', '[nghỉ 300ms]', '[thở', '[', '](', 'https://a.vn/x?y=1#z', 'a@b.vn', '😊', '👨‍👩‍👧', '🇻🇳', '1️⃣', '\ud83d', '\udc00', '\u0000', '\u0007', '\u200b', '\ufeff', '\u202e', '\u00a0', 'e\u0302\u0301', '\u0301', '你好', 'привет', 'العربية', 'ไทย', '한국어', '𝐀𝐁', 'ﬁ', '½', '²', '∞', '\ue000', '\uf8ff'];
const chaos = () => many(24, () => (random() < 0.5 ? pick(WORDS) + pick([' ', ' ', ', ', '. ', ''])
  : random() < 0.9 ? pick(BITS) : String.fromCodePoint(Math.floor(random() * 0x110000)))).join('');

function check(audio, text) {
  let bad = 0;
  for (const x of audio) if (!(Math.abs(x) <= 1)) bad++;
  assert.equal(bad, 0, JSON.stringify(text));
  assert.ok(audio.words.every(({ text, start, end }) => typeof text === 'string' && start >= 0 && end >= start && end <= audio.length / 24000 + 1e-9), JSON.stringify(text));
}

test('texts of random pieces, whole and as they come', async () => {
  for (let i = 0; i < 150; i++) {
    const text = chaos(), options = { voice: pick(core.voices).id, speed: 0.5 + 1.5 * random(), pitch: Math.floor(21 * random()) - 10 };
    const whole = await say(core, text, options, 1e9);
    check(whole, text);
    check(await say(core, text, options), text); // Markdown is read then
    const size = 1 + Math.floor(6 * random()), pieces = await say(core, text, options, size);
    assert.ok(same(pieces, whole), `${JSON.stringify(text)} in pieces of ${size}`);
  }
});

test('texts that never end, and texts of nothing', async () => {
  const start = performance.now();
  for (const text of ['a'.repeat(1e5), 'ơ'.repeat(1e5), '9'.repeat(1e5), '.'.repeat(1e5), '!?'.repeat(5e4), ' '.repeat(1e5), '\n'.repeat(1e5), '('.repeat(1e5), '['.repeat(1e5),
    '[cười'.repeat(2e4), '\u0301'.repeat(1e5), '😊'.repeat(5e4), '\ud83d'.repeat(1e5), '- '.repeat(5e4), '> '.repeat(5e4), '*'.repeat(1e5), '_a'.repeat(5e4), `a${'_'.repeat(1e5)}a`, '`'.repeat(1e5), '```\n'.repeat(3e4),
    '1.1.'.repeat(3e4), 'www.'.repeat(3e4), '](x'.repeat(3e4), ' \n'.repeat(5e4), ',a'.repeat(5e4)]) {
    for (const live of [false, true]) {
      const speech = new Speech(core, resolve(core.voices, {}), live ? null : text), began = performance.now();
      if (live) {
        speech.push(text);
        speech.close();
      }
      let made = 0; // 5 s of sound are enough to see that it goes on
      for await (const chunk of speech.pieces()) {
        assert.ok(chunk.every((x) => Math.abs(x) <= 1));
        if ((made += chunk.length) > 5 * 24000) break;
      }
      assert.ok(performance.now() - began < 3000, `${JSON.stringify(text.slice(0, 8))} took ${Math.round(performance.now() - began)} ms${live ? ' as a stream' : ''}`);
    }
  }
  assert.ok(performance.now() - start < 60000);
});

test('the time grows no faster than the text', async () => {
  const sentence = 'Hôm nay trời đẹp quá, mình đi chơi với các bạn nhé. ', time = async (n) => {
    const start = performance.now(), audio = await say(core, sentence.repeat(n), { voice: 'adam' }, 40);
    return (performance.now() - start) / audio.length;
  };
  await time(5);
  const [short, long] = [await time(10), await time(80)];
  assert.ok(long < 2 * short, `${short * 24} and ${long * 24} ms of work per second of speech`);
});
