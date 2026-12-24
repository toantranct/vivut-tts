/** Speech for a text that is still being written: the text part, and that the sound is that of the whole text. */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Turn } from '../src/engine.js';
import { certain, Language, LiveSpeech } from '../src/live.js';
import { plain, Tags } from '../src/tags.js';
import { TextFrontend, unpack } from '../src/text/text.js';
import { file, join, same, say, theCore } from './helpers.js';

const core = await theCore();
const ANSWER = 'Chào bạn. Giá vàng hôm nay là 85,5 triệu đồng một lượng, tăng 2% so với ngày 25/12! Ở TP. HCM thì mình chưa rõ ' +
  '(nghe nói cũng vậy).\n\n- **Vàng nhẫn**: 84 triệu\n- Vàng miếng: 1/2 lượng cũng bán 😊\n\nBạn muốn mình xem thêm gì không?';
const LONG = 'Khi trời vừa hửng sáng, những người dân trong làng đã thức dậy, chuẩn bị đồ ăn cho gia đình rồi cùng nhau ra đồng gặt ' +
  'lúa vì năm nay thời tiết thuận lợi nên ai cũng mong có một vụ mùa bội thu, đủ để trả hết nợ, sửa lại mái nhà đã cũ, và cho ' +
  'các con được tiếp tục đi học ở trường trên huyện.';
const MOODS = '[vui] Chúc mừng bạn nhé! [cười] Mình biết là bạn làm được mà. [buồn] Tiếc là mình không tới được [thở dài] vì bận quá.';
const tags = new Tags(['binh_thuong', 'vui', 'buon'], ['cuoi', 'cuoi_nhe']);
const tidy = (text) => plain(new Tags([], []).mark(text), true);
const speech = (options = {}, language = core.language) => new LiveSpeech(new Turn(core.engine), language, core.manners.get('mai-anh'), options);
const words = unpack(await file('../src/text.bin'));
/** For a model that knows commas without a pause. */
const light = new Language(new TextFrontend({ ...words, vocab: { ...words.vocab, '‿': 104 } }));

test('Markdown, links, code, emoji and unknown tags are not read', () => {
  for (const [text, expected] of [
    ['**Phở** là _món_ `ngon` ~~lắm~~ nha~ 😊!', 'Phở là món ngon lắm nha!'],
    ['Xem [trang này](https://a.vn/b_c) hoặc https://b.vn/x.', 'Xem trang này hoặc.'],
    ['## Món\n1. Một\n2) Hai\n- [ ] ba\n1️⃣ Bốn', 'Món\n\nMột\n\nHai\n\nba\n\nBốn'],
    ['Thử:\n```python\nprint(1)\n```\nXong', 'Thử:\n\nXong'],
    ['Thử:\n```python\nprint(', 'Thử:\n\n'],
    ['| A | B |\n|---|---|\n| 1 | 2 |', ', A, B,\n\n, 1, 2,'],
    ['5 * 3 và 5*3, khoảng ~5 kg', '5 x 3 và 5 x 3, khoảng ~5 kg'],
    ['Một câu dài hơn bốn mươi chữ cái bị ngắt ở\ngiữa dòng.\nCâu nữa', 'Một câu dài hơn bốn mươi chữ cái bị ngắt ở giữa dòng.\n\nCâu nữa'],
    ['a\u0300 \u200bừ', 'à ừ'],
    ['[vui] **Chào** bạn![cười] Khoẻ[1] không [lạ]?\n- [buồn] Ừ [vu', 'Chào bạn! Khoẻ không?\n\nỪ '],
    ['snake_case và __đậm__\r\n\r\n\r\n\n  Hết', 'snake_case và đậm\n\nHết'],
  ]) assert.equal(tidy(text), expected);
});

test('how much of an unfinished text is certain', () => {
  for (const [text, sure] of [
    ['Chào bạn', 'Chào'], // "bạn" may go on
    ['Chào bạn, ', 'Chào bạn'],
    ['Giá là 25.000 đồng ', 'Giá là'],
    ['Giá là 25.000 đồng một ', 'Giá là 25.000 đồng một'],
    ['Mình ở TP. HCM nhé ', 'Mình ở'],
    ['Hãng Apple được ', 'Hãng Apple được'],
    ['Do ', ''],
    ['Do bạn ', 'Do bạn'],
    ['Tốt. Do ', 'Tốt'],
    ['Anh nói "vậy" ', 'Anh nói "vậy'],
    ['5 + 3 = 8', ''],
  ]) assert.equal(text.slice(0, certain(text)), sure);
});

test('tags belong to whole sentences', () => {
  const cut = (text) => tags.segments(tags.mark(text), '').map(({ text: t, mood, sounds }) => [t.trim(), mood, sounds]);
  assert.deepEqual(cut('[vui] Chào bạn! [cười] Khoẻ không?'), [['Chào bạn!', 'vui', []], ['Khoẻ không?', 'vui', [[0, 'cuoi']]]]);
  assert.deepEqual(cut('Hôm qua mình đi chơi [buồn] với bạn. Rồi về.'), [['Hôm qua mình đi chơi với bạn.', '', []], ['Rồi về.', 'buon', []]]);
  assert.deepEqual(cut('Ừ [cười nhẹ] thế à. [/vui] Hết.'), [['Ừ thế à.', '', [[1, 'cuoi_nhe']]], ['Hết.', 'binh_thuong', []]]);
  assert.equal(tags.spell(tags.mark('[Vui vẻ] a [lạ] b [cười](x)')), '[vui] a   b [cười](x)');
});

test('the sound does not depend on when the text comes', async () => {
  for (const [text, options] of [[ANSWER, {}], [LONG, { voice: 'duc-tri', speed: 1.25 }], [MOODS, { voice: 'kim-thanh' }], ['Vâng', { mood: 'sad' }]]) {
    const whole = await say(core, text, options, text.length);
    assert.ok(whole.length > 5000);
    for (const size of [1, 4, 30]) {
      const live = speech(); // one piece after the other, and what can be said is said
      Object.assign(live, { manner: core.manners.get(options.voice ?? 'mai-anh'), mood: options.mood ? 'buon' : '', speed: options.speed ?? 1 });
      live.tags = new Tags(['binh_thuong', ...live.manner.moods], live.manner.sounds);
      const chunks = [];
      for (let i = 0; i < text.length; i += size) chunks.push(...live.feed(text.slice(i, i + size)));
      const early = chunks.reduce((n, c) => n + c.length, 0);
      chunks.push(...live.finish());
      assert.ok(same(join(chunks), whole), `${text.slice(0, 20)} in pieces of ${size}`);
      assert.ok(early > 0.6 * whole.length || text.length < 120); // it does not just wait for the end
      assert.equal(live.heard(live.made), tidy(text));
    }
  }
});

test('a long sentence gets pauses that its text does not show, if nobody turns them off', async () => {
  const text = 'Tôi gọi cho anh ấy ba lần nhưng không ai nghe máy nên tôi nhắn tin rồi ngồi chờ đến tận khuya mà vẫn chưa thấy trả lời.';
  for (const { id } of core.voices) {
    const [usual, none, all] = [await say(core, text, { voice: id }), await say(core, text, { voice: id, phrasing: 0 }), await say(core, text, { voice: id, phrasing: 1 })];
    assert.ok(none.length < usual.length && usual.length <= all.length, `${id}: ${none.length} ${usual.length} ${all.length}`);
    assert.deepEqual(usual.words.map((w) => w.text), none.words.map((w) => w.text));
    assert.ok(same(await say(core, text, { voice: id }, 3), usual) && same(await say(core, text, { voice: id, phrasing: 0 }, 3), none));
  }
});

test('commas that a voice reads through, for a model that knows them', async () => {
  const text = 'Dạ, em nghe. Mình mua cam, táo, ổi, xoài và một ít rau, rồi về nhà nấu cơm, giặt đồ, dọn nhà.', full = await say(core, text);
  const whole = join([...speech({}, light).finish(text)]);
  assert.ok(whole.length !== full.length);
  for (const size of [1, 7]) {
    const live = speech({}, light), chunks = [];
    for (let i = 0; i < text.length; i += size) chunks.push(...live.feed(text.slice(i, i + size)));
    chunks.push(...live.finish());
    assert.ok(same(join(chunks), whole), `in pieces of ${size}`);
    assert.equal(live.heard(live.made), text);
    assert.deepEqual(chunks.flatMap((c) => c.words.map((w) => w.text)), text.split(' '));
  }
  // A pause may come at one of them, and then it is a full comma.
  const live = speech({}, light), ids = [], { give } = live;
  live.give = (all, ...rest) => (ids.push(...all), give.call(live, all, ...rest));
  assert.ok([...live.feed('Mình mua cam, táo, '), ...live.pause()].length);
  assert.equal(live.heard(live.made), 'Mình mua cam, táo,');
  assert.equal(ids.at(-1), words.vocab[',']);
});

test('what has been put aside is not missed: the sound is that of the whole text, wherever it is cut behind the voice', () => {
  const SCRAPS = ['Chào bạn', 'Hôm nay trời đẹp', 'mình đi chơi nhé', '**Phở** là món ngon', '- Một', '2. Hai', '# Đầu đề', 'giá 25.000đ', 'lúc 7h30', '[vui] Vui quá', '[cười]', '[buồn]', '[nghỉ 300ms]',
    'Xem [trang này](https://a.vn/x)', 'TS. Lan', 'v.v.', 'và', 'Do', 'I', 'x = 1', '| a | b |', '```\nmã\n```', 'https://b.vn/y.', '😊', '(nghe nói vậy)', '"Thật à"', 'một câu dài hơn bốn mươi chữ cái để có thể ngắt dòng ở giữa', '...'];
  const ENDS = [' ', ' ', '. ', '. ', '! ', '? ', ', ', '\n', '\n\n', '.\n', ' \n \n', '... ', ': '];
  let seed = 1, put = 0;
  const pick = (list) => list[(seed = (seed * 16807) % 2147483647) % list.length];
  for (let round = 0; round < 16; round++) {
    let text = Array.from({ length: 45 }, () => pick(SCRAPS) + pick(ENDS)).join('');
    // One paragraph without an end, too: without Markdown and "x = 1", which change how what stands before them in the line is read.
    if (round % 4 === 0) text = text.replace(/x = 1|\| a \| b \||https:\S+|[[\]()#*`]/g, '').split(/\s+/).join(' ');
    const whole = join([...speech().finish(text)]), live = speech({ settle: 40 }), chunks = [];
    for (let at = 0, size; at < text.length; at += size) chunks.push(...live.feed(text.slice(at, at + (size = 1 + pick([0, 2, 5, 11])))));
    chunks.push(...live.finish());
    assert.ok(same(join(chunks), whole), JSON.stringify(text));
    const letters = (said) => said.replace(/[\s\ue000-\uf8ff]+/g, ''); // tidy leaves the marks of pauses in
    assert.equal(letters(live.heard(live.made)), letters(tidy(text)), JSON.stringify(text));
    put += live.aside / text.length / 16;
  }
  assert.ok(put > 0.4, `${put} of the texts were put aside`);
});

test('the work for every piece does not grow with a text that never ends', () => {
  for (const joint of [' ', '\n\n']) {
    const live = speech();
    for (let i = 0; i < 70; i++) for (const _ of live.feed(`Đây là câu số ${i} của một bài rất dài.${joint}`));
    assert.ok(live.text.length - live.aside < 1500, `${live.text.length - live.aside} of ${live.text.length} letters are read again`);
  }
});

test('it starts after a few words', () => {
  const live = speech(), text = 'Mình nghĩ là bạn nên nghỉ ngơi một chút rồi hãy làm tiếp';
  let n = 0;
  while (![...live.feed(text[n])].length) n++;
  assert.ok(text.slice(0, n).split(' ').length <= 6, text.slice(0, n));
});

test('nothing to read is no sound', async () => {
  for (const text of ['', ' \n\n ', '😊', '...', '```js\nlet a;\n```', '[vui]']) assert.equal((await say(core, text, {}, 3)).length, 0, text);
  assert.ok((await say(core, '[cười]')).length > 3000);
});

test('every word has its place in the sound', async () => {
  for (const [text, options, size] of [[ANSWER, {}, 5], [ANSWER, { voice: 'adam', speed: 0.8 }, 1000], [MOODS, {}, 3], [LONG, {}, 0]]) {
    const audio = await say(core, text, options, size), { words } = audio;
    assert.equal(words.map((w) => w.text).join(' '), tidy(text).split(/\s+/).filter((word) => /[\p{L}\p{N}]/u.test(word)).join(' '));
    words.forEach(({ start, end }, i) => {
      assert.ok(end > start && start >= (words[i - 1]?.end ?? 0) - 1e-9 && end <= audio.length / 24000, JSON.stringify(words.slice(i - 1, i + 1)));
      const sound = audio.subarray(start * 24000, end * 24000), loud = sound.reduce((most, x) => Math.max(most, Math.abs(x)), 0);
      assert.ok(loud > 0.02, words[i].text);
    });
  }
  for (const text of ['Hôm nay trời đẹp quá, mình đi chơi nhé!', 'Mình hẹn bạn lúc 7h30', 'Giá là 25.000đ', 'Tổng cộng 3 lon bia và 2kg gạo.', 'Gặp nhau ngày 25/12 ở TP. HCM',
    'Bạn gọi cho anh Zyphronix nhé', 'Xin chào.Các bạn khoẻ không?', 'Thở ra.\\n\\nBước hai.']) {
    for (const size of [0, 1, 5, 1000]) assert.equal((await say(core, text, {}, size)).words.map((w) => w.text).join(' '), text, `in pieces of ${size}`);
  }
});

test('what has been heard', async () => {
  const { live, length } = await say(core, ANSWER, {}, 9), heard = Array.from({ length: 60 }, (_, i) => live.heard((length * i) / 59));
  assert.equal(heard[0], '');
  assert.equal(heard.at(-1), tidy(ANSWER));
  heard.forEach((text, i) => assert.ok(!i || text.startsWith(heard[i - 1])));
  const moods = await say(core, MOODS, {}, 1000);
  assert.equal(moods.live.heard(Infinity, true), MOODS);
});

test('when the text stops, a pause is made at the best place', () => {
  for (const [text, end] of [
    ['Chào bạn, hôm nay mình', 'Chào bạn,'],
    ['Hôm nay trời đẹp nên mình', 'Hôm nay trời đẹp'],
    ['Hôm nay trời đẹp như mơ', 'Hôm nay trời đẹp'],
    ['Hôm nay trời đẹp quá. Mai', 'Hôm nay trời đẹp quá.'],
    ['Hôm nay mình dùng Google. ', 'Hôm nay mình dùng Google.'],
    ['Hôm nay ', ''], // too short for a phrase
  ]) {
    const live = speech();
    assert.equal([...live.feed(text), ...live.pause()].length > 0, end !== '', text);
    assert.equal(live.heard(live.made), end);
    assert.equal([...live.pause()].length, 0); // there is nothing left to say
    const rest = ' nhé mọi người ơi, vui lắm.';
    assert.ok([...live.feed(rest), ...live.finish()].length);
    assert.equal(live.heard(live.made), tidy(text + rest));
  }
});

/** `follow` for a text that comes at given times, with a listener who hears every piece at once. */
async function listen(live, events, tell = () => {}) {
  let now = 0, end = 0, waited = 0;
  tell(() => now);
  const chunks = [], left = [...events], come = () => left.length && left[0][0] <= now;
  const get = async (seconds) => {
    if (!come()) {
      if (left[0][0] > now + seconds) {
        now += seconds + 1e-6;
        return undefined;
      }
      now = left[0][0];
    }
    let text = '';
    let empty = false;
    while (come() && left[0][1] !== null) {
      text += left[0][1];
      empty = left.shift()[1] === '';
    }
    return text || (empty ? '' : null);
  };
  for await (const audio of live.follow(get, () => live.made - Math.max(end - now, 0) * 24000, () => now)) {
    if (chunks.length) waited += Math.max(now - end, 0);
    end = Math.max(end, now) + audio.length / 24000;
    chunks.push(audio);
  }
  return { audio: join(chunks), waited };
}

test('a language model that stalls makes the voice pause, and nothing is lost or said twice', async () => {
  const words = LONG.split(' ').map((w) => `${w} `), whole = await say(core, LONG, {}, 1000);
  for (const [stall, longer] of [[0, false], [0.3, false], [2.5, true]]) {
    const live = speech(), events = words.map((w, i) => [0.01 * i + (i > 8 ? stall : 0) + (i > 20 ? stall : 0), w]);
    const { audio, waited } = await listen(live, [...events, [events.at(-1)[0], null]]);
    assert.equal(audio.length !== whole.length, longer);
    assert.equal(waited > 0, longer);
    if (!longer) assert.ok(same(audio, whole));
    assert.equal(live.heard(live.made), LONG);
    assert.equal(live.log.length, LONG.split(' ').length);
  }
});

/** What is said of a text that comes in these pieces: [when, words], as they are read. */
async function saidAt(events) {
  const live = speech(), said = [], { words: say_ } = live;
  let now = () => 0;
  live.words = function* (places, at, ended) { // the places of the words that are said now
    const before = this.spoken, all = yield* say_.call(this, places, at, ended);
    if (this.spoken > before) said.push([now(), places.filter((p) => p.spoken).slice(0, this.spoken - before).map((p) => p.ids)]);
    return all;
  };
  const { read } = live;
  live.read = function* (s, at) {
    const { words } = this;
    this.words = function* (places, from, ended) {
      return yield* words.call(this, places.map((p, i) => ({ ...p, ids: this.engine.ids.slice(places[i - 1]?.token ?? from, p.token).filter((id) => id && !core.language.marks.has(id)) })), from, ended);
    };
    try {
      return yield* read.call(this, s, at);
    } finally {
      this.words = words;
    }
  };
  await listen(live, events, (clock) => (now = clock));
  return { live, said, ids: said.flatMap(([, list]) => list.flat()) };
}
const read = (text) => core.language.split(text).flatMap((sentence) => core.language.tokens(sentence).ids.filter((id) => id && !core.language.marks.has(id)));

test('what is there is said while a language model is silent', async () => {
  for (const [text, first] of [
    ['Ok. ', 0.5], ['Đang gọi API... ', 0.5], ['Giá 25.000đ. ', 0.5], ['Xin chao cac ban, hom nay troi dep. ', 0.5], ['Kết quả là 5. ', 0.5], ['Tìm Google\n', 0.5],
    ['Dạ vâng. Theo Google. ', 0.5], ['- Vàng: 84 triệu.\n- Bạc: 2 triệu.', 0.5], ['Mình gọi API: ', 0.5], ['Tổng cộng là 250.000 đồng.', 0.5],
    // More could follow these without a space, as in "2024.5" and "Ok.vn". After another second nobody waits for it.
    ['Năm 2024.', 5.1], ['Giá 1tr', 5.1], ['**Ok.**', 1.5], ['Đang gọi API', 1.5], ['Để mình xem', 1.5],
  ]) {
    const { live, said, ids } = await saidAt([[0, text], [9, ' Rồi, xong rồi nhé.'], [9, null]]), wanted = tidy(text).split('\n\n').flatMap(read);
    assert.ok(said[0][0] < first, `${text}: ${said[0][0]}`);
    assert.deepEqual(said.filter(([when]) => when < 9).flatMap(([, list]) => list.flat()), wanted, text);
    assert.deepEqual(ids, [...wanted, ...read('Rồi, xong rồi nhé.')], text); // and not once more
    assert.equal(live.spoken, live.log.length);
  }
  const { said } = await saidAt([[0, 'Mình dùng ChatGPT'], [0.1, ''], [60, null]]); // an empty text says that no more will come for now
  assert.deepEqual([said.at(-1)[0] < 0.2, said.flatMap(([, list]) => list.flat())], [true, read('Mình dùng ChatGPT')]);
});

test('the last words of a text that falls silent follow without a hole', async () => {
  for (const text of ['Để mình tìm thử nhé', 'Mình đang tra cứu đơn hàng', 'Để mình xem lịch', 'Vâng, mình xem lại đơn hàng của bạn', 'Chờ chút nhé, để mình mở Google']) {
    for (const gap of [0, 0.015, 0.06, 0.15]) {
      const live = speech(), { waited } = await listen(live, [...text.split(/(?= )/).map((word, i) => [gap * i, word]), [30, null]]);
      assert.equal(live.heard(live.made), text);
      assert.ok(waited < 1.1, `${text}, a word every ${gap} s: ${waited} s of silence`); // 1.4 s after the last text all is said, so it depends on how much was
    }
  }
});

test('a slow language model never makes another number', async () => {
  for (const tokens of [
    ['Giá', ' 1', '.', '250', '.', '000', ' đồng', '.'], ['Hẹn', ' lúc', ' 7', ':', '30', ' nhé', '.'], ['Số', ' là', ' 3', '.', '14', ' đấy', '.'],
    ['Dùng', ' Qwen', ' 2', '.', '5', ' nhé', '.'], ['Ngày', ' 25', '/', '12', '/', '2026', ' nhé', '.'], ['Giá', ' 1', 'tr', '5', ' thôi', '.'],
    ['Hẹn', ' 7', 'h', '30', ' nhé', '.'], ['Tăng', ' 12', ',', '5', '%', ' nhé', '.'], ['**', '1', '.', '250', '**', ' đồng', '.'],
  ]) {
    for (const gap of [0.05, 0.3, 0.5, 0.8, 1.2, 2.5, 4.5]) {
      const { ids } = await saidAt([...tokens.map((token, i) => [i * gap, token]), [99, null]]), wanted = tidy(tokens.join('')).split('\n\n').flatMap(read);
      // After a long silence "Ngày" is said alone, and "25/12" has a "ngày" of its own then: a word twice, but no other number.
      assert.deepEqual(ids.slice(-wanted.length), wanted, `${tokens.join('|')} every ${gap} s`);
    }
  }
});

test('the voice pauses after every few words of a very slow text', async () => {
  const live = speech(), events = ANSWER.split(' ').map((w, i) => [0.9 * i, `${w} `]);
  const { audio } = await listen(live, [...events, [events.at(-1)[0], null]]);
  assert.equal(live.heard(live.made), tidy(ANSWER));
  assert.ok(audio.every((x) => Math.abs(x) <= 1));
});

test('pauses that the text asks for', async () => {
  for (const [tag, spelled] of [
    ['[nghỉ]', '[nghỉ 0.8s]'], ['[nghỉ 2s]', '[nghỉ 2s]'], ['[Nghỉ 300ms]', '[nghỉ 0.3s]'], ['[nghi 2 giây]', '[nghỉ 2s]'],
    ['[pause 1.5s]', '[nghỉ 1.5s]'], ['[nghỉ 1,25 s]', '[nghỉ 1.25s]'], ['[nghỉ 0s]', '[nghỉ 0s]'], ['[nghỉ 99999s]', '[nghỉ 10s]'],
    ['[nghỉ ngơi]', ' '], ['[nghỉ -1s]', '[nghỉ 1s]'], ['[nghỉ 1s', ''], ['[nghỉ 1.', ''], ['[nghỉ 1.5', ''], ['[pau', ''],
  ]) assert.equal(tags.spell(tags.mark(tag)), spelled, tag);

  const longestSilence = (audio) => {
    let last = 0, longest = 0;
    for (let at = 0; at + 240 <= audio.length; at += 240) {
      const loud = Math.sqrt(audio.subarray(at, at + 240).reduce((s, x) => s + x * x, 0) / 240) > 0.008;
      if (loud) [longest, last] = [last ? Math.max(longest, at - last) : 0, at + 240];
    }
    return longest / 24000;
  };
  for (const [text, seconds] of [
    ['Bước một hít một hơi thật sâu [nghỉ 2s] rồi thở ra thật chậm.', 2], ['Hít vào. [nghỉ 1s] Thở ra.', 1],
    ['Hít vào.[nghỉ 1s][nghỉ 1s] Thở ra.', 2], ['Hít vào.\n\n[nghỉ 3s] Thở ra.', 3],
  ]) {
    for (const { id } of core.voices) {
      const silence = longestSilence(await say(core, text, { voice: id }));
      assert.ok(Math.abs(silence - seconds) < 0.13, `${id} ${text}: ${silence}`);
    }
  }
  const text = 'Một, hai. [nghỉ 1.5s] Ba bốn năm [nghỉ 300ms] sáu bảy tám [nghỉ] chín mười.', whole = await say(core, text, {}, 1000), live = speech();
  const parts = [...text].flatMap((letter) => [...live.feed(letter)]).concat([...live.finish()]);
  assert.ok(parts.every((p) => p.length) && same(join(parts), whole));
  assert.equal(live.heard(live.made, true), text.replace('[nghỉ]', '[nghỉ 0.8s]').replace('300ms', '0.3s'));
});

test('the pitch moves by semitones, and 0 changes nothing', async () => {
  const f0 = (audio) => { // by autocorrelation, of the loudest part
    let at = 0, most = 0;
    for (let i = 0; i + 2400 < audio.length; i += 600) {
      const power = audio.subarray(i, i + 1200).reduce((s, x) => s + x * x, 0);
      if (power > most) [at, most] = [i, power];
    }
    const x = audio.subarray(at, at + 1800), r = Array.from({ length: 400 }, (_, lag) => x.subarray(0, 1400).reduce((s, v, i) => s + v * x[i + lag], 0));
    let best = 60;
    for (let lag = 60; lag < 399; lag++) if (r[lag] > 1.02 * r[best]) best = lag;
    return 24000 / best;
  };
  const text = 'Hôm nay trời đẹp quá.', usual = await say(core, text);
  assert.ok(same(await say(core, text, { pitch: 0 }), usual));
  for (const pitch of [-5, 4]) {
    const moved = await say(core, text, { pitch });
    assert.equal(moved.length, usual.length);
    assert.ok(Math.abs(12 * Math.log2(f0(moved) / f0(usual)) - pitch) < 0.5, `${12 * Math.log2(f0(moved) / f0(usual))}`);
  }
});
