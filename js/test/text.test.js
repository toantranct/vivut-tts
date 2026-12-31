/** The text part: the same token ids as the Python package, for texts of every kind, and never a crash. */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { isCommon, Pattern } from '../src/text/letters.js';
import { loadText, syllable, TextFrontend, unpack } from '../src/text/text.js';
import { Words } from '../src/text/words.js';
import { file } from './helpers.js';

const bytes = await file('../src/text.bin'), text = loadText(bytes);
const names = Object.fromEntries(Object.entries(text.vocab).map(([token, id]) => [id, token]));
const spell = (ids) => ids.map((id) => names[id] ?? '|').join(' ');

// After a change of the Python rules: python js/tools/build_text.py
for (const [kind, sentences] of Object.entries(JSON.parse(readFileSync(new URL('text.json', import.meta.url), 'utf8')))) {
  test(`the ids of Python: ${kind}`, () => {
    for (const [sentence, parts, voice] of sentences) {
      const own = text.split(sentence, { voice });
      assert.equal(own.map((p) => spell([...p.ids])).join('\n'), parts.map((p) => spell(p[3])).join('\n'), sentence);
      assert.deepEqual(own.map((p) => [p.pause, p.start, p.stop]), parts.map((p) => p.slice(0, 3)), sentence);
    }
  });
}

test('texts as they are spoken', () => {
  for (const [written, spoken] of [
    ['Giá 1.500.000đ/tháng, giảm 10%.', 'giá một triệu năm trăm nghìn đồng một tháng, giảm mười phần trăm.'],
    ['Hẹn 8h30 ngày 15/3/2025 nhé!', 'hẹn tám giờ ba mươi phút ngày mười lăm tháng ba năm hai nghìn không trăm hai mươi lăm nhé!'],
    ['Thật không?\nThật!', 'thật không?\nthật!'],
    ['Đựơc rồi, qúy khách.', 'được rồi, quý khách.'],
    ['ViVút-1.0 đọc tiếng Việt.', 'vi vút một chấm không đọc tiếng việt.'],
    ['[cười] Thôi, chờ [nghỉ 1s][vui] nhé.', 'thôi, chờ nhé.'], ['[GẤP] Cần bán nhà', 'gấp, cần bán nhà.'],
    ['<b>Xin</b> chào<br/>bạn', 'xin chào bạn.'], ['x<y và y>z', 'ích nhỏ hơn y và y lớn hơn dét.'],
    ['Chuyến VN215 và VJ-123.', 'chuyến vê en hai trăm mười lăm và vê giây một trăm hai mươi ba.'], ['Tại VN 215 người được cứu.', 'tại việt nam hai trăm mười lăm người được cứu.'],
    ['Máy bay VN-A899, ghế 27H.', 'máy bay vê en a tám trăm chín mươi chín, ghế hai mươi bảy hát.'], ['Phòng HR gọi em lên.', 'phòng hát a gọi em lên.'],
    ['Đóng BHXH-BHYT, hệ VN-2000.', 'đóng bảo hiểm xã hội bảo hiểm y tế, hệ việt nam hai nghìn.'], // what the rules leave to the normalizer
    ['# Đầu đề\n\n- **một**\n- [hai](https://vivut.org)', 'đầu đề.\nmột.\nhai.'],
    ['- Cam', 'cam.'], ['… Lan', 'lan.'], [', house', 'house.'], ['Is it 5?', 'is it five?'], // no word more than there is
    ['', ''], ['😊', ''], ['...', ''],
  ]) assert.equal(text.normalize(written), spoken);
});

test('patterns mean the same in their short form, for every character that has one', () => {
  const kinds = ['\\p{L}', '\\p{M}', '\\p{N}', '\\p{Nd}', '\ue000', '\ue002'].map((name) => new Pattern(`^[${name}]$`, name.startsWith('\\') ? 'u' : ''));
  let common = 0;
  for (let i = 0; i < 0x10000; i++) {
    const c = String.fromCharCode(i);
    if (!isCommon(c)) continue;
    common++;
    for (const kind of kinds) assert.equal(kind.for(c, true).test(c), kind.for(c, false).test(c), `${i.toString(16)} ${kind.source}`);
  }
  assert.ok(common > 3000 && [...'aAđĐếỲ5²…–“₫→'].every(isCommon) && ![...'神ſβ𝐀😊'].some(isCommon));
  assert.throws(() => new Pattern('\\p{L}+', 'u'), /Write \[\.\.\.\] around/);
});

test('a word is found in the table, and nothing that is not there', () => {
  const data = unpack(bytes), words = new Words(data), all = [];
  for (const block of new TextDecoder().decode(data.words).split('\n\n')) {
    block.slice(1).split('\n').forEach((line, i) => all.push(i ? all.at(-1).slice(0, line.charCodeAt(0) - 48) + line.slice(1) : line));
  }
  const known = new Set(all);
  assert.equal(all.length, data.kinds.length);
  all.forEach((word, i) => {
    assert.equal(words.find(word)?.[0], data.kinds[i], word);
    for (const other of [`${word}a`, word.slice(0, -1), word.slice(1), `${word.slice(0, -1)}ỹ`]) assert.equal(words.find(other) !== undefined, known.has(other), other);
  });
});

test('the tokens of a syllable', () => {
  assert.deepEqual(syllable('toàn'), ['t̪', 'w', '<huyen>', 'aː', '-n']);
  assert.deepEqual(syllable('nghiêng'), ['ŋ', '<ngang>', 'iɛ', '-ŋ']);
  assert.deepEqual(syllable('quốc'), ['k', '<sac_nhap>', 'uə', '-c']);
  assert.deepEqual(syllable('hoá'), syllable('hóa'));
  for (const word of ['', 'x', 'toaàn', 'được1', 'chat', 'ﬁ']) assert.equal(syllable(word), null);
});

test('names that nobody has written into a list still sound', () => {
  for (const word of ['Zyphronix', 'Quorvex', 'Blimpton', 'Wrexler']) {
    const ids = text.ids(`Mình tên là ${word}.`), vowels = spell(ids).match(/[ˈˌ] \S/g);
    assert.ok(vowels, `${word}: ${spell(ids)}`);
  }
});

test('a word without a vowel is spelled', () => {
  const sound = (word) => spell(text.ids(`Mở ${word} nhé.`)).split('   ')[1];
  assert.equal(sound('zqx'), 'z ˌ i k j ˌ u ˈ ɛ k s');
  assert.equal(sound('gfrmk'), 'ʤ ˌ i ˌ ɛ f ˈ ɑ ɹ ɹ ˌ ɛ m k ˈ A');
});

test('a Vietnamese word keeps its sound next to a foreign one', () => {
  const sound = (sentence, word) => spell(text.ids(sentence)).split(' ').slice(...word).join(' ');
  assert.equal(sound('Do Google làm.', [1, 4]), 'z <ngang> ɔ');
  assert.equal(sound('Do Lan làm.', [1, 4]), 'z <ngang> ɔ');
});

test('loans and spelled letters sound as Vietnamese people say them, but not in an English sentence', () => {
  const sound = (sentence) => spell(text.ids(sentence));
  for (const [word, like] of Object.entries({ deadline: 'đét lai', backup: 'béc ấp', font: 'phông', tour: 'tua', app: 'áp', apps: 'áp', mic: 'mích', API: 'ây pi ai', OT: 'ô ti', CEO: 'xi i ô' })) {
    assert.equal(sound(text.spell(`Còn ${word} này nữa.`)), sound(`còn ${like} này nữa.`), word);
  }
  assert.equal(sound(text.spell('Quét QR code nhé.')), sound('quét kiu a cốt nhé.'));
  for (const sentence of ['The team has a deadline and a backup.', 'Nó nói <en>I have a cat</en>.']) assert.doesNotMatch(sound(sentence).replace('n <sac> ɔ   n <sac> ɔ -j', ''), /</);
  for (const word of ['constructor', '<en>', '</en> code', '<en></en> code', 'r</en> code', '<en>app']) assert.ok(text.ids(`Còn ${word} này nữa.`).length > 8);
});

test('the English t before a vowel is the Vietnamese one, and not th', () => {
  const sound = (sentence) => spell(text.ids(sentence)), count = (sentence, id) => sound(sentence).split(' ').filter((t) => t === id).length;
  assert.match(sound('cả team đi ăn.'), /t̪ ˈ i m/);
  assert.match(sound('bay tới boston rồi.'), /s t/);
  assert.equal(count('cả team thêm người.', 't'), 1); // only that of "thêm"
  assert.equal(count('mình tên là tavixo.', 't'), 0); // a name that nobody has written into a list
});

test('pauses that the text does not show', () => {
  const sentence = 'tôi gọi cho anh ấy ba lần nhưng không ai nghe máy.';
  assert.equal(text.addPauses(sentence, 'vf_mai_anh', 0), sentence);
  assert.equal(text.addPauses(sentence, 'vf_mai_anh', 1), 'tôi gọi cho anh ấy ba lần, nhưng không ai nghe máy.');
  assert.equal(text.addPauses(sentence, 'nobody', 1), sentence);
  assert.ok(text.belongTogether('học', 'sinh') && text.belongTogether('hai', 'mươi') && !text.belongTogether('lần', 'nhưng'));
  // What is settled of an unfinished sentence does not change any more.
  const words = sentence.split(' ');
  for (let n = 1; n < words.length; n++) {
    const sure = text.addPauses(words.slice(0, n).join(' '), 'vf_mai_anh', 1, false);
    assert.ok('tôi gọi cho anh ấy ba lần, nhưng không ai nghe máy.'.startsWith(sure), sure);
  }
});

test('commas that a voice reads through', () => {
  const data = unpack(new Uint8Array(bytes)), knows = new TextFrontend({ ...data, vocab: { ...data.vocab, '‿': 104 } });
  const read = (frontend, sentence, voice, final = true) => {
    const ids = frontend.ids(sentence).slice(0, final ? undefined : -2), [out, end] = frontend.lightCommas(ids, voice, final);
    return [out.filter((id) => id === 104).length, out.filter((id) => id === text.vocab[',']).length, end === ids.length];
  };
  for (const [sentence, light, full] of [
    ['dạ, em chào anh ạ.', 1, 0], ['nhà có cam, táo, ổi, và một con mèo.', 3, 0], ['tôi gọi ba lần, nhưng không ai nghe.', 0, 1],
    ['bán mười, hai mươi cái.', 0, 1], ['bán cam, hai mươi cái.', 1, 0], ['dạ.', 0, 0],
  ]) {
    assert.deepEqual(read(knows, sentence, 'vf_mai_anh'), [light, full, true], sentence);
    assert.deepEqual(read(knows, sentence, 'vm_duc_tri'), [0, light + full, true], sentence); // he pauses at every comma
    assert.deepEqual(read(text, sentence, 'vm_adam'), [0, light + full, true], sentence); // this model has no light comma
  }
  assert.deepEqual(read(knows, 'trời vẫn rất nóng, anh', 'vm_adam', false), [0, 1, false]); // "anh ạ" or "anh vẫn đi làm"
});

test('any text gives ids of the model, in time', () => {
  let seed = 20261224;
  const random = (n) => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) % n;
  const parts = ['Xin chào ', '12/5 ', '1.234,5', '%', 'km/h ', '(a', ')', '"', "'", '…', '. ', ', ', '-', '\n', '😊', '\ud83d', 'đ ', 'ẮẰ ', 'ABC', 'x²', '=', '<en>', '</en>', 'https://a.vn/b?c=1 ', 'a@b.c ', '\u0301', '你好 ', 'Ж', '\u200b', 'mask', '\ue000', '$', '|', '\\', '#', '*', '_', 'e10', '0', '-5', '+84 912 345 678 ', 'XIV ', "O'Neil "];
  const inside = new Set(Object.values(text.vocab)), run = (input) => {
    const start = performance.now(), found = text.split(input, { voice: 'vm_adam', phrasing: null });
    for (const { ids, start: from, stop } of found) {
      assert.ok([...ids].every((id) => id === 0 || inside.has(id)), JSON.stringify(input));
      assert.ok(from >= 0 && from < stop && stop <= ids.length, JSON.stringify(input));
    }
    return performance.now() - start;
  };
  for (let i = 0; i < 3000; i++) run(Array.from({ length: random(14) }, () => parts[random(parts.length)]).join(''));
  for (const piece of ['a', '1', '1.', '1,', '-', '.', '(', '"', 'ă', 'a.', '1/', 'I', 'A1', '<en>', ' ', '\n', '1-', "a'"]) {
    run(piece.repeat(3000));
    const once = Math.min(run(piece.repeat(3000)), run(piece.repeat(3000))), slow = (ms) => ms >= 12 * once + 200;
    let more = run(piece.repeat(12000));
    for (let i = 0; i < 4 && slow(more); i++) more = Math.min(more, run(piece.repeat(12000))); // something else may have been at work
    assert.ok(!slow(more), `${JSON.stringify(piece)}: ${once} ms, four times as much ${more} ms`);
  }
});
