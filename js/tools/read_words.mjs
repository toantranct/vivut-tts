// node read_words.mjs TEXT.bin WORDS.json READINGS.json: how js/src/text reads words that are not in its table. For build_text.py.
import { readFileSync, writeFileSync } from 'node:fs';
import { syllables } from '../src/text/normalizer.js';
import { syllable } from '../src/text/syllables.js';
import { unpack } from '../src/text/text.js';
import { Words } from '../src/text/words.js';

const [data, list, out] = process.argv.slice(2);
const words = new Words(unpack(readFileSync(data)));
const read = (word) => {
  const { vi, en } = words.read(word);
  return [vi, en, syllable(word) !== null, /^[a-z]+$/.test(word) && syllables(word) !== null];
};
writeFileSync(out, JSON.stringify(JSON.parse(readFileSync(list, 'utf8')).map(read)));
