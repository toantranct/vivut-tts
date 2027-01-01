// node read_pro_words.mjs LIGHT.bin OWN.bin WORDS.json READINGS.json: how js/src/pro/text.js reads words. For build_pro_text.py.
import { readFileSync, writeFileSync } from 'node:fs';
import { unzip } from '../src/file.js';
import { loadProText } from '../src/pro/text.js';

const [light, own, list, out] = process.argv.slice(2);
const text = loadProText(await unzip(readFileSync(light)), await unzip(readFileSync(own)));
writeFileSync(out, JSON.stringify(JSON.parse(readFileSync(list, 'utf8')).map((word) => {
  const { vi, en, syllable } = text.sound(word);
  return [vi, en, syllable];
})));
