/**
 * Measures the melodies that the pages show before anybody has pressed a button, and writes them to
 * src/data/melodies.json: npm run melodies
 *
 * To be run again whenever the voice changes. Another place for the package: node tools/melodies.mjs PATH
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { Melody } from '../src/js/pitch.js';

const folder = resolve(process.argv[2] ?? fileURLToPath(new URL('../../js', import.meta.url)));
const { main } = JSON.parse(readFileSync(`${folder}/package.json`, 'utf8'));
const { ViVut } = await import(pathToFileURL(resolve(folder, main)));
const tts = await ViVut.load();

async function measure(text, options) {
  const melody = new Melody(), words = [];
  let seconds = 0;
  for await (const samples of tts.stream(text, options)) {
    melody.add(samples);
    seconds += samples.length / 24000;
    words.push(...(samples.words ?? []).map(({ text, start }) => ({ text, start: Number(start.toFixed(3)) })));
  }
  return { seconds: Number(seconds.toFixed(3)), words, pitch: melody.pitch.map((hz) => Math.round(hz)), level: melody.level.map((x) => Number(x.toFixed(2))) };
}

const first = /<textarea[^>]*>([^<]*)<\/textarea>/.exec(readFileSync(new URL('../src/pages/home.html', import.meta.url), 'utf8'))[1];
const tones = {};
for (const voice of ['mai-anh', 'duc-tri', 'kim-thanh', 'adam']) {
  tones[voice] = {};
  for (const word of ['ma', 'má', 'mà', 'mả', 'mã', 'mạ']) {
    const { pitch, level, seconds } = await measure(`${word}.`, { voice });
    tones[voice][word] = { seconds, pitch, level };
  }
}
const data = { first: await measure(first, { voice: 'mai-anh' }), tones };
const said = data.first.words.map(({ text }) => text).join(' ');
if (said !== first) throw new Error(`The first sentence is not spoken as it is written, nothing was changed.\n  written: ${first}\n  spoken:  ${said}`);
writeFileSync(new URL('../src/data/melodies.json', import.meta.url), `${JSON.stringify(data)}\n`);
console.log(`${first}\n${data.first.seconds} s, ${data.first.words.length} words, ${JSON.stringify(data).length} bytes`);
