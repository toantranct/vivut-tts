/** A text as a WAV file: node save.mjs "Xin chào!" chao.wav */
import { writeFile } from 'node:fs/promises';
import { ViVut } from 'vivut';

const [text = 'Xin chào! Đơn hàng 1234 sẽ được giao ngày 25/12.', file = 'vivut.wav'] = process.argv.slice(2);
const tts = await ViVut.load();
const audio = await tts.speak(text, { voice: 'mai-anh' });
await writeFile(file, audio.toWav('bytes'));
console.log(`${file}: ${audio.duration.toFixed(1)} s`);
