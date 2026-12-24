/** Subtitles from the words of a sound: node subtitles.mjs > vivut.vtt */
import { ViVut } from 'vivut';

const TEXT = 'Hôm nay trời đẹp quá, chúng ta cùng đi dạo nhé. Mình sẽ đón bạn lúc 7h30 ở cổng trường, đừng quên mang theo áo mưa.';
const time = (seconds) => new Date(1000 * seconds).toISOString().slice(11, 23);

const tts = await ViVut.load();
const { words } = await tts.speak(TEXT);

console.log('WEBVTT');
for (let line = [], i = 0; i < words.length; i++) {
  line.push(words[i]);
  if (line.length < 10 && !/[.!?,]$/.test(words[i].text) && i < words.length - 1) continue;
  console.log(`\n${time(line[0].start)} --> ${time(line.at(-1).end)}\n${line.map((word) => word.text).join(' ')}`);
  line = [];
}
