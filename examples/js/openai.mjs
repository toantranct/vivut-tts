/** npm install openai, set OPENAI_API_KEY, then: node openai.mjs "Kể cho mình một chuyện vui ngắn" */
import { writeFile } from 'node:fs/promises';
import OpenAI from 'openai';
import { ViVut } from 'vivut';

const tts = await ViVut.load();
const stream = await new OpenAI().responses.create({
  model: 'gpt-6.2-sol',
  instructions: 'Trả lời bằng tiếng Việt, ngắn gọn, như đang nói chuyện.',
  input: process.argv[2] ?? 'Kể cho mình một chuyện vui ngắn.',
  stream: true,
});

const audio = await tts.speak(stream); // while it is being written: for await (const chunk of tts.stream(stream))
await writeFile('answer.wav', audio.toWav('bytes'));
console.log(audio.words.map((word) => word.text).join(' '));
