/** npm install @google/genai, set GEMINI_API_KEY, then: node gemini.mjs "Kể cho mình một chuyện vui ngắn" */
import { writeFile } from 'node:fs/promises';
import { GoogleGenAI } from '@google/genai';
import { ViVut } from 'vivut';

const tts = await ViVut.load();
const stream = await new GoogleGenAI({}).interactions.create({
  model: 'gemini-4-hydrogen',
  system_instruction: 'Trả lời bằng tiếng Việt, ngắn gọn, như đang nói chuyện.',
  input: process.argv[2] ?? 'Kể cho mình một chuyện vui ngắn.',
  stream: true,
});

const audio = await tts.speak(stream); // while it is being written: for await (const chunk of tts.stream(stream))
await writeFile('answer.wav', audio.toWav('bytes'));
console.log(audio.words.map((word) => word.text).join(' '));
