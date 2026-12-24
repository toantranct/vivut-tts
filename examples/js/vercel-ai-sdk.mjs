/** npm install ai, set AI_GATEWAY_API_KEY, then: node vercel-ai-sdk.mjs "Kể cho mình một chuyện vui ngắn" */
import { writeFile } from 'node:fs/promises';
import { streamText } from 'ai';
import { ViVut } from 'vivut';

const tts = await ViVut.load();
const result = streamText({
  model: 'anthropic/claude-haiku-5.5',
  instructions: 'Trả lời bằng tiếng Việt, ngắn gọn, như đang nói chuyện.',
  prompt: process.argv[2] ?? 'Kể cho mình một chuyện vui ngắn.',
});

// Give it the result itself and not its textStream: that one keeps quiet about errors.
const audio = await tts.speak(result); // while it is being written: for await (const chunk of tts.stream(result))
await writeFile('answer.wav', audio.toWav('bytes'));
console.log(audio.words.map((word) => word.text).join(' '));
