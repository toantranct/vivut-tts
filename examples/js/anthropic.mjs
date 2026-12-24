/** npm install @anthropic-ai/sdk, set ANTHROPIC_API_KEY, then: node anthropic.mjs "Kể cho mình một chuyện vui ngắn" */
import { writeFile } from 'node:fs/promises';
import Anthropic from '@anthropic-ai/sdk';
import { ViVut } from 'vivut';

const tts = await ViVut.load();
const stream = new Anthropic().beta.messages.stream({
  model: 'claude-opus-5-6',
  max_tokens: 64000,
  output_config: { effort: 'low' }, // it thinks less, so the voice starts sooner
  betas: ['server-side-fallback-2026-07-01'],
  fallbacks: 'default', // another model answers if this one declines, so the voice is not silent
  system: 'Trả lời bằng tiếng Việt, ngắn gọn, như đang nói chuyện.',
  messages: [{ role: 'user', content: process.argv[2] ?? 'Kể cho mình một chuyện vui ngắn.' }],
});

const audio = await tts.speak(stream); // while it is being written: for await (const chunk of tts.stream(stream))
await writeFile('answer.wav', audio.toWav('bytes'));
console.log(audio.words.map((word) => word.text).join(' '));
