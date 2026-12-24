/**
 * A voice for the answer of a language model, while it is being written. This one is only made up, so it
 * needs no key: node language-model.mjs. The other examples in this folder use real ones in the same way.
 */
import { ViVut } from 'vivut';

/** Writes a few letters every 40 ms, in the form of OpenAI and of all that are compatible with it. */
async function* answer() {
  const text = 'Chào bạn! **Hà Nội** hôm nay khoảng 18 độ, trời hanh. [nghỉ 300ms] Bạn nhớ mang theo áo khoác nhé, vì buổi tối sẽ lạnh hơn.';
  for (const content of text.match(/.{1,6}/gsu)) {
    await new Promise((resolve) => setTimeout(resolve, 40));
    yield { choices: [{ delta: { content } }] };
  }
}

const tts = await ViVut.load();
const start = performance.now();
let seconds = 0;
for await (const chunk of tts.stream(answer(), { voice: 'kim-thanh' })) {
  // Here the sound goes to where it is wanted, for example over a WebSocket:
  // socket.send(Int16Array.from(chunk, (x) => 32767 * x));
  seconds += chunk.length / tts.sampleRate;
  if (chunk.words.length) console.log(`${((performance.now() - start) / 1000).toFixed(2)} s  ${chunk.words.map((word) => word.text).join(' ')}`);
}
console.log(`${seconds.toFixed(1)} s of speech, all there after ${((performance.now() - start) / 1000).toFixed(1)} s`);
