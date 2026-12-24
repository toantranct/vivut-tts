# ViVút in JavaScript

It runs in browsers (Chrome and Edge 93, Firefox 114, Safari 16.4 and later), Node.js 20 and later, Deno, Bun and Cloudflare Workers. No dependencies. The voices are inside the package; a page loads less than 2 MB of it.

## In a web page

Without a build step:

```html
<!doctype html>
<html lang="vi">
<meta charset="utf-8">
<title>Nghe thử</title>
<button>Nghe</button>
<script type="module">
  import { ViVut } from 'https://cdn.jsdelivr.net/npm/vivut@1.0.0/src/index.js';

  const voice = ViVut.load(); // begins to load at once
  document.querySelector('button').onclick = async () => (await voice).play('Xin chào! Hôm nay bạn thế nào?');
</script>
```

With Vite, webpack or Next.js: `npm install vivut`, then `import { ViVut } from 'vivut'`. They take the worker and the data files along. Exceptions:

- esbuild: copy `node_modules/vivut/src` to a public folder and name it: `ViVut.load({ baseUrl: '/vivut/' })`.
- Next.js built with `--webpack`, when ViVút runs on the server: `serverExternalPackages: ['vivut']` and `outputFileTracingIncludes: { '/**': ['./node_modules/vivut/src/*.bin'] }` in `next.config.mjs`.
- Nuxt, when ViVút runs in a server route: ``nitro: { externals: { traceInclude: ['model', 'voices', 'text', 'sounds-mai-anh', 'sounds-duc-tri', 'sounds-kim-thanh', 'sounds-adam'].map((name) => `node_modules/vivut/src/${name}.bin`) } }`` in `nuxt.config.ts`.
- A content security policy needs `script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; connect-src 'self'`.

```js
const tts = await ViVut.load({ voice: 'mai-anh', onProgress: ({ loaded, total }) => showProgress(loaded / total) });
const playing = tts.play('Xin chào! Hôm nay bạn thế nào?', { speed: 1.1 });
await playing.started;    // the first sound; browsers wait for a click, a touch or a key before it
playing.currentTime;      // seconds that have been heard
playing.words;            // [{ text, start, end }], in the same seconds: light up the word that is being read
playing.stop();           // silence at once
await playing.finished;   // errors arrive here
```

A new `play` ends the one before it. To read several texts one after the other, pass them in one call: ``tts.play(texts.map((text) => `${text}\n`))``.

## While an LLM is still writing

The key of the LLM stays on your server, which passes the stream on. The page gives the answer of `fetch` to `play` as it is:

```js
const playing = tts.play(fetch('/api/chat', { method: 'POST', body: question }));   // no await before play: iPhones need that
await playing.finished;
```

In Node.js, `stream` gives `Float32Array`s with 24,000 samples per second:

```js
import OpenAI from 'openai';
import { ViVut } from 'vivut';

const client = new OpenAI(), tts = await ViVut.load();
const answer = await client.chat.completions.create({ model, messages, stream: true });
for await (const chunk of tts.stream(answer, { voice: 'duc-tri' })) send(chunk);
```

It knows the streams of OpenAI, Anthropic, Gemini, the Vercel AI SDK, Ollama and LangChain, and takes any iterable of strings. Leaving the loop ends the request to the LLM.

## Files in Node.js

```js
import { writeFile } from 'node:fs/promises';
import { normalize, ViVut } from 'vivut';

const tts = await ViVut.load();
console.log(await normalize('Giá 1,5tr/tháng')); // the words that will be read
const audio = await tts.speak('Đơn hàng 1234 sẽ được giao ngày 25/12.', { voice: 'duc-tri', speed: 1.1, pitch: -1 });
await writeFile('don-hang.wav', audio.toWav('bytes'));
console.log(audio.duration, audio.words.at(-1)); // seconds, and where the last word is
```

Options of `speak`, `stream` and `play`: `voice`, `speed` (0.5 to 2), `pitch` (-10 to 10 semitones), `phrasing` (0 to 1: pauses in long sentences that the text does not show), `signal` (an `AbortSignal`). `tts.voices` lists the voices. Only WAV files; for mp3 use ffmpeg or the Python package.
