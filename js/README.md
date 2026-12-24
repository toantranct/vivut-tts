# ViVút for JavaScript

ViVút turns Vietnamese text into speech in browsers, Node.js, Deno, Bun and Cloudflare Workers. The model is inside the package `vivut`.
The package has no dependencies and needs no server and no API key.

[Try it](https://vivut.org/en/) · [Documentation](https://vivut.org/en/docs/) · [Tiếng Việt](https://github.com/toantranct/vivut-tts/blob/main/js/README.vi.md)

```sh
npm install vivut
```

## Browsers

```js
import { ViVut } from 'vivut';

const tts = await ViVut.load();
button.onclick = () => tts.play('Xin chào! Hôm nay bạn thế nào?');
```

- Browsers play audio only after a click, a tap or a key press. If `play` is called before that, the audio starts with the first interaction.
- A new call of `play` stops the one before it. To read one text after the other, wait for the first: `await tts.play(text).finished`.
- ViVút computes in a Worker, so it does not block the page.

Vite, webpack and Next.js bundle the Worker and the data files automatically. With esbuild, copy the folder `node_modules/vivut/src` into your site and pass
its path: `ViVut.load({ baseUrl: '/vivut/' })`.

Without a build tool:

```html
<script src="https://cdn.jsdelivr.net/npm/vivut@1"></script>
<script>
  const voice = ViVut.load();
  document.onclick = async () => (await voice).play('Xin chào!');
</script>
```

## Node.js, Deno, Bun

```js
import { writeFile } from 'node:fs/promises';
import { ViVut } from 'vivut';

const tts = await ViVut.load();
const audio = await tts.speak('Đơn hàng 1234 sẽ được giao ngày 25/12.', { voice: 'duc-tri' });
await writeFile('don-hang.wav', audio.toWav('bytes'));
```

Create one `tts` object and share it across the whole program, also for many requests at the same time.

## Streaming from an LLM

Pass the stream of the library to `stream` or `play` as it is. ViVút creates audio while the large language model (LLM) is still answering, with the same
intonation as for a complete sentence.

```js
const stream = await openai.chat.completions.create({ model, messages, stream: true });
for await (const chunk of tts.stream(stream)) send(chunk);   // Float32Array, 24,000 samples per second
```

| Source | What to pass |
|---|---|
| OpenAI (Chat Completions, Responses), Anthropic, Gemini (Interactions, `generateContentStream`), Ollama, LangChain | The stream of the library |
| Vercel AI SDK | The result of `streamText`. Do not pass its `textStream` alone, because `textStream` does not report errors |
| Your own server | The result of `fetch`: plain text, server-sent events or JSON Lines |
| Anything else | Any iterable of strings |

```js
tts.play(await fetch('/api/chat', { method: 'POST', body: question }));
```

In a stream, ViVút skips Markdown marks, code blocks, URLs and emoji. Calling `stop()` or leaving the loop also closes the request to the LLM. If the LLM
reports an error in its stream, your program receives this error.

Complete programs for each library and two sample pages are in [examples/js](https://github.com/toantranct/vivut-tts/tree/main/examples/js).

## Parameters

For `speak`, `stream` and `play`:

| Parameter | Description |
|---|---|
| `voice` | `mai-anh` (female, North, default), `duc-tri` (male, North), `kim-thanh` (female, South), `adam` (male, South) |
| `speed` | Speed of reading, from 0.5 to 2. Default 1 |
| `pitch` | Pitch, from -10 to 10 semitones. Default 0 |
| `phrasing` | How many short pauses are added to long sentences, from 0 (off) to 1. By default, each voice uses a level of its own |
| `signal` | An `AbortSignal` to stop |
| `mood` | Mood, an experimental feature. `moods` in `tts.voices` lists them |
| `destination` | Only for `play`: an `AudioNode` that receives the audio instead of the loudspeaker |
| `onChunk` | Only for `play`: a function called with every chunk of audio before it is played |

Tags in the text: `[cười]` (laugh), `[thở dài]` (sigh), `[hắng giọng]` (clear the throat), `[hít thở]` (breathe in), and the pauses `[nghỉ 2s]`, `[nghỉ 300ms]`.

```js
const playing = tts.play(text);
await playing.started;      // playback has started
playing.currentTime;        // seconds that have been played
playing.stop();             // stop playback
await playing.finished;     // playback has ended, all errors arrive here

audio.samples;              // Float32Array from -1 to 1
audio.duration;             // duration in seconds
audio.words;                // [..., { text: 'ngày', start: 2.41, end: 2.65 }, { text: '25/12.', start: 2.66, end: 4.1 }]
Int16Array.from(audio.samples, (x) => 32767 * x);   // 16-bit PCM for telephone systems and sound cards

await normalize('Giá 1,5tr/tháng');   // the text after normalization
```

The complete list is in the [API reference](https://vivut.org/en/docs/reference/#javascript).

## Environments and configuration

| Environment | Versions |
|---|---|
| Browsers | Chrome and Edge 93, Firefox 114, Safari 16.4 or later, by the features that the code uses |
| Node.js | 20 or later |
| Tried (December 2026) | Chrome, Node.js 20, 22, 24, Deno 2.9, Bun 1.5, Cloudflare's `workerd`, Vite 5 to 8, webpack 5, Next.js 16 |
| Not tried yet | Firefox, Safari, phones |

- **Loading the model:** `load()` downloads 1.3 MB: `model.bin`, `voices.bin` and `text.bin`. `onProgress({ loaded, total })` reports the progress. The audio
  for tags such as `[cười]` takes 0.14 MB per voice and is only downloaded when the text contains a tag.
- **Speed:** creating one second of audio takes about 0.01 seconds on one fast CPU core (Intel Core i7-13700F, Node.js 22, December 2026). `npm run bench` in
  the [repository](https://github.com/toantranct/vivut-tts/tree/main/js) measures your computer.
- **Without WebAssembly SIMD:** ViVút switches to plain JavaScript, which is about nine times slower. `tts.engine` tells which one is in use.
- **Content-Security-Policy:** allow `script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; connect-src 'self'`.
- **Next.js on the server, when built with `--webpack`:** in `next.config.mjs`, set `serverExternalPackages: ['vivut']` and
  `outputFileTracingIncludes: { '/**': ['./node_modules/vivut/src/*.bin'] }`. Turbopack needs no configuration.
- **Cloudflare Workers:** import the package as usual. Loading the model takes more than the 10 ms of CPU time in the free plan.
- **iPhones in silent mode:** Safari mutes Web Audio, the API that ViVút uses to play audio. From iOS 17, a page that does not use the microphone can set
  `if (navigator.audioSession) navigator.audioSession.type = 'playback'` to play anyway. Do not set it on a page with a microphone, because the recording would stop.

## Limits and licence

ViVút reads Vietnamese only; there is no English version. English words inside a Vietnamese sentence are read approximately.

The voices are synthetic. Do not use them to impersonate people or to deceive.

Apache License 2.0, also for the data files in the package. See `NOTICE`.

OpenAI, Google Cloud and Gemini are trademarks of their respective owners. ViVút is not affiliated with these companies.
