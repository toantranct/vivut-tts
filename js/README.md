# ViVút for JavaScript

<p align="center"><strong>English</strong> · <a href="https://github.com/toantranct/vivut-tts/blob/main/js/README.vi.md">Tiếng Việt</a></p>

<p align="center">
  <a href="https://www.npmjs.com/package/vivut"><img src="https://img.shields.io/npm/v/vivut?label=npm&amp;color=D02F14&amp;logo=npm&amp;logoColor=white" alt="npm"></a>
  <a href="https://github.com/toantranct/vivut-tts/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-D02F14?logo=apache&amp;logoColor=white" alt="Apache 2.0 licence"></a>
</p>

<p align="center">
  <a href="https://nodejs.org/"><img src="https://img.shields.io/badge/Node.js-20%2B-141F40?logo=nodedotjs&amp;logoColor=white" alt="Node.js 20+"></a>
  <a href="https://vivut.org/en/"><img src="https://img.shields.io/badge/Browsers-WebAssembly-141F40?logo=webassembly&amp;logoColor=white" alt="Browsers: WebAssembly"></a>
  <a href="https://github.com/toantranct/vivut-tts/blob/main/js/package.json"><img src="https://img.shields.io/badge/Dependencies-0-141F40" alt="No dependencies"></a>
  <a href="https://github.com/toantranct/vivut-tts/blob/main/js/src/sizes.js"><img src="https://img.shields.io/badge/Download-1.3%20MB-141F40" alt="A page downloads 1.3 MB"></a>
</p>

ViVút turns Vietnamese text into speech in browsers, Node.js, Deno, Bun and Cloudflare Workers. The model is inside the package `vivut`.
The package has no dependencies and needs no server and no API key.

[Try it](https://vivut.org/en/) · [Documentation](https://vivut.org/en/docs/)

```sh
npm install vivut
```

## Browsers

```js
import { ViVut } from 'vivut';

const voice = ViVut.load();
button.onclick = async () => (await voice).play('Xin chào! Hôm nay bạn thế nào?');
```

- Browsers play audio only after a click, a tap or a key press. If `play` is called before that, the audio starts with the first interaction.
- A new call of `play` stops the one before it. To read several texts one after the other, pass them in one call:
  ``tts.play(texts.map((text) => `${text}\n`))``.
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

## Command line and AI assistants

```sh
npx vivut "Xin chào!"                              # play it
npx vivut "Xin chào!" -o chao.wav --voice adam     # write a WAV file
```

The command `npx -y vivut mcp` runs an MCP server for Claude Code, Codex, Cursor, VS Code and other assistants. How to install the MCP server and the skill:
[Use with AI assistants](https://vivut.org/en/docs/ai/).

## Streaming from an LLM

Pass the stream of the library to `stream` or `play` as it is. ViVút creates audio while the large language model (LLM) is still answering, with the same
intonation as for a complete sentence.

```js
const stream = await openai.chat.completions.create({ model, messages, stream: true });
for await (const chunk of tts.stream(stream)) send(chunk);   // Float32Array, 24,000 samples per second
```

| Source | What to pass |
|---|---|
| OpenAI (Chat Completions, Responses), Anthropic, Gemini (Interactions, `generateContentStream`), Ollama, LangChain, LangGraph | The stream of the library |
| Vercel AI SDK | The result of `streamText`. Do not pass its `textStream` alone, because `textStream` does not report errors |
| Your own server | The result of `fetch`: plain text, server-sent events or JSON Lines |
| Anything else | Any iterable of strings |

```js
tts.play(fetch('/api/chat', { method: 'POST', body: question }));   // no await needed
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
await playing.finished;     // true: played to the end, false: stopped before. All errors arrive here

audio.samples;              // Float32Array from -1 to 1
audio.duration;             // duration in seconds
audio.words;                // [..., { text: 'ngày', start: 2.41, end: 2.65 }, { text: '25/12.', start: 2.66, end: 4.1 }]
Int16Array.from(audio.samples, (x) => 32767 * x);   // 16-bit PCM for telephone systems and sound cards

await normalize('Giá 1,5tr/tháng');   // the text after normalization
```

The complete list is in the [API reference](https://vivut.org/en/docs/reference/#javascript).

## ViVút Pro

A larger model with livelier voices, which reads Vietnamese and English in one text:

```js
const tts = await ViVut.load({ edition: 'pro' });
tts.play('[vui] Chiều nay team mình có meeting, see you at 5 pm!', { voice: 'gia-huy' });
```

Everything else is used in the same way: `speak`, `stream` and `play`, LLM streams, the tags and the parameters above. Differences:

| Parameter | Description |
|---|---|
| `voice` | `bao-trang` (female, North, default), `tien-dat` (male, North), `kim-oanh` (female, South), `gia-huy` (male, South) |
| `seed` | A whole number. On the same device, the same text, parameters and seed always give the same reading, if the text is given whole and not piece by piece. Without it, every reading is a new one |
| `pace` | How fast the voice reads by its own choice, from -3 to 3. Default 0. `speed` stretches what has been read |
| `liveliness` | How much the voice goes up and down, from -3 to 3. Default 0 |
| `strength` | Strength of the `mood`, from 0 (none) to 1.5. Default 1 |
| `phrasing` | The share of the pauses without a comma that is made, from 0 to 1 (default) |

- **Reading of a text:** `await normalize(text, { edition: 'pro' })` says the numbers of an English sentence in English.
- **Command line and AI assistants:** `npx vivut "Họp lúc 3h, see you there!" --edition pro` and `npx -y vivut mcp --edition pro`. With the second one, assistants can also read English aloud.
- **Files:** the package contains only the code. The model, 5.9 MB, is downloaded from Hugging Face the first time, checked, and kept in the browser's cache or, on a server, in the
  user's cache folder (`VIVUT_CACHE` chooses another one). The audio for tags takes 0.19 MB per voice. To serve the files yourself, use `baseUrl` and put them into its folder `pro`; what is not there comes from Hugging Face.
- **Without WebAssembly SIMD:** ViVút Pro does not run in plain JavaScript. `load` then fails before the download, with the `code` `'NO_SIMD'`; load the light edition instead.

## Environments and configuration

| Environment | Versions |
|---|---|
| Browsers | Chrome and Edge 93, Firefox 114, Safari 16.4 or later, by the features that the code uses |
| Node.js | 20 or later |
| Tried (December 2026) | Chrome, Node.js 20, 22, 24, Deno 2.9, Bun 1.5, Cloudflare's `workerd`, Vite 5 to 8, webpack 5, Next.js 16, Firefox 162 on Linux and Safari on macOS (GitHub's machines), Chrome on an Android phone (vivo X200 Pro mini), an iPhone |

- **Loading the model:** `load()` downloads 1.3 MB: `model.bin`, `voices.bin` and `text.bin`. `onProgress({ loaded, total })` reports the progress. The audio
  for tags such as `[cười]` takes 0.14 MB per voice and is only downloaded when the text contains a tag.
- **Speed:** creating one second of audio takes about 0.006 seconds on one CPU thread (GitHub's `ubuntu-latest`, Intel Xeon 6973P-C, Node.js 24, December 2026). In real browsers on GitHub's Linux machines, Chrome 159 creates audio 180 times faster than real time and Firefox 162 173 times, Safari 27 on a virtual Mac (M1) 64 times; from the click to the sound it took 0.12 to 0.13 seconds. `npm run bench` in
  the [repository](https://github.com/toantranct/vivut-tts/tree/main/js) measures your computer.
- **Without WebAssembly SIMD:** ViVút switches to plain JavaScript, which is ten times slower or more. `tts.engine` tells which one is in use.
- **Content-Security-Policy:** allow `script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; connect-src 'self'`. If the package comes from a CDN, `worker-src` needs `blob:` too, otherwise the voice runs in the thread of the page. ViVút Pro also needs `https://huggingface.co https://*.hf.co` in `connect-src`, unless you serve its files yourself.
- **Next.js on the server, when built with `--webpack`:** in `next.config.mjs`, set `serverExternalPackages: ['vivut']` and
  `outputFileTracingIncludes: { '/**': ['./node_modules/vivut/src/*.bin'] }`. Turbopack needs no configuration.
- **Nuxt, in server routes:** the build does not include the data files. In `nuxt.config.ts`, set
  ``nitro: { externals: { traceInclude: ['model', 'voices', 'text', 'sounds-mai-anh', 'sounds-duc-tri', 'sounds-kim-thanh', 'sounds-adam'].map((name) => `node_modules/vivut/src/${name}.bin`) } }``. Tried with Nuxt 4.7.
- **Cloudflare Workers:** import the package as usual. Loading the model takes more than the 10 ms of CPU time in the free plan.
- **iPhones in silent mode:** Safari mutes Web Audio, the API that ViVút uses to play audio. From iOS 17, a page that does not use the microphone can set
  `if (navigator.audioSession) navigator.audioSession.type = 'playback'` to play anyway. Do not set it on a page with a microphone, because the recording would stop.

## Limits and licence

The light edition reads Vietnamese only. English words inside a Vietnamese sentence are read approximately. ViVút Pro also reads English sentences.

The voices are synthetic. Do not use them to impersonate people or to deceive.

Apache License 2.0, also for the data files in the package. See `NOTICE`.

OpenAI, Google Cloud and Gemini are trademarks of their respective owners. ViVút is not affiliated with these companies.
