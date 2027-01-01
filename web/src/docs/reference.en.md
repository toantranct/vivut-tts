---
title: Python and JavaScript API reference
short: API reference
description: Functions, parameters, return values, tags in the text and errors of the vivut package for Python and JavaScript.
---
# Python and JavaScript API reference

This page lists the functions, parameters and tags of the `vivut` package. Parameters of the same name mean the same in Python and JavaScript. The server has a page of its own: [REST API](/docs/rest/).

## Parameters for reading {#options}

For `speak`, `stream`, `astream` (Python) and `play` (JavaScript).

| Parameter | Value | Description |
|---|---|---|
| `text` | string or stream | The text to read. Accepts a string, an iterable of strings, the [stream of an LLM](/docs/streaming/) and, in JavaScript, the result of `fetch` or a promise of any of these |
| `voice` | `mai-anh`, `duc-tri`, `kim-thanh`, `adam`; with ViVút Pro: `bao-trang`, `tien-dat`, `kim-oanh`, `gia-huy` | The voice. Also accepts a full name such as `"Mai Anh"` or an item of `tts.voices` |
| `speed` | 0.5 to 2 | Speed of reading. Default 1 |
| `pitch` | -10 to 10 | Pitch in semitones. Default 0 |
| `phrasing` | 0 to 1 | How many short pauses are added to long sentences where there is no punctuation. 0 turns them off. By default, each voice uses a level of its own, and ViVút Pro uses 1 |
| `breaths` | `True`, `False` | Adds breaths to some of the pauses. Default `False`. Python only |
| `signal` | `AbortSignal` | Stops reading on the signal. JavaScript only |
| `mood` | see [Moods](/docs/voices/#moods) | Mood, an experimental feature |
| `strength` | 0 to 1.5 | Strength of the mood. Default 1. In JavaScript only with ViVút Pro |
| `seed` | whole number from 0 | The same number gives the same reading. Without it, [every reading is different](/docs/pro/#seed). ViVút Pro only |
| `pace` | -3 to 3 | How fast the voice reads by its own choice. Default 0. ViVút Pro only |
| `liveliness` | -3 to 3 | How much the voice goes up and down. Default 0. ViVút Pro only |

## Python {#python}

### Create a ViVut object {#python-init}

`ViVut(voice, *, edition, model, threads)` creates an object to share across the whole program. All parameters are optional. `edition`, `model` and `threads` have to be passed by name, for example `ViVut("adam", threads=4)`.

| Parameter | Description |
|---|---|
| `voice` | Default voice |
| `edition` | `"light"` is the light edition, the default. `"pro"` is [ViVút Pro](/docs/pro/) |
| `model` | Folder of another model, or of the model of ViVút Pro [on a computer without a network](/docs/pro/#offline) |
| `threads` | CPU threads for each text. Default 1, at most the number of cores that the program may use |

### Methods and properties {#python-methods}

| Name | Description |
|---|---|
| `tts.speak(text, …)` | Creates the whole audio and returns an `Audio` |
| `tts.stream(text, …)` | Creates the audio in chunks and yields NumPy `float32` arrays |
| `tts.astream(text, …)` | Like `stream`, for asyncio. `text` may be an asynchronous source |
| `tts.live(…)` | For voice assistants. Pass text with `feed`, `finish` and `pause`. `heard` tells what has been heard, `words` the time of every word |
| `tts.voices` | List of voices. Each one is a `Voice` with `id`, `name`, `gender`, `region`, `moods` |
| `tts.voice` | Default voice |
| `tts.edition` | The edition in use, `"light"` or `"pro"` |
| `tts.sample_rate` | Sample rate, always 24000 |
| `normalize(text, edition)` | Function of the `vivut` package. Returns the text after normalization. With `edition="pro"`, the numbers of an English sentence are written out in English |

### Audio {#python-audio}

| Name | Description |
|---|---|
| `samples` | `float32` array from -1 to 1, one channel |
| `sample_rate`, `duration` | Sample rate, and duration in seconds |
| `words` | List of `Word` with `text`, `start` and `end` in seconds |
| `save(path)` | Writes a file. The extension selects the format: `.wav`, `.pcm`, the subtitles `.srt` and `.vtt`, and with `vivut[audio]` also `.mp3`, `.flac`, `.ogg`, `.opus` |
| `to_bytes(format)` | Returns the content of an audio file, for example `to_bytes("mp3")` |
| `play()` | Plays the audio and waits until it has ended |

## JavaScript {#javascript}

### ViVut.load {#javascript-load}

`await ViVut.load({ voice, edition, baseUrl, worker, onProgress })` loads the model and returns an object to share across the whole page. All options are optional.

| Option | Description |
|---|---|
| `voice` | Default voice |
| `edition` | `"light"` is the light edition, the default. `"pro"` is [ViVút Pro](/docs/pro/#javascript) |
| `baseUrl` | Folder of the data files, if they are not next to the code of the package |
| `worker` | `false` computes in the main thread of the page. By default, browsers use a Worker |
| `onProgress` | Progress callback that receives `loaded` and `total` in bytes |

### Methods and properties {#javascript-methods}

| Name | Description |
|---|---|
| `await tts.speak(text, options)` | Creates the whole audio and returns an `Audio` |
| `tts.stream(text, options)` | Creates the audio in chunks, read with `for await`. Each chunk is a `Float32Array` with `words` and `work` (processing time in ms). Call `stop()` to end it |
| `tts.play(text, options)` | Plays the audio, only in browsers. A new call stops the one before it. To read several texts one after the other, pass a list in which each text ends with `\n` |
| `tts.voices` | List of voices with `id`, `name`, `gender`, `region`, `moods` |
| `tts.edition` | The edition in use, `"light"` or `"pro"` |
| `tts.sampleRate` | Sample rate, always 24000 |
| `tts.engine` | How the audio is computed: `relaxed-simd`, `simd`, or `javascript` without WebAssembly |
| `tts.close()` | Frees the memory. The object cannot be used afterwards |
| `await normalize(text, { edition })` | Function of the `vivut` package. Returns the text after normalization. `edition` as in Python |

### play {#play}

`play` takes two more options:

| Option | Description |
|---|---|
| `destination` | An `AudioNode` that receives the audio instead of the loudspeaker, for example to add effects |
| `onChunk` | Function called with every chunk of audio before it is played |

and returns an object:

| Name | Description |
|---|---|
| `started` | Promise that resolves when playback starts |
| `finished` | Promise that resolves to `true` when everything has been played, and to `false` when playback was stopped before that, by `stop()` or by another call of `play`. All errors arrive here |
| `currentTime` | Seconds that have been played |
| `words` | Words that already have audio, with their start and end |
| `stop()` | Stops playback |

### Audio {#javascript-audio}

| Name | Description |
|---|---|
| `samples`, `sampleRate`, `duration`, `words` | As in Python |
| `toWav()` | Returns a WAV file: a `Blob` in browsers, a `Uint8Array` elsewhere |

## Tags in the text {#tags}

| Tag | Description |
|---|---|
| `[cười]`, `[cười nhẹ]`, `[cười to]` | Laugh, soft laugh, loud laugh |
| `[thở dài]`, `[hắng giọng]`, `[hít thở]` | Sigh, clearing the throat, breathing in |
| `[nghỉ 2s]`, `[nghỉ 300ms]`, `[pause 2s]` | Pause of exactly this length, at most 10 seconds |
| `[nghỉ]`, `[pause]` | Pause of 0.8 seconds |
| `[vui]` (happy), `[buồn]` (sad), `[bình thường]` (neutral)… | Mood (experimental), valid until the next mood tag or the end of the paragraph |

## Errors {#errors}

| Python | JavaScript | Cause |
|---|---|---|
| `ValueError` | `RangeError` | Unknown voice, or a value outside the allowed range. The message lists the valid values |
| `TypeError` | `TypeError` | Wrong parameter name, or `text` is not text |
| `RuntimeError` | `Error` | The LLM reports an error in its stream, for example when it is overloaded. In Python also when the computer cannot play audio |
| `ConnectionError` | `Error` | The model of ViVút Pro could not be downloaded |
| none | `Error` whose `code` is `NO_SIMD` | ViVút Pro [cannot run](/docs/pro/#simd), because there is no WebAssembly SIMD |
| `PermissionError` | none | The file to be written is open in another program |
| original error | original error | The text source fails, for example when the connection is lost. ViVút reads everything it has received before it raises the error |

Parameter errors are raised before any audio is created. With `play`, all errors arrive at `finished`.
