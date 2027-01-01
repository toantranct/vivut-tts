---
title: Read Vietnamese and English with ViVút Pro
short: ViVút Pro
description: ViVút Pro reads Vietnamese and English in one text. Which edition to choose, how to use it with Python, JavaScript, the command line and the server, parameters, measurements and limits.
---
# Read Vietnamese and English with ViVút Pro

The package `vivut` has two editions. The **light edition** is inside the package and is the default. **ViVút Pro** is a larger model that is downloaded when it is first used. It reads Vietnamese and English in one text, and it decides for itself how a sentence is read, so the voice rises, slows down and pauses more like a person.

To try it with your own text, choose ViVút Pro in the line "Edition" of the [demo](/#demo).

## Which edition to choose {#choose}

| | Light edition | ViVút Pro |
|---|---|---|
| Suited to | Text in Vietnamese only, slow devices, websites that have to load quickly | Text with English in it, content that people listen to for longer |
| Languages | Vietnamese, English words approximately | Vietnamese, English, and sentences with both |
| Voices | Mai Anh, Đức Trí, Kim Thanh, Adam | Bảo Trang, Tiến Đạt, Kim Oanh, Gia Huy |
| The same text again | Always the same | Different every time, the same with the same `seed` |
| Model of the Python package | {{n.python.size}} MB, inside the package | {{n.pro.python_mb}} MB, downloaded once |
| Download in a browser | {{web_mb}} MB, including the scripts | About {{pro_mb}} MB more, downloaded once |
| Time to create one second of audio | {{n.pro.work.light:1}} ms | {{n.pro.work.pro:1}} ms |
| Laughter, pauses, subtitles, streaming, server | Yes | Yes |
| Moods | Experimental | Experimental |

The time to create audio was measured on one CPU thread of an {{n.pro.work.cpu}}, while other programs used nearly half of the processor.

**For text in Vietnamese only, the light edition is still the clearer one, and it needs about half the processing time**, see [Measurements](#measurements).

The Python and npm packages have ViVút Pro since version 1.1.0.

## Voices {#voices}

ViVút Pro has four voices of its own. Click a sentence to hear it. The first click downloads ViVút Pro, about {{pro_mb}} MB.

| `voice` | Voice | Listen |
|---|---|---|
| `bao-trang` | Bảo Trang, female, North | [Họp lúc 3h, see you there!](say:bao-trang,,pro) |
| `tien-dat` | Tiến Đạt, male, North | [Họp lúc 3h, see you there!](say:tien-dat,,pro) |
| `kim-oanh` | Kim Oanh, female, South | [Họp lúc 3h, see you there!](say:kim-oanh,,pro) |
| `gia-huy` | Gia Huy, male, South | [Họp lúc 3h, see you there!](say:gia-huy,,pro) |

(“The meeting is at 3, see you there!”)

The default voice is `bao-trang`. The editions do not share voices: `mai-anh` exists only in the light edition, `bao-trang` only in ViVút Pro.

## Python {#python}

{{example:pro.py}}

The first time, the package downloads {{n.pro.python_mb}} MB from Hugging Face, checks every file by its SHA-256 and keeps them on your computer. After that, no network is needed. The text is not sent anywhere.

| Operating system | Where the model is kept |
|---|---|
| Windows | `%LOCALAPPDATA%\vivut` |
| macOS | `~/Library/Caches/vivut` |
| Linux | `~/.cache/vivut` |

The environment variable `VIVUT_CACHE` selects another folder. `HF_ENDPOINT` selects a server in place of `huggingface.co`.

`speak`, `stream`, `astream`, `live`, tags in the text and subtitles are used as with the light edition. With the [stream of an LLM](/docs/streaming/), the audio starts when {{n.pro.live.least}} to {{n.pro.live.most}} words are there.

ViVút Pro needs ONNX Runtime 1.20 or later.

### Computers without a network, containers {#offline}

On a computer with a network, download the model to a folder:

```sh
vivut download pro --to vivut-pro
```

Copy this folder to the computer without a network and pass its path as `model`:

```python
tts = ViVut(model="vivut-pro")
```

The command line takes `--model vivut-pro`, and the server also the environment variable `VIVUT_MODEL`. For a container, run `vivut download pro` during the build and set `VIVUT_CACHE` to a folder that the program can read.

## JavaScript {#javascript}

{{example:pro.js}}

- The npm package contains only the code of ViVút Pro. The model, {{n.pro.javascript_mb}} MB, is downloaded from Hugging Face when `ViVut.load({ edition: "pro" })` is called for the first time, checked, and kept in the cache of the browser. In Node.js, Deno and Bun it is kept in the same folder as with Python.
- The audio for tags such as `[cười]` takes {{n.pro.sounds_mb}} MB per voice and is only downloaded when the text contains a tag.
- ViVút Pro does not run in Cloudflare Workers.

### Content-Security-Policy, files on your own server {#hosting}

If the page has a [Content-Security-Policy](/docs/#csp), add the addresses of Hugging Face to `connect-src`:

```http
connect-src 'self' https://huggingface.co https://*.hf.co
```

To load the model from your own server, copy the folder `node_modules/vivut/src` into your site, put the `.bin` files of the [folder `js` on Hugging Face]({{pro}}/tree/main/js) into the folder `pro` of the copy, and pass the path of the copy as `baseUrl`. Files that are not there are downloaded from Hugging Face.

### Without WebAssembly SIMD {#simd}

ViVút Pro does not run in plain JavaScript. If the browser has no WebAssembly SIMD, `load` fails before the model is downloaded, and the `code` of the error is `NO_SIMD`. The light edition still runs there:

{{example:pro_fallback.js}}

## Command line {#command-line}

```sh
vivut "Hẹn 3h, see you!" --edition pro              # play it
vivut "Hẹn 3h, see you!" --edition pro -o hen.wav   # write a file
vivut voices --edition pro                          # list the voices
vivut download pro                                  # download the model now
```

`--voice`, `--seed`, `--pace`, `--liveliness` and `--strength` mean the same as the [parameters](#options). The command of the npm package reads with ViVút Pro, too, but has no `download`:

```sh
npx vivut "Hẹn 3h, see you!" --edition pro
```

## Server {#server}

```sh
vivut serve --edition pro
```

The environment variable `VIVUT_EDITION=pro` does the same. `POST /v1/audio/speech` and the WebSocket also take `seed`, `pace` and `liveliness`. With the OpenAI library, pass them in `extra_body`:

{{tabs:curl=pro.sh|Python=pro_openai.py}}

Without a `seed`, every request gets a new reading. If your system stores audio by its text, send a `seed`.

The voice names of OpenAI and Google are mapped to voices of ViVút Pro of the same gender, see [Migrating from OpenAI](/docs/openai/#same).

## Parameters {#options}

{{tabs:Python=pro_options.py|JavaScript=pro_options.js}}

| Parameter | Value | Description |
|---|---|---|
| `seed` | whole number from 0 | The same text, parameters and `seed` give the same reading. Without a `seed`, every reading is different |
| `pace` | -3 to 3 | How fast the voice reads by its own choice. Each step changes the duration by about {{n.pro.pace.step}}%: 3 makes it {{n.pro.pace.end}}% shorter, -3 {{n.pro.pace.end}}% longer. Default 0 |
| `liveliness` | -3 to 3 | How much the voice goes up and down. The spread of the pitch is {{n.pro.liveliness.less}}% smaller at -3 and {{n.pro.liveliness.more}}% larger at 3. Default 0 |
| `strength` | 0 to 1.5 | Strength of the mood, used with `mood`. Default 1 |
| `phrasing` | 0 to 1 | The share of the pauses without punctuation that is kept. Default 1 |
| `breaths` | `True`, `False` | Breathes in between two sentences, {{n.pro.breaths.least}} to {{n.pro.breaths.most}} times a minute, depending on the voice. Default `False`. Python only |

`speed` stretches the audio by an exact factor. Use `pace` if the voice should read faster or more slowly by itself. All other parameters and the tags in the text are those of the light edition, see [API reference](/docs/reference/#options).

### A different reading every time {#seed}

ViVút Pro picks at random one of the ways in which a person might read the text, so two readings of the same text differ.

A `seed` gives the same reading on the same computer with the same versions of the packages. Another version of ONNX Runtime, another kind of processor or the JavaScript package can give another reading, and so can a text that comes piece by piece. To keep a reading, keep the audio file.

## Measurements {#measurements}

The measurements below were made on {{pro_date}}. ZeroTTS 0.1.5 is the model that created the training data of ViVút Pro.

### Listening test {#listening}

**There was only one listener, who belongs to the project**, and only a few pairs. But for the sentences in a mood, the versions of ViVút Pro in this test are older than the model that is published; compared with each other, {{n.pro.listening.published.equal}} of {{n.pro.listening.published.of}} pairs sounded equal. So the results are hints and no proof. The listener compared pairs without knowing the names of the systems:

| Text | Compared with | ViVút Pro chosen | No difference | Other system chosen |
|---|---|---|---|---|
| Sentences with both languages | Light edition | {{n.pro.listening.mixed.light.pro}} | {{n.pro.listening.mixed.light.equal}} | {{n.pro.listening.mixed.light.other}} |
| Sentences with both languages | ZeroTTS | {{n.pro.listening.mixed.teacher.pro}} | {{n.pro.listening.mixed.teacher.equal}} | {{n.pro.listening.mixed.teacher.other}} |
| Vietnamese sentences | Light edition | {{n.pro.listening.vietnamese.light.pro}} | {{n.pro.listening.vietnamese.light.equal}} | {{n.pro.listening.vietnamese.light.other}} |
| Vietnamese sentences | ZeroTTS | {{n.pro.listening.vietnamese.teacher.pro}} | {{n.pro.listening.vietnamese.teacher.equal}} | {{n.pro.listening.vietnamese.teacher.other}} |
| Paragraphs | Light edition | {{n.pro.listening.paragraphs.light.pro}} | {{n.pro.listening.paragraphs.light.equal}} | {{n.pro.listening.paragraphs.light.other}} |
| Paragraphs | ZeroTTS | {{n.pro.listening.paragraphs.teacher.pro}} | {{n.pro.listening.paragraphs.teacher.equal}} | {{n.pro.listening.paragraphs.teacher.other}} |
| Sentences in a mood | The light edition, same mood | {{n.pro.listening.moods.light.pro}} | {{n.pro.listening.moods.light.equal}} | {{n.pro.listening.moods.light.other}} |

### Clarity {#clarity}

Whisper large-v3 transcribed {{n.pro.mixed.sentences}} sentences with both Vietnamese and English in them. The table shows the share of misheard words. Lower is clearer:

| Edition | Vietnamese words | English words |
|---|---|---|
| **ViVút Pro** | {{n.pro.mixed.vietnamese.pro:1}}% | {{n.pro.mixed.english.pro:1}}% |
| Light edition | {{n.pro.mixed.vietnamese.light:1}}% | {{n.pro.mixed.english.light:1}}% |
| ZeroTTS 0.1.5 | {{n.pro.mixed.vietnamese.teacher:1}}% | {{n.pro.mixed.english.teacher:1}}% |

VietASR listened to {{n.pro.vietnamese.sentences}} Vietnamese sentences in four voices. A reading counts as failed if words are missing or if it is far too long or too short:

| Edition | Syllables missed | Failed readings in {{n.pro.odd.of}} |
|---|---|---|
| **ViVút Pro** | {{n.pro.vietnamese.pro:2}}% | {{n.pro.odd.pro:1}} |
| Light edition | {{n.pro.vietnamese.light:2}}% | {{n.pro.odd.light:1}} |
| ZeroTTS 0.1.5 | {{n.pro.vietnamese.teacher:2}}% | {{n.pro.odd.teacher:1}} |

- These sentences are not in the training data of ViVút Pro and the light edition. Here, ViVút Pro is the model that is published.
- Whisper and VietASR also helped to sort the training data, so the results may favour ViVút Pro.
- **For text in Vietnamese only, the light edition is the clearer one.**

The page [Measurements](/docs/measurements/) compares the light edition with other systems.

## Limits {#limits}

- The reading is random. One or two in a thousand sound odd; another `seed` gives another reading. For an announcement that is played many times, listen first and keep the audio file.
- An English word that is spelled like a Vietnamese one can get the wrong language where a sentence changes between them, for example "diet" in "He said he was on a diet, thế mà…".
- Reads Vietnamese and English only. Does not sing and does not clone voices.
- Moods are an [experimental](/docs/voices/#moods) feature of both editions. In a mood, ViVút Pro sounds more natural than the light edition, but the voice alone does not tell which one it is: with words that give no hint, the listener named {{n.pro.named.neutral}} of {{n.pro.named.of}}. Use a mood with words that fit it.
- Short English words that sound like Vietnamese ones are only understood from the words around them. "team" sounds like "tim": of {{n.pro.team.of}} readings, Whisper understood {{n.pro.team.pro}}, with the light edition {{n.pro.team.light}}.

## Where it comes from {#origin}

ViVút Pro is licensed under Apache 2.0, which allows commercial use, see [Licence and credits](/docs/licence/). The model is on [Hugging Face]({{pro}}).

- The four voices were learnt from speech of [ZeroTTS](https://github.com/zeroweight-ai/ZeroTTS) 0.1.5 by ZeroWeight AI, MIT licence, made with four of its built-in voices: `baotrang`, `tiendat`, `kimoanh` and `giahuy`. On 6 November 2026, the makers of ZeroTTS confirmed that these voices may be used commercially and are not those of real people. They have not published what ZeroTTS was trained on. ViVút Pro has only learnt from generated speech.
- The part that makes the sound began with the model of the light edition, so what the page [Licence](/docs/licence/) says about Chotu-TTS and VieNeu-TTS applies to ViVút Pro as well.
- The laughs, sighs, breaths and cleared throats were generated with VieNeu-TTS v3 Turbo in the likeness of the four voices, some of them with ZeroTTS itself.
- The training sentences are those of the light edition, and {{n.pro.sentences.new}} more sentences and {{n.pro.sentences.paragraphs}} paragraphs that were written for this project.

How it works and further measurements: [docs/pro.md]({{repository}}/blob/main/docs/pro.md).
