<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="brand/readme-header-dark.svg">
  <img src="brand/readme-header.svg" width="600" alt="ViVút: Vietnamese speech at lightning speed">
</picture></p>

<p align="center"><strong>English</strong> · <a href="README.vi.md">Tiếng Việt</a></p>

<p align="center">
  <a href="https://github.com/toantranct/vivut-tts/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/toantranct/vivut-tts/ci.yml?branch=main&amp;label=CI&amp;logo=githubactions&amp;logoColor=white" alt="CI"></a>
  <a href="https://github.com/toantranct/vivut-tts/releases"><img src="https://img.shields.io/github/v/release/toantranct/vivut-tts?include_prereleases&amp;label=Release&amp;color=D02F14&amp;logo=github&amp;logoColor=white" alt="Release"></a>
  <a href="https://pypi.org/project/vivut/"><img src="https://img.shields.io/pypi/v/vivut?style=flat&amp;label=PyPI&amp;color=D02F14&amp;logo=pypi&amp;logoColor=white" alt="PyPI"></a>
  <a href="https://www.npmjs.com/package/vivut"><img src="https://img.shields.io/npm/v/vivut?label=npm&amp;color=D02F14&amp;logo=npm&amp;logoColor=white" alt="npm"></a>
  <a href="https://huggingface.co/qtoan23/ViVut-1.0"><img src="https://img.shields.io/badge/Hugging%20Face-ViVut--1.0-D02F14?logo=huggingface&amp;logoColor=white" alt="Model on Hugging Face"></a>
  <a href="https://github.com/toantranct/vivut-tts/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-D02F14?logo=apache&amp;logoColor=white" alt="Apache License 2.0"></a>
</p>

<p align="center">
  <a href="https://vivut.org/en/docs/#python"><img src="https://img.shields.io/badge/Python-3.10%E2%80%933.14-141F40?logo=python&amp;logoColor=white" alt="Python 3.10–3.14"></a>
  <a href="https://vivut.org/en/docs/#node"><img src="https://img.shields.io/badge/Node.js-20%2B-141F40?logo=nodedotjs&amp;logoColor=white" alt="Node.js 20+"></a>
  <a href="https://vivut.org/en/"><img src="https://img.shields.io/badge/Browser-WebAssembly-141F40?logo=webassembly&amp;logoColor=white" alt="Browsers"></a>
  <a href="https://vivut.org/en/docs/devices/#python"><img src="https://img.shields.io/badge/Windows-x64-141F40?logo=data:image/svg%2Bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iI2ZmZiI%2BPHBhdGggZD0iTTEgMWgxMC40djEwLjRIMXpNMTIuNiAxSDIzdjEwLjRIMTIuNnpNMSAxMi42aDEwLjRWMjNIMXpNMTIuNiAxMi42SDIzVjIzSDEyLjZ6Ii8%2BPC9zdmc%2B&amp;logoColor=white" alt="Windows"></a>
  <a href="https://vivut.org/en/docs/devices/#python"><img src="https://img.shields.io/badge/Linux-x64%20%7C%20ARM64-141F40?logo=linux&amp;logoColor=white" alt="Linux"></a>
  <a href="https://vivut.org/en/docs/devices/#python"><img src="https://img.shields.io/badge/macOS-Apple%20Silicon%20%7C%20Intel-141F40?logo=apple&amp;logoColor=white" alt="macOS"></a>
  <a href="https://github.com/toantranct/vivut-tts/tree/main/docker"><img src="https://img.shields.io/badge/Docker-server-141F40?logo=docker&amp;logoColor=white" alt="Docker"></a>
</p>

<p align="center"><a href="https://vivut.org/en/">Try it in the browser</a> · <a href="https://vivut.org/en/docs/">Documentation</a> · <a href="https://huggingface.co/qtoan23/ViVut-1.0">Model on Hugging Face</a> · <a href="https://vivut.org/en/docs/ai/">Use with AI assistants</a> · <a href="#roadmap">Roadmap</a> · <a href="CHANGELOG.md">Changes</a></p>

ViVút turns Vietnamese text into speech on the CPU, from Python, JavaScript, the command line or a REST API. It is open source under the Apache License 2.0.

## Installation

```sh
pip install vivut
```

```python
from vivut import ViVut

tts = ViVut()
tts.speak("Xin chào! Hôm nay bạn thế nào?").save("chao.wav")
```

| Environment | Installation | Guide |
|---|---|---|
| Python 3.10 or later | `pip install vivut` | [Python](https://vivut.org/en/docs/#python) |
| Browsers, Node.js, Deno, Bun | `npm install vivut` | [JavaScript](https://vivut.org/en/docs/#javascript) |
| REST API and WebSocket | `pip install "vivut[server]"`, then `vivut serve` | [REST API](https://vivut.org/en/docs/rest/) |
| AI assistants: Claude Code, Codex, Cursor, VS Code | MCP server `npx -y vivut mcp`, plugin or skill | [AI assistants](https://vivut.org/en/docs/ai/) |

The REST API is compatible with the APIs of OpenAI, Google Cloud Text-to-Speech and Gemini. With the OpenAI library, only `base_url` has to change.

## Features

- The model is inside the package: 3.8 MB for Python (the download with its dependencies, ONNX Runtime, NumPy and a dictionary, is about 62 to 77 MB), 1.3 MB for browsers. It needs no GPU, no API key and no network at run time.
- Four voices: `mai-anh` (female, North), `duc-tri` (male, North), `kim-thanh` (female, South), `adam` (male, South).
- Reads numbers, dates, times, units, addresses and abbreviations, for example "Giá 1,5tr/tháng, hẹn 7h30 T2 ngày 25/12 tại Q.1".
- Streaming from an LLM: `tts.stream()` takes the stream of OpenAI, Gemini, Anthropic or a local model as it is, and creates audio while the LLM is still answering.
- Tags in the text for laughter, sighs and pauses: `[cười]`, `[thở dài]`, `[nghỉ 2s]`.
- The start and end of every word, and subtitles as `.srt` and `.vtt`.

## ViVút Pro

A second, larger model for the same package. It reads Vietnamese and English in one text, and it decides for itself how a sentence is read, so the voice rises, slows down and pauses more like a person.

```python
from vivut import ViVut

tts = ViVut(edition="pro")
tts.speak("Chiều nay team mình họp lúc 3h, see you there!", voice="tien-dat").save("hop.wav")
```

- The first use fetches the model from Hugging Face, 15.4 MB, and keeps it. After that no network is needed. `vivut download pro` does it beforehand.
- Four voices of its own: `bao-trang` (female, North), `tien-dat` (male, North), `kim-oanh` (female, South), `gia-huy` (male, South).
- Every reading is a new one, unless it gets a `seed`. `pace` and `liveliness` ask for another manner. Tags, moods, streaming and the server work as before.
- In 240 sentences with both languages that it never learned from, Whisper large-v3 misheard 3.2% of the English words and 3.4% of the Vietnamese ones; with the light edition 12.4% and 2.9%. Whisper also helped to sort the training data, so this may favour ViVút Pro. In a blind test with 8 such pairs, one listener, a member of the project, chose an earlier version of ViVút Pro over the light edition 7 times; 1 pair was equal.
- It needs twice the work of the light edition, 9.6 ms for a second of speech on one thread of a Core i7-13700F, and the light edition stays the clearer one for plain Vietnamese.

More: [docs/pro.md](docs/pro.md).

## What it is for

- Chatbots, voice assistants and call centres that answer aloud
- Loudspeakers that announce orders, payments and queue numbers
- Voice-over for videos, lessons and audio books
- Reading news and documents to older people and people with impaired sight
- A "Listen" button for websites and blogs that runs on the reader's device
- Letting AI assistants such as Claude Code or Codex read results aloud

## Measurements

Measured on 24 December 2026. Speed and first audio: one CPU thread of a GitHub `ubuntu-latest` machine (Intel Xeon 6973P-C), all systems reading 12 sentences in turns. The last two columns are the share of syllables that Whisper large-v3 misrecognized in 60 sentences that ViVút never learned from, in quiet and with noise as loud as the voice; ViVút read them in all four voices. A lower share means a clearer voice.

| System | Speed relative to real time | First audio | Model | Quiet | Noise |
|---|---|---|---|---|---|
| **ViVút 1.0** | ×190 | 5.3 ms | 3.8 MB | 1.7% | 7.6% |
| sanoTTS vi-nano | ×207 | 2.0 ms | 0.2 MB | 4.8% | 32.8% |
| tiny-voca-vi 0.2.1 | ×94 | 44 ms | 14 MB | 1.7% | 10.7% |
| Piper vais1000 medium | ×16 | 209 ms | 63 MB | 3.9% | 22.1% |
| VieNeu-TTS v3 Turbo int8 | ×2.2 | 220 ms | 211 MB | 2.5% | 12.4% |
| ZeroTTS 0.1.5 | ×0.8 | 189 ms | 900 MB | 2.9% | 11.3% |

- First audio: ViVút, sanoTTS vi-nano, VieNeu-TTS and ZeroTTS were timed while they stream, so it is the first piece. tiny-voca-vi and Piper cannot stream inside a sentence, so it is the time for the whole sentence.
- On the Windows, macOS and ARM machines of GitHub, ViVút was first or second of the table in speed, depending on the machine.
- The JavaScript package in a browser: ×180 with Chrome 159 and ×173 with Firefox 162 on GitHub's Linux machines, ×64 with Safari 27 on its virtual Mac (M1), ×219 with Chrome on a vivo X200 Pro mini phone (the button on vivut.org that measures the speed, fastest of six runs).
- Compared sentence by sentence, the difference in clarity to tiny-voca-vi 0.2.1, VieNeu-TTS v3 Turbo int8 and ZeroTTS is within the margin of error of at least one of the two recognition models (Whisper large-v3 and PhoWhisper).
- Both recognition models also helped to sort the training data of ViVút, so the results may favour ViVút.
- The table does not tell whether a voice sounds natural. In the first listening test, a member of the project compared ViVút with VieNeu-TTS v3 Turbo, the model that created its training data: VieNeu-TTS was chosen 4 times, 2 pairs were equal, and ViVút was chosen 0 times. In two blind tests, the same listener chose ZeroTTS over ViVút in all 6 pairs.

**Text normalization:** ViVút reads every word correctly in 332 of 351 test sentences (94.6%, 95% confidence interval 91.7 to 96.5), sea-g2p reaches 68.7%. Each library ran only once on this set. The project wrote the set itself and improved the rules of ViVút with 637 sentences of the same kind, so the results favour ViVút. No linguist has checked the answers yet. See [benchmarks/text](benchmarks/text/README.md).

Methods, confidence intervals and more systems: [Measurements](https://vivut.org/en/docs/measurements/) and [docs/evaluation.md](docs/evaluation.md).

## Limits

- Reads Vietnamese only, and English words inside a Vietnamese sentence approximately. ViVút Pro reads both languages, and no others.
- Does not sing and does not clone voices.
- Mood tags such as `[vui]` and `[buồn]` are experimental: in the first listening test, the listener recognized 5 of 22 sentences.
- A syllable on its own is harder to understand than inside a sentence.
- The same text with the same parameters is always read in the same way; with ViVút Pro only if it gets a `seed`.
- The Python package does not run on Alpine Linux and 32-bit systems, and has not been tried on Windows on ARM.

Do not use ViVút to impersonate people or to deceive. Tell listeners that the voice is synthetic where this matters to them.

## Roadmap

Updated on 24 December 2026. Suggest a feature: [open an issue](../../issues/new/choose).

**Done**

- [x] A model with 0.9 million weights, trained on 59 hours of speech by VieNeu-TTS v3 Turbo
- [x] Four voices: a man and a woman each from the North and the South of Vietnam
- [x] Numbers, dates, times, units, addresses and abbreviations, also in messages typed without diacritics
- [x] Python package and command line
- [x] JavaScript package for browsers, Node.js, Deno, Bun and Cloudflare Workers
- [x] Streaming from LLMs
- [x] REST and WebSocket server, compatible with the APIs of OpenAI, Google Cloud and Gemini
- [x] Laughs, sighs, pauses, word timestamps and subtitles
- [x] MCP server, skill and plugin for AI assistants
- [x] Automatic tests on Windows, Linux and macOS, and in Chrome, Firefox and Safari
- [x] Tried on an Android phone and an iPhone
- [x] Speed comparison with nine other models that anybody can repeat with GitHub Actions
- [x] Release 1.0 on PyPI, npm and Hugging Face, open vivut.org
- [x] JavaScript package 1.7 times as fast as the first version

**In progress**

- [ ] A more natural voice, with rhythm and intonation closer to a person's
- [ ] An 8-bit model of 1.6 MB instead of 3.8 MB
- [ ] Moods that listeners recognize
- [ ] New voices from a recording, with the consent of the speaker

**Planned**

- [ ] LaTeX formulas in streams
- [ ] Stretched words in chat messages, such as "đẹpppp"
- [ ] A smaller download for the Python package

## Repository

| Folder | Content |
|---|---|
| `src/vivut` | Python package and server |
| `js` | JavaScript package |
| `web` | The website vivut.org |
| `benchmarks` | Test sentences and measuring programs |
| `training`, `data`, `scripts` | Data and programs for [training](docs/training.md) |

Read more: [how it works](docs/how-it-works.md), [contributing](CONTRIBUTING.md).

Misread sentences: use the [issue form](../../issues/new?template=misreading.yml). Everything else: contact@vivut.org.

## Licence

Apache License 2.0, which allows commercial use. ViVút was developed from [Chotu-TTS](https://github.com/KingNish24/chotu-tts) by KingNish. Its training data and the clips of laughter and breath were created with [VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS) by Phạm Nguyễn Ngọc Bảo. The voices of ViVút Pro were learnt from speech of [ZeroTTS](https://github.com/zeroweight-ai/ZeroTTS) by ZeroWeight AI. The complete list is in [NOTICE](NOTICE).

OpenAI, Google Cloud and Gemini are trademarks of their respective owners. ViVút is not affiliated with these companies.
