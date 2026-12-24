<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/toantranct/vivut-tts/main/brand/readme-header-dark.svg">
  <img src="https://raw.githubusercontent.com/toantranct/vivut-tts/main/brand/readme-header.svg" width="600" alt="ViVút: Vietnamese speech at lightning speed">
</picture></p>

<p align="center"><a href="https://vivut.org/en/">Try it in the browser</a> · <a href="https://vivut.org/en/docs/">Documentation</a> · <a href="https://github.com/toantranct/vivut-tts/blob/main/README.vi.md">Tiếng Việt</a></p>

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
| Browsers, Node.js, Deno, Bun | `npm install vivut` | [JavaScript](js/README.md) |
| REST API and WebSocket | `pip install "vivut[server]"`, then `vivut serve` | [REST API](https://vivut.org/en/docs/rest/) |

The REST API is compatible with the APIs of OpenAI, Google Cloud Text-to-Speech and Gemini. With the OpenAI library, only `base_url` has to change.

## Features

- The model is inside the package: 3.8 MB for Python, 1.3 MB for browsers. It needs no GPU, no API key and no network at run time.
- Four voices: `mai-anh` (female, North), `duc-tri` (male, North), `kim-thanh` (female, South), `adam` (male, South).
- Reads numbers, dates, times, units, addresses and abbreviations, for example "Giá 1,5tr/tháng, hẹn 7h30 T2 ngày 25/12 tại Q.1".
- Streaming from an LLM: `tts.stream()` takes the stream of OpenAI, Gemini, Anthropic or a local model as it is, and creates audio while the LLM is still answering.
- Tags in the text for laughter, sighs and pauses: `[cười]`, `[thở dài]`, `[nghỉ 2s]`.
- The start and end of every word, and subtitles as `.srt` and `.vtt`.

## Measurements

Measured on 24 December 2026 on one CPU thread of an Intel Core i7-13700F. The last two columns are the share of syllables that Whisper large-v3 misrecognized in 60 sentences, in quiet and with noise as loud as the voice. A lower share means a clearer voice.

| System | Speed relative to real time | First audio | Model | Quiet | Noise |
|---|---|---|---|---|---|
| **ViVút 1.0** | ×99 | 10 ms | 3.8 MB | 1.6% | 7.9% |
| sanoTTS vi-nano | ×105 | 28 ms | 0.2 MB | 4.8% | 32.8% |
| tiny-voca-vi 0.2.1 | ×57 | 70 ms | 14 MB | 1.7% | 10.7% |
| Piper vais1000 medium | ×9.0 | 351 ms | 63 MB | 3.9% | 22.1% |
| VieNeu-TTS v3 Turbo int8 | ×1.6 | 378 ms | 211 MB | 2.5% | 12.4% |

- The speeds are provisional: other tasks were running during the test.
- Compared sentence by sentence, the difference in clarity to tiny-voca-vi 0.2.1 and VieNeu-TTS v3 Turbo int8 is within the margin of error of at least one of the two recognition models (Whisper large-v3 and PhoWhisper).
- Both recognition models also helped to sort the training data of ViVút, so the results may favour ViVút.
- The table does not tell whether a voice sounds natural. In the first listening test, a member of the project compared ViVút with VieNeu-TTS v3 Turbo, the model that created its training data: VieNeu-TTS was chosen 4 times, 2 pairs were equal, and ViVút was chosen 0 times.

**Text normalization:** ViVút reads every word correctly in 332 of 351 test sentences (94.6%, 95% confidence interval 91.7 to 96.5), sea-g2p reaches 68.7%. Each library ran only once on this set. The project wrote the set itself and improved the rules of ViVút with 637 sentences of the same kind, so the results favour ViVút. No linguist has checked the answers yet. See [benchmarks/text](benchmarks/text/README.md).

Methods, confidence intervals and more systems: [Measurements](https://vivut.org/en/docs/measurements/) and [docs/evaluation.md](docs/evaluation.md).

## Limits

- Reads Vietnamese only; there is no English version. English words inside a Vietnamese sentence are read approximately.
- Does not sing and does not clone voices.
- Mood tags such as `[vui]` and `[buồn]` are experimental: in the first listening test, the listener recognized 5 of 22 sentences.
- A syllable on its own is harder to understand than inside a sentence.
- The same text with the same parameters is always read in the same way.
- The Python package does not run on Alpine Linux and 32-bit systems, and has not been tried on Windows on ARM.

Do not use ViVút to impersonate people or to deceive. Tell listeners that the voice is synthetic where this matters to them.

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

Apache License 2.0, which allows commercial use. ViVút was developed from [Chotu-TTS](https://github.com/KingNish24/chotu-tts) by KingNish. Its training data and the clips of laughter and breath were created with [VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS) by Phạm Nguyễn Ngọc Bảo. The complete list is in [NOTICE](NOTICE).

OpenAI, Google Cloud and Gemini are trademarks of their respective owners. ViVút is not affiliated with these companies.
