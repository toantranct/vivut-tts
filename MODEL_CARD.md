---
language:
- vi
license: apache-2.0
library_name: vivut
pipeline_tag: text-to-speech
base_model: KingNish/Chotu-TTS-v0.3
base_model_relation: finetune
tags:
- text-to-speech
- tts
- vietnamese
- onnx
- streaming
- cpu
- webassembly
---

# ViVút 1.0

Vietnamese text to speech for the CPU: 0.9 million parameters, 3.8 MB, four voices, 24 kHz, streaming.

ViVút đọc văn bản tiếng Việt thành giọng nói ngay trên CPU, không cần GPU, khoá API hay kết nối mạng. **Nghe thử trong trình duyệt: [vivut.org](https://vivut.org)**

[Try it in the browser](https://vivut.org/en/) · [Documentation](https://vivut.org/en/docs/) · [Source code](https://github.com/toantranct/vivut-tts) · [PyPI](https://pypi.org/project/vivut/) · [npm](https://www.npmjs.com/package/vivut)

## Voices

| Voice | | Sample |
|---|---|---|
| `mai-anh` | female, North | <audio controls src="https://huggingface.co/qtoan23/ViVut-1.0/resolve/main/samples/mai-anh.wav"></audio> |
| `duc-tri` | male, North | <audio controls src="https://huggingface.co/qtoan23/ViVut-1.0/resolve/main/samples/duc-tri.wav"></audio> |
| `kim-thanh` | female, South | <audio controls src="https://huggingface.co/qtoan23/ViVut-1.0/resolve/main/samples/kim-thanh.wav"></audio> |
| `adam` | male, South | <audio controls src="https://huggingface.co/qtoan23/ViVut-1.0/resolve/main/samples/adam.wav"></audio> |

## Use

The model is part of the packages, so nothing has to be downloaded from here:

```python
# pip install vivut
from vivut import ViVut

tts = ViVut()
tts.speak("Xin chào! Hôm nay bạn thế nào?", voice="mai-anh").save("chao.wav")
```

```js
// npm install vivut
import { ViVut } from 'vivut';

const tts = await ViVut.load();
await tts.play('Xin chào! Hôm nay bạn thế nào?'); // in a browser, after a click
```

With the files of this repository:

```python
# pip install vivut huggingface_hub
from huggingface_hub import snapshot_download
from vivut import ViVut

tts = ViVut(model=snapshot_download("qtoan23/ViVut-1.0"))
```

There is also a server compatible with the speech APIs of OpenAI and Google, and an MCP server for AI assistants: see the [documentation](https://vivut.org/en/docs/).

## Files

| File | |
|---|---|
| `vivut-1.0.onnx`, `vocab.json` | the model for Python and servers, 32-bit floats |
| `voices/` | the four voices as vectors of 224 numbers, experimental moods, short laughs, sighs and breaths |
| `web/` | the same weights rounded to 12 and 8 bits for browsers (`model.bin`, 1.1 MB), the voices and the tables of the text processing, in the format of the JavaScript package |
| `samples/` | the recordings above |

The ONNX graph takes phoneme tokens, a voice vector, the speed and the state of the stream. Turning text into tokens (numbers, dates, abbreviations, tones) is part of the packages.

## Measurements

24 December 2026. Speed and first audio: one CPU thread of a GitHub `ubuntu-latest` machine (Intel Xeon 6973P-C), all systems reading 12 sentences in turns. Quiet and Noise: share of syllables that Whisper large-v3 misrecognized in 60 sentences that ViVút never learned from; the noise is as loud as the voice.

| System | Speed relative to real time | First audio | Model | Quiet | Noise |
|---|---|---|---|---|---|
| **ViVút 1.0** | ×190 | 5.3 ms | 3.8 MB | 1.7% | 7.6% |
| sanoTTS vi-nano | ×207 | 2.0 ms | 0.2 MB | 4.8% | 32.8% |
| tiny-voca-vi 0.2.1 | ×94 | 44 ms | 14 MB | 1.7% | 10.7% |
| Piper vais1000 medium | ×16 | 209 ms | 63 MB | 3.9% | 22.1% |
| VieNeu-TTS v3 Turbo int8 | ×2.2 | 220 ms | 211 MB | 2.5% | 12.4% |
| ZeroTTS 0.1.5 | ×0.8 | 189 ms | 900 MB | 2.9% | 11.3% |

- tiny-voca-vi and Piper cannot stream inside a sentence, so their first audio is the whole sentence.
- Compared sentence by sentence, the difference in clarity to tiny-voca-vi 0.2.1, VieNeu-TTS v3 Turbo int8 and ZeroTTS is within the margin of error of at least one of the two recognition models used (Whisper large-v3 and PhoWhisper).
- Both recognition models also helped to sort the training data of ViVút, so the results may favour ViVút.
- The table does not tell whether a voice sounds natural. In a small blind test with one listener, a member of the project, VieNeu-TTS v3 Turbo was preferred in 4 of 6 pairs, 2 were equal, and ViVút was never preferred. In two blind tests, the same listener preferred ZeroTTS to ViVút in all 6 pairs.

Methods, confidence intervals and more systems: [evaluation](https://github.com/toantranct/vivut-tts/blob/main/docs/evaluation.md).

## Limits

- Vietnamese only. English words are read with the nearest Vietnamese sounds.
- The voices are less natural than those of large models. Moods are experimental: in our first test a listener recognized 5 of 22 clips, no more than by guessing.
- Single syllables are harder to understand than sentences, and rare abbreviations can be read wrongly. Please [report misreadings](https://github.com/toantranct/vivut-tts/issues/new?template=misreading.yml).
- Do not use it to imitate real people or to deceive, and tell listeners that the voice is synthetic where this matters to them.

## Where it comes from

- **Architecture and starting weights:** [Chotu-TTS v0.3](https://huggingface.co/KingNish/Chotu-TTS-v0.3) by KingNish, Apache 2.0.
- **Training data:** 59 hours of speech generated by [VieNeu-TTS v3 Turbo](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo) by Phạm Nguyễn Ngọc Bảo, Apache 2.0, with four of its preset voices. According to its model card, the speakers or rights holders agreed to the use of their voices for AI training and synthetic speech, and generated speech may be used commercially. No recordings of other people were used.
- The laughs, sighs and breaths are clips generated by the same model with the same voices. The moods were guided by VoxCPM2 (Apache 2.0).

Licence: Apache 2.0, also for commercial use. See `LICENSE` and `NOTICE`.
