---
language:
- vi
- en
license: apache-2.0
library_name: vivut
pipeline_tag: text-to-speech
base_model: qtoan23/ViVut-1.0
base_model_relation: finetune
tags:
- text-to-speech
- tts
- vietnamese
- english
- code-switching
- onnx
- streaming
- cpu
---

# ViVút Pro 1.0

Vietnamese and English text to speech for the CPU, also with both languages in one sentence: 8.6 million parameters, 15.4 MB, four voices, 24 kHz, streaming.

ViVút Pro đọc tiếng Việt, tiếng Anh và câu có cả hai thứ tiếng thành giọng nói ngay trên CPU, không cần GPU hay khoá API. Mỗi lần đọc một khác, như người thật.

[Documentation](https://github.com/toantranct/vivut-tts/blob/main/docs/pro.md) · [Source code](https://github.com/toantranct/vivut-tts) · [PyPI](https://pypi.org/project/vivut/) · The small model: [ViVut-1.0](https://huggingface.co/qtoan23/ViVut-1.0)

## Voices

| Voice | | Sample |
|---|---|---|
| `bao-trang` | female, North | <audio controls src="https://huggingface.co/qtoan23/ViVut-Pro-1.0/resolve/main/samples/bao-trang.wav"></audio> |
| `tien-dat` | male, North | <audio controls src="https://huggingface.co/qtoan23/ViVut-Pro-1.0/resolve/main/samples/tien-dat.wav"></audio> |
| `kim-oanh` | female, South | <audio controls src="https://huggingface.co/qtoan23/ViVut-Pro-1.0/resolve/main/samples/kim-oanh.wav"></audio> |
| `gia-huy` | male, South | <audio controls src="https://huggingface.co/qtoan23/ViVut-Pro-1.0/resolve/main/samples/gia-huy.wav"></audio> |

## Use

```python
# pip install vivut
from vivut import ViVut

tts = ViVut(edition="pro")  # fetches the files of this repository once
tts.speak("Chiều nay team mình họp lúc 3h, see you there!", voice="gia-huy").save("hop.wav")
```

Every reading is a new one; `seed=7` keeps one. `pace` and `liveliness`, from -3 to 3, ask for another manner. Text can also come word by word from a language model: `tts.stream(...)`.

## Files

| File | |
|---|---|
| `reader_encoder.onnx`, `reader_step.onnx`, `reader.json` | the reader, 7.7 million weights in 8 bits: how long every sound lasts, where the voice pauses, and its pitch |
| `mouth.onnx`, `mouth.json` | the sound, 0.9 million weights as 32-bit floats |
| `vocab.json` | the sounds; those of English words are the same numbers plus 179 |
| `moods.json` | what every mood changes |
| `voices/` | the four voices as vectors of 224 numbers, and short laughs, sighs and breaths |

Turning text into sounds (numbers, dates, abbreviations, tones, and which word belongs to which language) is part of the package. ONNX Runtime 1.20 or later.

## Measurements

31 December 2026, on sentences that the model never learned from.

| Words misheard by Whisper large-v3, 240 sentences with both languages | Vietnamese words | English words |
|---|---|---|
| **ViVút Pro** | 3.5% | 3.5% |
| ViVút 1.0 | 2.9% | 12.4% |
| ZeroTTS 0.1.5, its teacher | 4.1% | 4.8% |

- 513 Vietnamese sentences in four voices, heard by VietASR: ViVút Pro missed 2.27% of the syllables, ViVút 1.0 1.98%, ZeroTTS 2.63%. A reading failed in 1.5, 0.5 and 3.9 of 1,000 clips.
- Both recognition models also helped to sort the training data, so the results may favour ViVút Pro.
- Blind pairs, one listener who belongs to the project. The published model in a mood against ViVút 1.0 in the same one: 6 to 0; against the version of the tests that follow: 7 equal, 1 for the earlier. Earlier versions of this model: sentences with both languages against ViVút 1.0 7 to 0 (1 equal), against ZeroTTS 5 to 1 (2 equal); Vietnamese sentences against ViVút 1.0 4 to 1 (1 equal), against ZeroTTS 2 to 1 (5 equal).
- Work for one second of speech, one thread of an Intel Core i7-13700F that had other things to do as well: 9.6 ms, ViVút 1.0 5.0 ms.

## Limits

- For plain Vietnamese, ViVút 1.0 is the clearer one and needs half the work.
- It is a chance reading: one or two in a thousand are odd. Listen to what will be played often, and keep the file.
- Moods are experimental: when the words give no hint, a listener could not tell them by the voice (1 of 6). No other languages, no singing, no cloning of voices.
- Do not use it to imitate real people or to deceive, and tell listeners that the voice is synthetic where this matters to them.

## Where it comes from

- **The voices:** learnt from speech that was generated with four built-in voices of [ZeroTTS](https://huggingface.co/zeroweight-ai/ZeroTTS) 0.1.5 by ZeroWeight AI, MIT licence. Its makers confirmed on 6 November 2026 that these voices may be used commercially and are not those of real people. They have not published
  what ZeroTTS was trained on. The reader has learnt from nothing else.
- **The network that makes the sound** began with the weights of [ViVut-1.0](https://huggingface.co/qtoan23/ViVut-1.0), which come from [Chotu-TTS v0.3](https://huggingface.co/KingNish/Chotu-TTS-v0.3) by KingNish and speech of [VieNeu-TTS v3 Turbo](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo) by Phạm Nguyễn Ngọc Bảo, both Apache 2.0.
- The laughs, sighs, breaths and hums were generated with VieNeu-TTS v3 Turbo in the likeness of the four voices, some of them with ZeroTTS itself.

Licence: Apache 2.0, also for commercial use. See `LICENSE` and `NOTICE`.
