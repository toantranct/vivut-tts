# ViVút Pro

ViVút has two editions. The light one is what `pip install vivut` brings along and what `ViVut()` uses. ViVút Pro is a second model for the same package:
it reads Vietnamese and English in one text, and it decides for itself how a sentence is read, so a voice rises, slows down and pauses more like a person.

| | ViVút (light) | ViVút Pro |
|---|---|---|
| Model | 3.8 MB, inside the package | 15.4 MB, fetched once when it is first used |
| Languages | Vietnamese; English words approximately | Vietnamese, English, and sentences with both |
| Voices | Mai Anh, Đức Trí, Kim Thanh, Adam | Bảo Trang (female, North), Tiến Đạt (male, North), Kim Oanh (female, South), Gia Huy (male, South) |
| The same text again | the same sound | another reading every time; the same one with a `seed` |
| Laughs, sighs, breaths, pauses | yes | yes |
| Moods | experimental | experimental |
| Word times, subtitles, streaming, server | yes | yes |
| Work for a second of speech, one thread | 5.0 ms | 9.6 ms |

The last line was measured with [benchmarks/speed/python.py](../benchmarks/speed/python.py) on an Intel Core i7-13700F of which other programs used nearly half, both editions one after the other.

## Use

```python
from vivut import ViVut

tts = ViVut(edition="pro")
tts.speak("Chiều nay team mình họp lúc 3h, see you there!").save("hop.wav")

for chunk in tts.stream(answer_of_a_language_model, voice="gia-huy"):
    play(chunk)
```

```
vivut "Họp lúc 3h, see you there!" --edition pro -o hop.wav
vivut voices --edition pro
vivut serve --edition pro
```

Everything that the light edition can do is asked for in the same way, with the same tags: `[cười]`, `[thở dài]`, `[nghỉ 2s]`, `[vui]`. These options are for ViVút Pro only:

| | |
|---|---|
| `seed` | A whole number. The same text, options and seed give the same reading. Without it every reading is a new one, as when a person says something twice. |
| `pace` | -3 to 3: how fast the voice reads by its own choice. A step is about 4% of the time: with 3 a text takes 13% less, with -3 13% more. 0 is what is usual for the voice: Kim Oanh and Gia Huy read a little faster than their teacher, since 1.1.1. |
| `liveliness` | -3 to 3: how much the voice goes up and down. From -3 to 3 the spread of its pitch goes from 22% less to 28% more; the pace stays. |

`speed` (0.5 to 2) stretches what has been read, so use `pace` for a natural hurry and `speed` for an exact factor. `pitch` moves the voice by up to 10 semitones; of the syllables of 120 sentences VietASR missed 1.5% without it, 1.8% with -6, 1.9% with 6, 2.1% with -10 and 2.9% with 10.
`phrasing` is the share of the pauses without a comma that the voice makes: 0 for none of them, 1 (the default) for all.

A seed gives the same reading on the same computer with the same versions of the packages. Another version of ONNX Runtime, another kind of processor or the JavaScript package rounds in
another way, and from the first sound that this changes, the reading is another one. A text that comes piece by piece is also read in another way than one that is given whole. To keep a reading, keep the file.

### In JavaScript

```js
import { ViVut } from 'vivut';

const tts = await ViVut.load({ edition: 'pro' });        // in a web page and on a server
tts.play('Chiều nay team mình họp lúc 3h, see you there!', { voice: 'gia-huy', pace: 1 });
```

```
npx vivut "Họp lúc 3h, see you there!" --edition pro -o hop.wav
npx -y vivut mcp --edition pro                           # for AI assistants, which can then have English read aloud, too
```

The options have the same names. The model for JavaScript is a file of its own, 5.9 MB, with weights of 8 bits; it is fetched, checked and kept in the same way. [js/README.md](../js/README.md#vivút-pro) has the details.

### Moods, laughs and breaths

A mood asks the reader for another manner and makes the sound brighter or darker. In 120 sentences, against the same sentences without a mood:

| Mood | Pitch | Time | Syllables missed by VietASR, 1.5% without a mood |
|---|---|---|---|
| `vui` (happy) | +3.1 semitones | -5% | 1.7% |
| `an-can` (caring) | -1.1 | +11% | 1.4% |
| `buon` (sad) | -1.2 | +22% | 1.4% |
| `ngac-nhien` (surprised) | +3.6 | -3% | 1.7% |
| `gap` (urgent) | +1.6 | -14% | 1.7% |
| `buc` (annoyed) | +1.3 | -7% | 1.6% |

The differences in the last column are within the margin of error. People hear a manner more than a mood: in a blind test with one listener, a voice of ViVút Pro in a mood sounded more natural than one of the light edition in the same mood 6 times out of 6. But of 6 sentences whose words give no hint, the listener named the right mood only once, which is no better than guessing; of 6 whose words fit the mood, all. So moods stay experimental in both editions: use them for words that say the same.
The voices of ViVút Pro pause for so short a time that no breath fits in. With `breaths=True` they wait between two sentences until they have breathed in, 3 to 11 times a minute, depending on the voice. That makes a text 1 to 2% longer.

### On the server

`vivut serve --edition pro`, or `VIVUT_EDITION=pro`. The names of voices of OpenAI and Google belong to voices of the same sex, as before. `POST /v1/audio/speech` and the
WebSocket `/v1/stream` also take `pace`, `liveliness` and `seed`. A request that has no `seed` gets a new reading every time, so give one if answers are cached by their text.

## The files

The first `ViVut(edition="pro")` on a computer fetches 15.4 MB from Hugging Face, checks every file by its SHA-256 and keeps them in the cache of the user:
`%LOCALAPPDATA%\vivut` on Windows, `~/Library/Caches/vivut` on macOS, `~/.cache/vivut` on Linux, or the folder in `VIVUT_CACHE`. After that no network is needed.
Nothing about you or your text is sent. The address and the hashes are in [pro.json](../src/vivut/pro.json); a mirror of Hugging Face can be named in `HF_ENDPOINT`.

For a computer without a network, a container or a server:

```
vivut download pro --to vivut-pro        # where there is a network
```

```python
tts = ViVut(model="vivut-pro")           # anywhere; --model does the same, and VIVUT_MODEL for the server
```

ViVút Pro needs ONNX Runtime 1.20 or later, which every Python from 3.10 on can have. It says so if the version is older.

## While a language model is writing

`tts.stream()` and `tts.live()` take the words as they come. The reader sees all words that are certain and reads up to two words before the last of them, or to
the end of a sentence that is complete. When more words have come it looks at the whole sentence again and reads on. What has been said is never changed, and it remembers all
of it: the length of every sound and the way of the pitch.

- **The first sound** comes when 4 to 6 words are there (5 in most of 272 texts), then after some milliseconds. For a whole text of 5, 15 and 40 words it takes 7, 8 and 10 ms (light edition: 3, 4 and 5 ms).
- **Nothing is lost or said twice.** In 272 texts that came word by word, the voice said exactly the words of the whole text. For 9,428 texts, all 274,772 beginnings were
  checked: in 9,421 of them no word that was called certain was read in another way later. The others are special cases such as "a đang làm j" (chat for "anh") and "Okay, ..." in English.
- **It sounds like the whole text.** 412 texts, read whole and at the pace of a language model with the same random numbers: 14.37 and 14.31 sounds a second, the pitch spreads over 3.19 and
  3.17 semitones, 87.8% and 87.7% of the marks have a pause. Two readings of the same text with other random numbers differ about as much.
- **It is understood as well.** VietASR missed 2.15% of the syllables of 250 sentences when they were read whole and 2.04% when they came live
  (difference -0.11 points, 95% interval -0.34 to +0.11). The light edition: 1.72%.
- **If the text comes more slowly than speech**, the voice pauses where a person would: after a comma, before a word that opens a phrase, not inside of a number. The words take 3% longer then, and
  VietASR missed 2.02% of the syllables.

## How it works

1. **From writing to sounds.** The rules for Vietnamese are those of the light edition. English sentences get their own rules for numbers, dates, money and abbreviations ("at 5 pm", "$20").
   Every word gets a language: how it is spelled, how common it is in both languages, and that a sentence rarely changes between them after every word. Two ways through the sentence are followed, and the likelier
   one wins, so that "do" is Vietnamese in "do anh" and English in "just do it".
2. **The reader** (7.7 million weights). An encoder looks at the whole sentence. Then a decoder goes from sound to sound and draws how long each one lasts, where its pitch goes, and after every word whether the voice pauses there.
   It draws from what a speaker might do, and does not take the average of it: that is why two readings differ, and why the voice is livelier than that of the light edition.
3. **The mouth** (0.9 million weights) is the model of the light edition, taught to follow the pitch of the reader and to say English sounds. The sound itself is made as described in [how-it-works.md](how-it-works.md).

Sentences are read one by one, with 0.1 s of silence between them and 0.4 s between paragraphs. The reader can also read a paragraph in one go, but in a blind test the listener preferred single sentences 3 times, and never the paragraph (1 equal).

## What was measured

31 December 2026. **Read this with care:** one listener, who belongs to the project, few pairs, and, but for the moods, earlier versions of this model. These are hints and no proof. The one that is published was compared with the one of the first two lines on 1 January 2027: 7 pairs equal, 1 for the earlier.

| Which sounds better? Blind pairs | ViVút Pro | equal | the other |
|---|---|---|---|
| Sentences with both languages, against the light edition | 7 | 1 | 0 |
| Sentences with both languages, against ZeroTTS, its teacher | 5 | 2 | 1 |
| Vietnamese sentences, against the light edition | 4 | 1 | 1 |
| Vietnamese sentences, against ZeroTTS | 2 | 5 | 1 |
| Paragraphs, against the light edition | 2 | 0 | 0 |
| Paragraphs, against ZeroTTS | 1 | 1 | 1 |
| Sentences in a mood, against the light edition in the same one | 6 | 0 | 0 |

Machines that listen, on sentences that no model of ours has learnt from. This is the model that is published:

| Words misheard by Whisper large-v3, 240 sentences with both languages | Vietnamese words | English words |
|---|---|---|
| **ViVút Pro** | 3.5% | 3.5% |
| ViVút (light) | 2.9% | 12.4% |
| ZeroTTS 0.1.5, the teacher | 4.1% | 4.8% |

513 Vietnamese sentences in four voices, heard by VietASR: ViVút Pro missed 2.27% of the syllables, the light edition 1.98%, ZeroTTS 2.63%. A reading failed (words that are missed, far too long or too short) in
1.5, 0.5 and 3.9 of 1,000 clips.

Whisper and VietASR also helped to sort the training data: words that they did not hear in the speech of the teacher were left out. So the results may favour ViVút Pro over its teacher.

**So the light edition is still the clearer one for plain Vietnamese**, and it needs half the work. ViVút Pro is for texts with English in them and for listeners who hear the voice for longer.

## Limits

- It is a chance reading. One or two in a thousand can be odd; with another `seed` it is another one. For an announcement that is played a thousand times, listen once and keep the `seed`, or better the file.
- An English word that is also a Vietnamese one can get the wrong language where a sentence changes between them, as "diet" in "He said he was on a diet, thế mà ...".
- Short English words that sound like Vietnamese ones are only understood from the words around them. "team" sounds like "tim" (heart): of 32 readings Whisper understood 18, with the light edition 14.
- No other languages than Vietnamese and English, no singing, no cloning of voices.

## Where it comes from

- The four voices were learnt from speech of [ZeroTTS](https://github.com/zeroweight-ai/ZeroTTS) 0.1.5 by ZeroWeight AI (MIT licence, [weights](https://huggingface.co/zeroweight-ai/ZeroTTS)), made with four of its built-in voices: `baotrang`,
  `tiendat`, `kimoanh` and `giahuy`. The makers of ZeroTTS confirmed on 6 November 2026 that these voices may be used commercially and are not those of real people. They have not published what ZeroTTS was trained on.
  The reader has learnt from nothing else, and only generated speech was used.
- The mouth began with the weights of the light edition, so all that [NOTICE](../NOTICE) says about Chotu-TTS and VieNeu-TTS v3 Turbo is true for it as well.
- The laughs, sighs, breaths, hums and cleared throats were generated with VieNeu-TTS v3 Turbo (Apache License 2.0) in the likeness of the four voices, some of them with ZeroTTS itself.
- The sentences: those of the light edition, and 14,836 new ones and 1,040 paragraphs that were written for this project, many of them with English in them.
