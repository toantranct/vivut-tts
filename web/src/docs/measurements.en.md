---
title: Measurements
description: Clarity and speed of ViVút compared with other Vietnamese speech systems, accuracy of text normalization and a listening test, with methods and dates.
---
# Measurements

This page compares the clarity and speed of ViVút with other Vietnamese speech systems. The measurements were made on {{date}}. The programs are in the [repository]({{repository}}).

All tables below are about the light edition. ViVút Pro was measured separately, see [ViVút Pro](#pro).

## Clarity {#clarity}

Method:

1. Every system reads the same {{n.clarity.sentences}} sentences, which are not in the training data of ViVút. ViVút reads them in all four voices.
2. A speech recognition model transcribes the audio.
3. The original text and the transcript are converted to phonemes and compared. Two spellings with the same pronunciation do not count as an error.

The tables show the share of misrecognized syllables. Lower is clearer. The thin lines are {{n.clarity.confidence}}% confidence intervals. In the column with noise, the noise is as loud as the voice.

### Recognized by Whisper large-v3

{{chart:whisper}}

### Recognized by PhoWhisper medium

{{chart:pho}}

### Notes on the results

- **Both recognition models were used in making ViVút.** They removed misread sentences from the training data, and PhoWhisper helped to choose the version of the model. The results may therefore favour ViVút. The {{n.clarity.sentences}} test sentences were used for neither.
- Clarity is not naturalness. A small model can be recognized better than the model that created its training data, because it reads every sentence in the most common way.
- The input text was already written out in words. Reading of numbers and abbreviations is measured separately, see [Text normalization](#text).
- Systems with fewer voices read all sentences with the voices they have.

Compared sentence by sentence, the difference to these systems is within the margin of error of at least one of the two recognition models:

| Condition | Systems |
|---|---|
| Quiet | {{equal:any:quiet}} |
| Noise | {{equal:any:noise}} |

## Speed {#speed}

Every system reads the same {{n.speed.sentences}} sentences, from short to long, on the same Linux virtual machine of GitHub. The systems take turns after each sentence, so the load of the computer affects all of them alike. Each sentence is read three times and the fastest run counts. The table shows the median of the sentences.

All systems are limited to **one CPU thread**. The other systems get faster with more threads. Systems with an ONNX version run on the same release of ONNX Runtime, and sanoTTS runs with the NumPy program of its own project.

Systems without streaming have to finish the whole sentence before there is any audio, so their first audio comes later.

{{speed}}

The page [System requirements](/docs/devices/) has a button that measures the speed on your device.

### Repeated on GitHub's machines {#github}

The measurement above was repeated on the other kinds of virtual machines of GitHub. The program [benchmarks/speed/systems.py]({{repository}}/blob/main/benchmarks/speed/systems.py) installs each system from its public source and measures it on each machine.

{{github:machines}}

The next table shows the speed as a multiple of real time. {{github:rank}}

{{github:speed}}

Time until the first audio, in milliseconds:

{{github:first}}

To measure on your own machine, install [uv](https://docs.astral.sh/uv/) and run these commands. The program downloads about 2 GB of models.

```sh
git clone {{repository}}
cd vivut-tts
python benchmarks/speed/systems.py
```

## Text normalization {#text}

The test set has {{n.text.of}} sentences in {{n.text.categories}} categories: numbers, money, dates and times, phone numbers, addresses, units, abbreviations, chat messages and others. A sentence counts as correct only if every word is right. Each program ran only **once** on this set, on {{date}}.

{{texts}}

Conditions:

- The project wrote this test set itself. The rules of ViVút were improved with {{n.text.development}} sentences of the same kind, which the other programs have never seen, so the results favour ViVút.
- Every sentence contains something to normalize, and all categories have the same number of sentences. This is not the share of correct sentences in ordinary text.
- The answers were written before the run. No linguist has checked them yet.
- vinorm, NeMo and soe-vinorm have not been measured.

The results for each category, the scoring program and the reasons for the three missing programs are in [benchmarks/text]({{repository}}/tree/main/benchmarks/text). The page [Text normalization](/docs/text/) has examples.

## Listening test {#listening}

Recognition models measure clarity, not naturalness. Automatic scores for naturalness are not reliable for Vietnamese yet, so this page does not include any.

Both listening tests had the same **one listener, who belongs to the project**. The listener compared 18 pairs of sentences, 13 in the first test and 5 with ZeroTTS in the second, without knowing the names of the systems, and chose the one that sounds more like a person:

| System compared with ViVút | ViVút chosen | No difference | Other system chosen |
|---|---|---|---|
| VieNeu-TTS v3 Turbo, the model that created the training data of ViVút | {{n.listening.ours}} | {{n.listening.equal}} | {{n.listening.teacher}} |
| VoxCPM2 | 1 | 3 | 0 |
| ZeroTTS | {{n.listening.zero.ours}} | {{n.listening.zero.equal}} | {{n.listening.zero.theirs}} |
| tiny-voca-vi 0.2.1 | 0 | 1 | 0 |
| Piper, vais1000 medium | 1 | 0 | 0 |

The second test also compared ZeroTTS with VieNeu-TTS v3 Turbo in 6 pairs: the listener chose ZeroTTS 4 times, heard no difference 2 times and chose VieNeu-TTS 0 times. ZeroTTS needed 6 to 34% less time for the sentences of this test, which may be part of the reason.

One listener and so few sentences do not allow a conclusion.

For moods, the same listener recognized {{n.moods.heard}} of {{n.moods.of}} sentences. Guessing gives about {{n.moods.guess}}, so moods are marked as experimental.

## ViVút Pro {#pro}

[ViVút Pro](/docs/pro/) was measured on {{pro_date}}. Whisper large-v3 transcribed {{n.pro.mixed.sentences}} sentences with both Vietnamese and English in them. The table shows the share of misheard words:

| Edition | Vietnamese words | English words |
|---|---|---|
| ViVút Pro | {{n.pro.mixed.vietnamese.pro:1}}% | {{n.pro.mixed.english.pro:1}}% |
| Light edition | {{n.pro.mixed.vietnamese.light:1}}% | {{n.pro.mixed.english.light:1}}% |

**For text in Vietnamese only, the light edition is the clearer one.** On one CPU thread of an {{n.pro.work.cpu}}, the light edition takes {{n.pro.work.light:1}} ms to create one second of audio, and ViVút Pro takes {{n.pro.work.pro:1}} ms.

Whisper also helped to sort the training data, so the results may favour ViVút Pro. The conditions, a listening test with only one listener and further numbers are on the page [ViVút Pro](/docs/pro/#measurements).

## Known weaknesses {#weak}

- {{n.hard.failed}} of {{n.hard.of}} difficult sentences are read wrongly, most of them single syllables on their own.
- Of the four voices, Kim Thanh is the least natural compared with the corresponding voice of VieNeu-TTS.
- The light edition always reads the same text with the same parameters in the same way. With ViVút Pro, [every reading is different](/docs/pro/#seed).
