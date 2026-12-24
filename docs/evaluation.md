# How ViVut-1.0 was measured

24 December 2026. Clarity was measured on one Windows machine (Core i7-13700F, RTX 4070 Ti SUPER) with `training/vi/evaluate.py`, speed on a machine of GitHub with `benchmarks/speed/systems.py`.

**These are machines listening, not people.** They tell whether words can be understood. They do not tell whether a voice is pleasant or natural, and no listening
test with many people has been made yet.

## Understood correctly?

60 sentences that no model of ours has seen, read by every system; ViVut-1.0 (package 1.0 with its default settings) read them in all four voices, 240 clips. Two recognizers, Whisper large-v3 and PhoWhisper medium,
wrote down what they heard. Both the text and the transcript are turned into sounds before they are compared, so another spelling of the same sound is
no mistake. Differences that belong to southern speech are not counted against southern voices. In brackets: 95 % confidence intervals. Noise is added as loud as the voice (0 dB).

| Syllables misheard, % | Whisper, quiet | Whisper, noise | PhoWhisper, quiet | PhoWhisper, noise |
|---|---|---|---|---|
| **ViVut-1.0** (0.9 M weights) | **1.7** [0.9–2.5] | **7.6** [6.1–9.1] | **0.2** [0.05–0.4] | **5.4** [4.1–7.1] |
| VieNeu-TTS v3 Turbo on a GPU, our teacher | 2.7 [1.8–3.6] | 12.6 [9.9–15.8] | 1.0 [0.7–1.4] | 6.9 [5.6–8.2] |
| VieNeu-TTS v3 Turbo, int8 | 2.5 [1.4–3.6] | 12.4 [9.1–16.2] | 0.8 [0.3–1.3] | 6.0 [3.9–8.0] |
| VieNeu-TTS v3 Nano | 2.7 [1.5–4.0] | 9.3 [6.3–12.6] | 1.3 [0.6–2.2] | 5.3 [3.6–6.9] |
| tiny-voca-vi 0.2.1 (4.8 M) | 1.7 [0.6–3.0] | 10.7 [7.6–14.0] | 1.8 [0.5–3.5] | 6.3 [4.0–8.9] |
| tiny-voca-vi 0.2.4 (4.8 M) | 2.2 [1.1–3.5] | 16.7 [12.2–21.2] | 0.6 [0.1–1.2] | 9.3 [6.6–12.2] |
| VoxCPM2, continuing a clip (2 B, GPU) | 3.5 [2.1–5.0] | 9.8 [7.7–12.0] | 1.6 [0.8–2.4] | 6.0 [4.1–8.0] |
| ZeroTTS (202 M) | 2.9 [1.6–4.3] | 11.3 [8.1–15.3] | 1.7 [0.7–2.8] | 6.9 [5.0–8.7] |
| ViFastTts 0.3.5, Ngọc Huyền (19.6 M) | 3.8 [2.5–5.3] | 19.8 [15.9–24.0] | 1.3 [0.6–2.1] | 11.4 [8.7–14.3] |
| Piper, vais1000 medium | 3.9 [2.4–5.5] | 22.1 [18.5–25.9] | 2.0 [1.2–2.8] | 14.2 [11.2–17.7] |
| Meta MMS-TTS, vie | 10.7 [8.5–13.1] | 20.4 [16.7–23.9] | 6.9 [5.0–8.8] | 16.7 [13.3–20.6] |

How to read it fairly:

- **The two recognizers are no strangers to ViVút.** Before the training they sorted out clips that the teacher had misread, and PhoWhisper helped to choose between versions of the
  model, with other sentences. So they may favour ViVút. The 60 sentences were used neither for the training nor for a choice.
- Systems are compared sentence by sentence: the 95 % interval of the difference on the sentences that both read. ViVut-1.0 is clearer than VieNeu-TTS v3 Turbo on a GPU, ViFastTts, Piper and MMS-TTS with both
  recognizers, in quiet and in noise. For the others it is **not certain**, because at least one interval contains zero: in quiet against VieNeu-TTS v3 Nano, tiny-voca-vi 0.2.1 and 0.2.4 and ZeroTTS; in noise against
  VieNeu-TTS v3 Turbo int8, VieNeu-TTS v3 Nano, tiny-voca-vi 0.2.1, ZeroTTS and VoxCPM2 continuing a clip.
- All transcripts were counted on the same day with the same rules for numbers, because recognizers write "2 phần 3" where the text has words.
- A tiny model can be *easier* for a recognizer than its teacher: it says every sentence in the most ordinary way. That is a strength for
  announcements and assistants, and not the same as a lively voice.
- All systems got the numbers already written as words. How well a system reads "15/3" is a question of its own, see `benchmarks/text`.
- Systems with fewer voices read all sentences with the voice they have.

## Speed

One machine for all systems: GitHub's `ubuntu-latest` (Intel Xeon 6973P-C), one processor thread, 12 sentences with the systems in turns, the best of three runs of every sentence, then the middle of the sentences.

| One thread | Times real time | Work per second of speech | First sound | Memory | Model files | Runs on |
|---|---|---|---|---|---|---|
| sanoTTS vi-nano | 207 | 0.005 s | 2.0 ms | 151 MB | 0.2 MB | NumPy |
| **ViVut-1.0**, Python | 190 | 0.005 s | 5.3 ms | 159 MB | 3.8 MB | ONNX Runtime |
| **ViVut-1.0-Nano**, JavaScript in Node | 177 | 0.006 s | 2.7 ms | 102 MB | 1.1 MB | JavaScript + WebAssembly |
| tiny-voca-vi 0.2.4 | 95 | 0.011 s | 46 ms \* | 186 MB | 14.3 MB | ONNX Runtime |
| tiny-voca-vi 0.2.1 | 94 | 0.011 s | 44 ms \* | 203 MB | 14.3 MB | ONNX Runtime |
| ViFastTts 0.3.5 | 44 | 0.023 s | 86 ms \* | 294 MB | 86 MB | ONNX Runtime |
| sanoTTS vi | 22 | 0.046 s | 16 ms | 168 MB | 3.1 MB | NumPy |
| Piper vais1000 medium | 16 | 0.061 s | 209 ms \* | 371 MB | 63 MB | ONNX Runtime |
| Meta MMS-TTS | 3.1 | 0.319 s | 1,830 ms \* | 1,239 MB | 145 MB | PyTorch |
| VieNeu-TTS v3 Nano | 3.0 | 0.334 s | 1,444 ms \* | 675 MB | 282 MB | ONNX Runtime |
| VieNeu-TTS v3 Turbo int8 | 2.2 | 0.460 s | 220 ms | 945 MB | 211 MB | ONNX Runtime |
| ZeroTTS 0.1.5 | 0.8 | 1.286 s | 189 ms | 1,822 MB | 900 MB | ONNX Runtime |

\* Cannot stream inside a sentence: the time for all of it. The others were timed while they stream. VoxCPM2 (2 billion weights) was only used on a GPU and is not in the table.

The same comparison also ran on GitHub's Windows, macOS (Apple silicon and Intel) and ARM Linux machines; the numbers are on [vivut.org](https://vivut.org/en/docs/measurements/). GitHub gives out different processors from run to run, so compare only within one run. The faster of the two ViVút packages was first or second on every machine. sanoTTS vi-nano, faster on the machine above, is also
much smaller; in noise 32.8 % of its syllables are misheard, against 7.6 % for ViVút.

## Moods

A small program that only sees pitch, pace, loudness and brightness, and never met the voice or the sentence before, names the mood correctly in 54 % of the
cases (guessing: 14 %, the teacher's own acting: 56 %). It often confuses cheerful with surprised, and sad with caring. Every clip is still
recognized as the same person. Words are not misheard more often.

**People do not hear them.** In a blind test on 24 December 2026 a Vietnamese listener, who belongs to the project, named the mood of 5 out of 22 clips; guessing gives about 4. That is why moods are
called experimental, and a reminder of what machine scores are worth.

## A person's ear on naturalness

The same listener, who belongs to the project, compared 18 pairs of the same sentence without knowing which was which, 13 in a first test and 5, all with ZeroTTS, in a second one on 24 December 2026:

| Which sounds more human? | ViVút | equal | the other |
|---|---|---|---|
| VieNeu-TTS v3 Turbo, the teacher | 0 | 2 | 4 |
| VoxCPM2 | 1 | 3 | 0 |
| ZeroTTS | 0 | 0 | 6 |
| tiny-voca-vi 0.2.1 | 0 | 1 | 0 |
| Piper, vais1000 medium | 1 | 0 | 0 |

The second test also compared ZeroTTS with VieNeu-TTS v3 Turbo in 6 pairs: ZeroTTS was preferred 4 times, 2 were equal, VieNeu-TTS was never preferred. ZeroTTS needed 6 to 34 % less time for the sentences of this test, which may be part of it.

One listener and few pairs: a hint and no proof. In another part of the first test, pauses in long sentences that the text does not show were preferred 4 times out of 4; they are on by default since then.

## Known weaknesses

- 7 of 307 deliberately hard cases fail, mostly single syllables without a sentence around them.
- Kim Thanh sounds least natural of the four, compared with her teacher.
- Two readings of the same text are identical.
