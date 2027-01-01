# How ViVút works

Text becomes sound in three steps. Each of them is small, and each works on a stream. This is the light edition; [ViVút Pro](pro.md) has a second network that decides
how a sentence is read, and the third step in common with it.

## 1. From writing to sounds

The text frontend spells out numbers, dates, units and abbreviations ("1,5tr" -> "một triệu rưỡi"), splits the text into sentences and turns every
syllable into at most five tokens, always in the same order:

    [initial] [w] <tone> vowel [-final]        "toàn" -> t w <huyền> a -n

The tone comes before the vowel, because the network looks only a few tokens ahead when it streams, and the whole rhyme has to know its tone. Every
syllable has a tone, also the level one, and syllables that end in p, t, c or ch have rising and heavy tones of their own: they really sound different.
English words use the English sounds that the model knows.

## 2. From sounds to a plan of the voice

The predictor (459,000 weights) is a pair of small transformers with a limited view, each used four times in a loop. The first decides how long every sound
lasts. The second goes through time in steps of 12.5 milliseconds and predicts the pitch, whether the voice sounds, the shape of the spectrum, the breath
noise and the loudness.

## 3. From the plan to the wave

The vocoder (445,000 weights) is not a black box that paints a waveform. A small network corrects the plan, then classical signal processing makes the
sound: pulses of the glottis with exactly the predicted pitch, noise for breath and consonants, a filter for the mouth. That is why it is so small and
fast, and why it needs no graphics card. Two details matter for the ear: the pitch glides through each frame instead of jumping from one to the next, and
the noise is one continuous stream.

## Voices and moods

A voice is a vector of 224 numbers that is handed to the model from outside, so another voice costs one kilobyte and no time. A mood of a voice is a second
such vector plus six numbers for how bright it sounds; at run time the difference to the neutral voice is added with the strength you choose. Laughs, sighs
and breaths are short clips of the same voice, made by the teacher, and put between the words.

## How it learnt to speak

It learnt from a much larger model, VieNeu-TTS v3 Turbo, which read 59 hours of Vietnamese for it: prose, conversation, single words, moods. Every
reading was checked by speech recognizers, wrong ones were read again, and syllables that the teacher itself said wrongly were masked. Then a chain of
losses: pitch, length and spectrum first, later the wave itself, judged by discriminators and by a small phoneme recognizer that insists on clear sounds
and tones. The numbers in [evaluation.md](evaluation.md) come from two other recognizers, Whisper large-v3 and PhoWhisper. No loss came from them, but they did the checking of the
readings above, so they are not neutral judges; evaluation.md says what that means.

More: [training.md](training.md).
