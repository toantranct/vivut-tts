"""``LiveSpeech`` with ViVút Pro: a text of any length, also while it is still being written.

Every sentence is a ``Reading``. It begins as soon as some words are there: the reader sees all words that are certain,
and reads up to two words before the last of them, or to the end if the sentence is complete. When more words have
come, it sees the sentence again as far as it goes now, and reads on from where it is. It knows what it has said,
and nothing of that is ever changed.

Two words more are enough: with them the reader finds lengths and pitch nearly as well as with the whole sentence
(0.04 nats a sound less likely, of 8.2). When there is plenty to hear, it waits for more of them.

Moods, laughs, breaths and pauses are those of style.py. A mood is for whole sentences: a voice that is in the middle of one
only changes after a pause. The pauses between sentences are too short for a breath, so they are longer where the voice
takes one.
"""
from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import replace
from functools import lru_cache
from typing import Any

import numpy as np

from ..text.bilingual import certain_mixed, phonemize_words, split_mixed
from ..text.split import _warn_unknown
from ..text.textnorm_vi import tokenize_ipa, tokens_to_ids
from ..voices import NEUTRAL
from .live import ENOUGH_TOKENS, LiveSpeech, _Sentence
from .reader import Alphabet, Chunk, ReaderBackend, Reading, Wish, part_of, spelled
from .style import _PRIVATE, AROUND, FRAME_RATE, Style, pause_of

# Seconds between two sentences and two paragraphs. The silence at the ends of both adds 0.17, of which the second one begins
# with LEAD. The reader can also read a paragraph in one go, but listeners liked single sentences better.
NEXT_SENTENCE, NEXT_PARAGRAPH, LEAD = 0.1, 0.4, 0.08
# Frames of a chunk. The next one has to be ready before the last one has been played, so a stream grows no
# faster than a slow device can follow.
FIRST, GROWTH, MOST = 16, 2, 160
LEAST = 24  # frames that are worth a chunk when the text comes no faster
# Words that the reader sees beyond the one that it reads: when the listener has little left to hear, usually, and when he has plenty.
HURRY, USUAL, PLENTY = 1, 2, 6
STEP = 3  # words that are worth to look at the sentence again, if nobody knows how much there is left to hear


@lru_cache(maxsize=256)
def _sentences_of(text: str) -> list[str]:
    return split_mixed(text)


@lru_cache(maxsize=1024)
def _read(sentence: str, alphabet: Alphabet) -> tuple[list[int], list[int], list[str]]:
    """The ids of a sentence, where in them every word ends, together with the mark after it, and how each is spelled."""
    text = sentence.rstrip(" ,;:…—")
    if text.rfind("<en>") > text.rfind("</en>"):  # it goes on, perhaps in the middle of English words
        text += "</en>"
    if text and text[-1] not in ".!?":
        text += "."
    said = phonemize_words(text, normalized=True)
    ids, unknown = tokens_to_ids(tokenize_ipa(" ".join(w.sounds for w in said)), alphabet.vocab)
    _warn_unknown(unknown)
    found, words = alphabet.words(ids), spelled([w.text for w in said])
    if len(words) != len(found):
        words = [""] * len(found)  # nobody knows which is which
    return ids, [*(begin for begin, _ in found[1:]), len(ids)][: len(found)], words


def _as_it_is(text: str) -> str:
    """A text whose square brackets are words like all others, with an empty line between its paragraphs. Its lines are
    those of ``read_pieces``."""
    text = "\n".join(_PRIVATE.sub("", text).encode("utf-8", "ignore").decode("utf-8").splitlines())
    text = re.sub(r"(?<=[^\n]{40})\n(?=(\w))", lambda m: " " if m[1].islower() else "\n", text)
    return re.sub(r"\n\s*", "\n\n", text).lstrip()


class LiveReader(LiveSpeech):
    """One text, spoken by ViVút Pro. It is used like ``LiveSpeech``."""

    def __init__(self, backend: Any, voice: str, *, speed: float = 1.0, pitch: float = 0.0, phrasing: float | None = None,
                 pace: float = 0.0, liveliness: float = 0.0, seed: int | None = None, style: Style | None = None,
                 markdown: bool = True, trim: bool = False, whole: bool = False, tagged: bool = True):
        """``phrasing``: the share of the pauses without a mark that is made, None for all. ``pace`` and ``liveliness``
        are what the reader is asked for, in standard deviations of the voice; 0 leaves them to it. ``seed`` decides how
        the text is read; None is another reading every time. ``whole``: every sentence in one chunk. Without ``tagged``
        a text is read as it is, with all that stands in square brackets: see ``wants_style``."""
        self._model: ReaderBackend = backend
        self._seed = int(np.random.SeedSequence().generate_state(1)[0]) if seed is None else seed
        super().__init__(backend, voice, voice_path=backend.voices[voice], speed=speed, pitch=pitch, markdown=markdown,
                         style=replace(style or Style(), seed=self._seed), trim=trim, phrasing=0.0)
        self._pauses = NEXT_SENTENCE, NEXT_PARAGRAPH
        self._who, self._share, self._tagged = voice, 1.0 if phrasing is None else phrasing, tagged
        self._asked = pace, liveliness, pitch
        self._wishes: dict[str, Wish] = {}  # for every mood
        self._count_readings = 0
        self._size = float("inf") if whole else FIRST
        self._reading: Reading | None = None
        self._first = -1  # the number of the first word of the sentence that is being read
        self._from = 0  # and with which of its words the reading began
        self._told_reader: tuple = ()  # what the reader has seen of it
        self._forced: set[int] = set()  # words of it after which the voice pauses although there is no mark
        self._before: float | None = None  # silence before the next words, in seconds, if there is to be some
        self._given = 0  # words of the reading that have been spoken
        self._tail = 0.0  # seconds of silence at the end of what has been spoken

    # How a text is read

    def _check(self, voice: str) -> None:
        pass

    def _marked(self, text: str | None = None) -> str:
        return super()._marked(text) if self._tagged else _as_it_is(self._text if text is None else text)

    def _certain(self, text: str) -> int:
        return certain_mixed(text)

    def _split(self, text: str) -> list[str]:
        return _sentences_of(text)

    def _tokens(self, sentence: str) -> tuple[list[int], list[int]]:
        return _read(sentence, self._model.alphabet)[:2]

    def _said_for(self, sentence: str) -> int:
        return len(self._tokens(sentence)[1])

    def _wish(self, mood: str) -> Wish:
        mood = mood if mood != NEUTRAL and mood in self.tags.moods else ""
        if mood not in self._wishes:
            self._wishes[mood] = self._model.wish(self._who, *self._asked, mood, self._manner.style.strength)
        return self._wishes[mood]

    @property
    def _read_words(self) -> int:
        if (reading := self._reading) is None:
            return self._words
        # Where the voice has paused already, it can also stay silent.
        return self._first + self._from + reading.words_drawn - reading.pauses

    # From words to sound

    def _until(self, s: _Sentence, n: int) -> _Sentence:
        """The sentence with a pause after ``n`` words. Those behind them stay, so that the reader sees them."""
        return s if s.complete and n == len(s.ends) else s._replace(stop=n)

    def _say(self, s: _Sentence, said: int) -> Iterator[np.ndarray]:
        """The rest of a sentence of which so many words have been spoken, as far as it is certain."""
        first = self._words - said
        rest = s.ids[s.ends[said - 1] if said else 0 :]
        if self._stopped and not (s.complete or s.stop or len(rest) >= ENOUGH_TOKENS or not self._commas.isdisjoint(rest)):
            return
        after_sound = self._sound_end == self.made
        if self._first != first:
            self._first, self._from, self._reading, self._forced = first, 0, None, set()
            self._before = self._rest - LEAD if after_sound else s.pause
        elif after_sound and self._before is None:
            self._before = self._rest - (0.0 if said else LEAD)
        if (reading := self._reading) is not None and (wish := self._wish(s.mood)) is not reading.wish:
            if not self._from and not reading.score.spoken:  # nobody has heard it, so it begins again
                self._reading, self._count_readings = None, self._count_readings - 1
            elif self._stopped or after_sound:
                reading.ask(wish)
                self._told_reader = ()
        self._stopped = False
        a, words = self._model.alphabet, _read(s.text, self._model.alphabet)[2]
        ids = list(s.ids) if s.complete else [*s.ids, a.space]
        spans = a.words(ids)
        if s.stop:
            self._forced.add(s.stop - 1)
        for k in self._forced:
            if k < len(spans) and ids[spans[k][1]] == a.space:
                ids[spans[k][1]] = a.comma
        while self._from < (s.stop or len(spans)):
            if not (yield from self._go_on(s, ids, spans, words)):
                return

    def _go_on(self, s: _Sentence, ids: list[int], spans: list[tuple[int, int]], words: list[str]) -> Any:
        """Read on, up to the end of a part of at most ``LONGEST`` units. Whether that has come."""
        begin, reading, known = self._from, self._reading, len(spans)
        drawn = 0 if reading is None else reading.words_drawn
        end = part_of(ids, self._model.alphabet, begin, begin + drawn)
        closed = end < known or s.complete
        stop = bool(s.stop) and (s.stop < end or s.stop == end and not closed)
        ahead = HURRY if self._hurry else PLENTY if self._plenty else USUAL
        until = s.stop - begin if stop else end - begin if closed else end - begin - ahead
        step = 1 if stop or closed or self._hurry or not self.made or self._followed and not self._plenty else STEP
        if reading is None:
            if until < step:
                return False
            random = np.random.default_rng([self._seed, self._count_readings])
            reading = self._reading = Reading(self._model, self._who, self._wish(s.mood), random, self._share, self.speed)
            self._count_readings += 1
            self._given, self._told_reader = 0, ()
        yield from self._chunks(reading)  # what is left if nobody has asked for it
        if until >= drawn + step or closed and not reading.score.complete:
            if (news := (end, closed, len(self._forced))) != self._told_reader:
                own = ids[spans[begin][0] : spans[end][0] if end < known else len(ids) - s.complete]
                reading.know([0, *own, *[0] * closed], words[begin:end] if len(words) == known else [], closed)
                self._told_reader = news
            last = reading.unit_after(until) if stop or not closed else reading.known
            pause = last - 1 if stop else -1  # the boundary at which the voice has to pause
            while reading.score.done < last:
                if reading.score.done == pause:
                    reading.draw_pause(self._most(s))
                else:
                    reading.draw(pause if stop else last)
                yield from self._chunks(reading)
        if stop:
            yield from self._chunks(reading, stop=True)
        elif not closed and not self._plenty:
            yield from self._chunks(reading, least=LEAST if self.made else FIRST)
        if not reading.score.complete:
            return False
        self._reading, self._from = None, end
        return True

    @staticmethod
    def _most(s: _Sentence) -> int | None:
        """The frames of a pause that the text asks for, None if it is up to the reader."""
        asked = [pause_of(name) for k, name in s.sounds if k == s.stop]
        seconds = [a for a in asked if a is not None]
        return round(FRAME_RATE * sum(seconds)) if seconds and len(seconds) == len(asked) else None

    def _chunks(self, reading: Reading, least: float | None = None, stop: bool = False) -> Iterator[np.ndarray]:
        while said := reading.say(self._size, least, stop):
            if self._before is not None and self._sound_end != self.made and (breath := self._manner.breath()) is not None:
                self._wait(max(self._before / reading.wish.faster - len(breath) / self.backend.sample_rate, 0.0))
                self._before = 0.0
                yield self._out(breath, 0)
            yield self._give(reading, *said)

    def _give(self, reading: Reading, chunk: Chunk, audio: np.ndarray) -> np.ndarray:
        tokens, lengths = chunk.tokens[: chunk.spoken], chunk.lengths[: chunk.spoken]
        if self._before is not None:
            self._wait(self._before / reading.wish.faster)
            self._before = None
        self._size = min(self._size * GROWTH, max(MOST, self._size))
        silent = 0
        for token, frames in zip(reversed(tokens), reversed(lengths)):
            if token not in self._model.alphabet.between:
                self._tail = 0.0
                break
            silent += frames
        self._tail += silent / FRAME_RATE
        words = reading.score.words_spoken - self._given
        self._given += words
        self._saying = tokens, lengths
        return self._out(audio, words, speech=True)

    def _play(self, name: str, s: _Sentence, k: int) -> np.ndarray:
        """A sound or a pause after ``k`` words of a sentence. A pause is as long as it says: with the silence that is
        there already, and with that at the beginning of the next sentence."""
        inside, again = k and not (s.complete and k == len(s.ends)), self._sound_end == self.made and self.made > 0
        silent = 0.0 if again or not self.made else self._tail
        if (seconds := pause_of(name)) is not None:
            counted = again and self._rest <= LEAD  # the silence of the next beginning, by the pause before this one
            seconds -= silent + (0.0 if inside or counted else LEAD)
            wait, self._rest = 0.0, 0.0 if inside else LEAD  # nothing comes on top of it
            sound = np.zeros(round(max(seconds, 0.0) * self.backend.sample_rate), np.float32)
        else:
            before, self._rest = next(v for kind, v in AROUND.items() if name.startswith(kind))
            wait, sound = before - silent, self._manner.sound(name)
        self._wait(max(wait, 0.0))
        self._sounds += 1
        self._trim, self._before = False, None
        audio = self._out(sound, 0)
        self._sound_end, self._paused = self.made, self._words
        return audio
