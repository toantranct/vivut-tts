"""From lines to sound: voices, moods, speeds, pauses and levels, joined to one piece."""

from __future__ import annotations

import re
import threading
import unicodedata
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from typing import Any, NamedTuple

import numpy as np

from vivut import ViVut, Word

from .encode import Encoder, Resampler, louder, stretch
from .errors import Refused
from .names import MODELS, Names
from .ssml import LONGEST_TAG, Line, pause_tag

# Seconds of silence between two lines, as between two sentences of a text, and for how long the voice is silent by itself
# where a line ends and the next begins.
SILENCE = {"light": (0.35, 0.2), "pro": (0.1, 0.17)}
SLOWEST, FASTEST = 0.5, 2.0  # what the model can do; beyond that its sound is stretched
SPEEDS = 0.25, 4.0  # what can be asked for, also by elements of SSML inside of each other
SOFTEST, LOUDEST = -96.0, 16.0  # dB
LOWEST, HIGHEST = -10.0, 10.0  # semitones for which it has been measured that the words stay clear
_PAUSE = re.compile(r"\[nghỉ (\d{1,9})ms\]")  # as ssml.pause_tag writes it


def _length(pause: re.Match[str]) -> float:
    """Seconds of a pause, which people can have written, too."""
    return min(int(pause[1]), LONGEST_TAG) / 1000


class Moment(NamedTuple):
    """When a <mark> of SSML is reached."""

    name: str
    seconds: float


def moments_of(line: Line, words: Iterable[Word], before: float) -> Iterator[Moment]:
    """When the marks of a line are reached. ``before`` is where the sound ended that came before the line.

    A mark goes with the next word. Where a pause follows it, that is the end of the last word.
    """
    text = unicodedata.normalize("NFC", line.text)
    plain = re.sub(r"\[[^\[\]]*\]", lambda tag: " " * len(tag[0]), text)
    at, places = 0, [(0, before, before)]  # where a word begins in the text, when it begins and when it ends
    for word in words:
        letters = re.search(r"\w+", word.text)
        if letters and (found := re.compile(rf"(?<!\w){re.escape(letters[0])}").search(plain, at)):
            at = found.end()
            places.append((found.start(), word.start, word.end))
    for characters, name in line.marks:
        here = len(unicodedata.normalize("NFC", line.text[:characters]))
        n = max(i for i, place in enumerate(places) if i == 0 or place[0] < here)
        if n + 1 < len(places) and not _PAUSE.search(text, here, places[n + 1][0]):
            seconds = places[n + 1][1]
        else:
            seconds = places[n][2] + sum(map(_length, _PAUSE.finditer(text, places[n][0], here)))
        yield Moment(name, round(seconds, 3))


def clean(text: str) -> str:
    """Text as it can be written in UTF-8: without halves of characters."""
    return text.encode("utf-8", "ignore").decode("utf-8")


def check_script(text: str, field: str | None = None) -> None:
    """Refuse a text that is mostly in other letters: they would only be left out."""
    letters = [ord(c) for c in text if c.isalpha()]
    foreign = sum(c > 0x24F and not 0x1E00 <= c <= 0x1EFF for c in letters)
    if 2 * foreign > len(letters):
        raise Refused(
            "invalid",
            "ViVút speaks Vietnamese. This text is mostly written in letters that it cannot read.",
            field=field,
            code="unsupported_language",
        )


class Speaker:
    def __init__(self, tts: ViVut):
        self.tts, self.rate, edition = tts, tts.sample_rate, getattr(tts, "edition", "light")
        self.pro, self.model = edition == "pro", MODELS[edition]
        self.between, self.own = SILENCE[edition]
        self.names = Names(tts.voices)
        self.voice = self.names.find(str(getattr(tts, "voice", ""))) or tts.voices[0]

    def line(self, text: str = "", **how: object) -> Line:
        """A line in the usual voice."""
        return Line(clean(text), self.voice)._replace(**how)  # type: ignore[arg-type]

    def say(
        self, lines: Sequence[Line], stopped: threading.Event, moments: list[Moment] | None = None
    ) -> Generator[np.ndarray, None, None]:
        """The sound of the lines, float32 at 24 kHz. ``moments`` gets the times of their marks."""
        made = 0  # samples
        asked: float | None = None  # silence that the text wants before the next words, in seconds

        def silence(length: float) -> np.ndarray:
            nonlocal made
            n = round(max(length, 0.0) * self.rate)
            made += n
            return np.zeros(n, np.float32)

        for line in lines:
            line = line._replace(
                speed=min(max(line.speed, SPEEDS[0]), SPEEDS[1]), db=min(max(line.db, SOFTEST), LOUDEST)
            )
            text, before = line.text, made / self.rate + (asked or 0.0)
            while m := _PAUSE.match(start := text.lstrip()):
                asked, text = (asked or 0.0) + _length(m), start[m.end() :].lstrip()
            after: float | None = None
            while (end := text.rstrip()).endswith("]") and (m := _PAUSE.fullmatch(end, end.rfind("["))):
                after, text = (after or 0.0) + _length(m), end[: m.start()].rstrip()
            if not text and not line.beep:
                if moments is not None:
                    moments.extend(moments_of(line, (), before))
                continue
            if asked is not None:
                gap = silence(asked - (self.own if made else 0.0))
            else:
                gap = silence(
                    0.0 if line.joined or not made else self.between / min(max(line.speed, SLOWEST), FASTEST)
                )
            if len(gap):
                yield gap
            asked, begin = after, made / self.rate
            words: list[Word] | None = [] if line.marks and moments is not None else None
            for chunk in self._beep(line) if line.beep else self._speech(line._replace(text=text), begin, words):
                if stopped.is_set():
                    return
                made += len(chunk)
                yield louder(chunk, line.db)
            if words is not None and moments is not None:
                moments.extend(moments_of(line, words, before))
        if asked is not None and len(gap := silence(asked - self.own / 2)):
            yield gap
        if not made:
            yield silence(0.1)  # nothing in the text can be read: "...", "👍"

    def _speech(self, line: Line, begin: float, words: list[Word] | None) -> Iterator[np.ndarray]:
        """``words`` gets every word and its time, if the line begins at ``begin``."""
        speed = min(max(line.speed, SLOWEST), FASTEST)
        mood = line.mood if line.mood in line.voice.moods else None  # a style of SSML that this model does not have
        wishes: dict[str, Any] = dict(line.wishes)
        live = self.tts.live(
            voice=line.voice, mood=mood, speed=speed, pitch=min(max(line.pitch, LOWEST), HIGHEST), **wishes
        )
        factor = line.speed / speed
        if abs(factor - 1) < 0.001:
            yield from live.finish(line.text)
        else:  # a pause of two seconds has to be one after the stretching
            text = _PAUSE.sub(lambda m: f" {pause_tag(_length(m) * factor)} ", line.text)
            yield from stretch(live.finish(text), factor, self.rate)
        if words is not None:
            words += [Word(w.text, begin + w.start / factor, begin + w.end / factor) for w in live.words]

    def _beep(self, line: Line) -> Iterator[np.ndarray]:
        """A tone of 1 kHz, as loud as speech, that fades in and out."""
        t = np.arange(round(line.beep * self.rate), dtype=np.float32) / self.rate
        edge = np.minimum(np.minimum(t, t[::-1]) / 0.01, 1.0)
        yield (0.1 * edge * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)


class Counter:
    """How much sound has gone through, for the numbers in answers and in the log."""

    samples = 0

    def count(self, chunks: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
        for chunk in chunks:
            self.samples += len(chunk)
            yield chunk


def kept(chunks: Iterable[np.ndarray], keep: Callable[[int], None], per_second: int) -> Iterator[np.ndarray]:
    """For an answer in one piece: ``keep`` gets the bytes that come together."""
    for chunk in chunks:
        keep(len(chunk) * per_second // 24000)
        yield chunk


def encoded(
    chunks: Iterable[np.ndarray], new: Callable[[], Encoder], source: int = 24000
) -> Generator[bytes, None, None]:
    """The bytes of a sound, by the encoder that ``new`` makes. The first ones are out as soon as they hold some of it."""
    encoder = new()
    rate, waiting = Resampler(source, encoder.rate), b""
    try:
        waiting = encoder.start()
        head = len(waiting)
        for chunk in chunks:
            waiting += encoder.add(rate.add(chunk))
            if len(waiting) > head:
                yield waiting
                waiting, head = b"", 0
        waiting += encoder.add(rate.end()) + encoder.end()
        if waiting:
            yield waiting
    finally:
        encoder.close()
