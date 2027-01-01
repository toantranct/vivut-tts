"""How Vietnamese text is said: moods, and sounds and pauses between the words.

A text asks for a mood or a sound with a tag: "[vui] Chào bạn! [cười] Lâu quá rồi." A mood holds
from its sentence to the next mood or to the end of the paragraph, and [bình thường] ends it.
[nghỉ 2s], [nghỉ 300ms] and [nghỉ] are silence at just this place, also in the middle of a sentence,
which goes on after it; [pause 2s] is the same. What a voice can do lies next to its vector
voices/<voice>.bin, and everything is optional:

    <voice>-<mood>.bin  the vector of the voice in a mood
    <voice>-moc.bin     the vector that its moods are compared with, if not that of the voice
    index.json          "colour" in the entries of these two: six numbers that make the voice
                        brighter or darker, which its vector alone cannot do
    sounds.npz          <voice>/<sound>_<n>: some takes of each sound, from slight to strong,
                        24 kHz int16; <voice>/level: the RMS of the speech that they fit to,
                        without its pauses
"""
from __future__ import annotations

import io
import json
import re
import zipfile
from bisect import bisect_right
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ..text.split import without_markup
from ..voices import MOODS, NEUTRAL, SOUNDS, slug
from .breath import breathe

FRAME_RATE = 80
QUIET, LOUD = 1e-5, 1e-4  # the power of a frame is below the first in a pause, mostly above the second in speech
PAUSE = 16  # frames; a shorter silence can be part of a word, and nobody breathes in it
ENOUGH = 1.0  # seconds of a pause that is long enough for every breath
# Seconds of silence before and after a sound, as the voices of the training data leave them, and
# how much of that a sentence has at its own start and end.
AROUND = {"cuoi": (0.25, 0.20), "tho_dai": (0.35, 0.12), "": (0.30, 0.28)}
EDGE = 0.1

_TAG = re.compile(r"\[([^\[\]\n]{1,30})\](?!\()")  # "[...](" is the text of a link
_UNFINISHED = re.compile(r"\[(?:[^\[\]\n.,;:!?\ue000-\uf8ff]{0,30}|\w{4,5} +\d+[.,][\w ]{0,8})$")  # also "[nghỉ 1.5"
_PAUSE_TAG = re.compile(r"(?:nghi|pause)(?:_(\d{1,5}(?:_\d{1,3})?)_?(ms|s|giay)?)?")  # after slug()
USUAL_PAUSE, LONGEST_PAUSE = 0.8, 10.0  # in seconds; what is longer is cut
OWN_PAUSE = 0.2  # what the voice is silent for by itself where a phrase or a sentence ends and the next begins
# While a text is prepared, a private character stands for each tag: Markdown can be removed then.
_PRIVATE = re.compile("[\ue000-\uf8ff\U000f0000-\U0010ffff]")
_FIRST_PAUSE = 0xE100  # the character for a pause of 0 s; the next ones are 0.01 s longer each
_MARK = re.compile("([\ue000-\uf8ff])")
# Not the full stop of an abbreviation ("TS. Lan", "v.v. và").
_STOPS, _QUOTES = ".!?…", "\"'”’)»"
_STOP = re.compile(rf"[{_STOPS}]+[{_QUOTES}]*\s+")
_NEXT_STOP = re.compile(rf"(?<![{_STOPS}]){_STOP.pattern}")
_FULL_STOP = re.compile(r"(?<=[a-zà-ỹđ])(?<!\.\w)\.")

REFERENCE, BREATH = "moc", slug("hít thở")
LABELS = {NEUTRAL: "bình thường", **MOODS, **SOUNDS, "cuoi_nhe": "cười nhẹ", "cuoi_to": "cười to",
          "um": "ừm", "a": "à", "o": "ờ"}


@dataclass(frozen=True)
class Style:
    """What is wanted of a voice. Moods and sounds for which it has no file are left out."""

    mood: str = ""  # of the sentences for which the text has no tag
    strength: float = 1.0  # of all moods: 0 is neutral, 1.5 is exaggerated
    sounds: bool = True  # the recordings for tags such as [cười]
    breaths: bool = False  # in some of the pauses
    seed: int = 0  # of all that is random

    def __post_init__(self) -> None:
        if not 0 <= self.strength <= 1.5:
            raise ValueError(f"The strength of a mood must be between 0 and 1.5, not {self.strength}.")


# Tags


def _pause(tag: str) -> float | None:
    """The seconds of a tag such as "nghỉ 2s", "nghỉ 1,5 giây" or "pause 300ms"; None for all others."""
    m = _PAUSE_TAG.fullmatch(slug(tag))
    if not m:
        return None
    seconds = float(m[1].replace("_", ".")) * (0.001 if m[2] == "ms" else 1) if m[1] else USUAL_PAUSE
    return min(seconds, LONGEST_PAUSE)


def pause_of(name: str) -> float | None:
    """The seconds of a pause by its name among the sounds, None for a recording."""
    return float(name[6:]) if name.startswith("pause ") else None


def _sentence_stops(text: str, start: int = 0) -> Iterator[int]:
    """Where new sentences begin. The marks at the end of one are looked at only once, however many there are."""
    found = _STOP.match(text, start) or _NEXT_STOP.search(text, start)
    while found:
        marks = found[0]
        if marks[0] != "." or any(c in "!?…" for c in marks) or _FULL_STOP.match(text, found.start()):
            yield found.end()
        found = _NEXT_STOP.search(text, found.end())


def _known(tag: str, names: tuple[str, ...]) -> str:
    """The name that is meant by a tag: "vui vẻ" is "vui", and [/vui] ends the mood."""
    name = NEUTRAL if tag.strip().startswith("/") else slug(tag)
    return max((n for n in names if name == n or name.startswith(f"{n}_")), key=len, default="")


def has_tags(text: str) -> bool:
    """Whether a text has tags without any doubt: "[GẤP] Cần bán nhà" is a title, "[a]" an item.

    A sound or a pause may begin with a capital, as phones write it, and what tells seconds is no title."""
    def sure(tag: str) -> bool:
        if _pause(tag) is not None or _known(tag, tuple(SOUNDS)):
            return tag[1:] == tag[1:].lower() or any(c.isdigit() for c in tag)
        return tag == tag.lower() and bool(_known(tag, (NEUTRAL, *MOODS)))

    return any(sure(m[1]) for m in _TAG.finditer(text))


def cleaned(text: str) -> str:
    """A string without Markdown, LaTeX and HTML. Its tags stay, also "[nghỉ 1s][cười]", which could be a link."""
    def apart(m: re.Match) -> str:
        known = _pause(m[1]) is not None or _known(m[1], (NEUTRAL, *MOODS, *SOUNDS))
        return f"{m[0]} " if known and text.startswith("[", m.end()) else m[0]

    return without_markup(_TAG.sub(apart, text) if "][" in text else text)


def without_tags(text: str) -> str:
    """The text without the tags that are heard and not read, for a voice that knows all of them."""
    return drop_marks(Tags((NEUTRAL, *MOODS), tuple(SOUNDS), pauses=True).mark(text)) if has_tags(text) else text


class Segment(NamedTuple):
    """Sentences of one mood."""

    text: str
    mood: str
    sounds: list[tuple[int, str]]  # how many characters of the text come before it, its name


class Tags(NamedTuple):
    """The tags that have an effect. All others are taken out of the text and forgotten."""

    moods: tuple[str, ...] = ()
    sounds: tuple[str, ...] = ()
    pauses: bool = False

    def mark(self, text: str) -> str:
        """The text with a private character for every tag. One that is not finished is left out."""
        names = self.moods + self.sounds

        def character(m: re.Match) -> str:
            if self.pauses and (seconds := _pause(m[1])) is not None:
                return chr(_FIRST_PAUSE + round(100 * seconds))
            name = _known(m[1], names)
            return chr(0xE000 + names.index(name)) if name else " "

        return _UNFINISHED.sub("", _TAG.sub(character, _PRIVATE.sub("", text)))

    def _name(self, mark: str) -> str:
        if (pause := ord(mark) - _FIRST_PAUSE) >= 0:
            return f"pause {pause / 100}"
        return (self.moods + self.sounds)[ord(mark) - 0xE000]

    def spell(self, text: str) -> str:
        """The tags again instead of their marks."""
        def tag(m: re.Match) -> str:
            name = self._name(m[0])
            seconds = pause_of(name)
            return f"[{LABELS.get(name, name)}]" if seconds is None else f"[nghỉ {seconds:g}s]"

        return _MARK.sub(tag, text)

    def segments(self, paragraph: str, mood: str = "") -> list[Segment]:
        """A paragraph with marks, cut where the mood changes and where a sound follows a sentence.

        A mood is for whole sentences: after the first few words it is that of the next sentence.
        """
        text, sounds, out, later = "", [], [], None
        starts = [0]  # of the sentences in the text

        def cut(at: int, new: str) -> None:
            """What comes after ``at`` is a segment of its own."""
            nonlocal text, sounds, mood, later, starts
            if text[:at]:
                out.append(Segment(text[:at], mood, [s for s in sounds if s[0] < at]))
                text, sounds = text[at:], [(i - at, name) for i, name in sounds if i >= at]
                starts = [0, *(s - at for s in starts if s > at)]
            mood, later = new, None

        for i, piece in enumerate(_MARK.split(paragraph)):
            if i % 2 == 0:
                seen = len(text.rstrip())
                known = len(text.rstrip(f"{_STOPS}{_QUOTES} \t\n"))  # what comes after it may change now
                text = _join(text, piece)
                del starts[bisect_right(starts, known, lo=1) :]
                starts += _sentence_stops(text, known)
                if later is not None and (stop := next(_sentence_stops(text, seen), None)):
                    cut(stop, later)
                continue
            name = self._name(piece)
            start = len(text) if text.rstrip().rstrip(_QUOTES).endswith(tuple(_STOPS)) else starts[-1]
            if name in self.sounds or pause_of(name) is not None:
                if start == len(text):
                    cut(start, mood if later is None else later)
                sounds.append((len(text.rstrip()), name))
            elif len(text[start:].split(None, 3)) <= 3:
                cut(start, name)
            else:
                later = name
        return [*out, Segment(text, mood, sounds)]


def _join(before: str, after: str) -> str:
    """Two pieces of a text without the mark that was between them."""
    rest = after.lstrip(" ")
    if rest[:1] and rest[0] in ",.!?;:…":
        return before.rstrip(" ") + rest
    if not before or before[-1].isspace():
        return before + rest
    return before + after if not after or after[0].isspace() else f"{before} {after}"


def drop_marks(text: str) -> str:
    def dropped(paragraph: str) -> str:
        out = ""
        for piece in _MARK.split(paragraph)[::2]:
            out = _join(out, piece)
        return out

    return "\n\n".join(map(dropped, text.split("\n\n")))


# What a voice can do


def load_voice(path: str | Path, dim: int = 224) -> np.ndarray:
    """The vector of a voice, [1, dim]."""
    numbers = np.fromfile(path, dtype=np.float32)
    if numbers.size != dim:
        raise ValueError(f"Voice file {path} has {numbers.size} float32 values, expected {dim}.")
    return numbers.reshape(1, dim)


def frame_power(audio: np.ndarray, rate: int = 24000) -> np.ndarray:
    size = rate // FRAME_RATE
    return np.square(audio[: len(audio) // size * size].reshape(-1, size)).mean(axis=1)


def loudness(power: np.ndarray) -> float:
    """The RMS of speech without its pauses, from its ``frame_power``."""
    loud = power[power > LOUD]
    return float(np.sqrt(loud.mean())) if len(loud) else 0.0


@lru_cache(maxsize=2)
def _read(path: Path, _mtime_ns: int) -> bytes:
    """All voices have their recordings in the same file."""
    return path.read_bytes()


class Recordings(Mapping[str, list[np.ndarray]]):
    """The takes of every sound of a voice. They are only read when the first of them is needed."""

    def __init__(self, path: Path, voice: str):
        self._voice = voice
        self._loaded: tuple[dict[str, list[np.ndarray]], float] | None = None
        self._content = _read(path, path.stat().st_mtime_ns)  # now: later the file may be another one
        with zipfile.ZipFile(io.BytesIO(self._content)) as f:
            own = [m[1] for name in f.namelist() if (m := re.fullmatch(rf"{re.escape(voice)}/(.+)_\d+\.npy", name))]
        self._names = dict.fromkeys(own)
        if own.count("cuoi") > 3:
            self._names |= dict.fromkeys(("cuoi_nhe", "cuoi_to"))

    def _load(self) -> tuple[dict[str, list[np.ndarray]], float]:
        voice, takes = self._voice, dict[str, list[np.ndarray]]()
        with np.load(io.BytesIO(self._content)) as f:
            level = float(f[f"{voice}/level"]) if f"{voice}/level" in f.files else 0.0
            own = {(m[1], int(m[2])): f[k] for k in f.files if (m := re.fullmatch(rf"{re.escape(voice)}/(.+)_(\d+)", k))}
        for (name, _), samples in sorted(own.items(), key=lambda item: item[0]):
            audio = samples.astype(np.float32) / 32768
            n = min(120, len(audio) // 2)  # 5 ms
            fade = np.linspace(0, 1, n, dtype=np.float32)
            audio[:n] *= fade
            audio[len(audio) - n :] *= fade[::-1]
            takes.setdefault(name, []).append(audio)
        if len(laughs := takes.get("cuoi", [])) > 3:
            takes |= {"cuoi_nhe": laughs[:2], "cuoi": laughs[1:-1], "cuoi_to": laughs[-2:]}
        return takes, level

    def _all(self) -> tuple[dict[str, list[np.ndarray]], float]:
        self._loaded = self._loaded or self._load()
        return self._loaded

    @property
    def level(self) -> float:
        """The RMS of the speech that they fit to."""
        return self._all()[1]

    def __getitem__(self, name: str) -> list[np.ndarray]:
        if name not in self._names:
            raise KeyError(name)
        return self._all()[0][name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)


@lru_cache(maxsize=16)
def _read_recordings(path: Path, voice: str, _mtime_ns: int) -> Recordings:
    return Recordings(path, voice)


def _recordings(voice_path: Path) -> Mapping[str, list[np.ndarray]]:
    path = voice_path.with_name("sounds.npz")
    return _read_recordings(path, voice_path.stem, path.stat().st_mtime_ns) if path.exists() else {}


def _mood_files(voice_path: Path) -> dict[str, Path]:
    return {f.stem.split("-", 1)[1]: f for f in sorted(voice_path.parent.glob(f"{voice_path.stem}-*.bin"))}


def _colours(voice_path: Path) -> dict[str, np.ndarray]:
    path, prefix = voice_path.with_name("index.json"), f"{voice_path.stem}-"
    entries = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {name.removeprefix(prefix): np.array(entry["colour"], np.float32).reshape(1, 6)
            for name, entry in entries.items() if name.startswith(prefix) and "colour" in entry}


def abilities(voice_path: str | Path) -> Tags:
    """The moods and sounds that there are files for."""
    path = Path(voice_path)
    return Tags(tuple(m for m in _mood_files(path) if m != REFERENCE), tuple(_recordings(path)))


class VoiceFiles(NamedTuple):
    """All that a model folder has for one voice, so that its files are read only once."""

    name: str  # "vf_mai_anh"
    vector: np.ndarray
    moods: dict[str, np.ndarray]  # its vector in every mood
    reference: np.ndarray  # what the moods are compared with
    colours: dict[str, np.ndarray]  # of the moods and of the reference
    recordings: Mapping[str, list[np.ndarray]]

    @classmethod
    def read(cls, path: str | Path, dim: int = 224) -> VoiceFiles:
        path = Path(path)
        vector = load_voice(path, dim)
        moods = {name: load_voice(f, dim) for name, f in _mood_files(path).items()}
        return cls(path.stem, vector, moods, moods.pop(REFERENCE, vector), _colours(path), _recordings(path))


class Manner:
    """A voice that speaks one text in a style."""

    def __init__(self, voice: str | Path | VoiceFiles, style: Style, dim: int, rate: int):
        files = voice if isinstance(voice, VoiceFiles) else VoiceFiles.read(voice, dim)
        self.style, self.mood, self._rate, self._name = style, slug(style.mood), rate, files.name
        self._voice, self._moods, self._reference, self._colours = files[1:5]
        self._takes = files.recordings
        moods = (NEUTRAL, *self._moods) if self._moods and style.strength else ()
        self.tags = Tags(moods, tuple(self._takes) if style.sounds else (), pauses=True)
        self._breaths = self._takes.get(BREATH, []) if style.breaths else []
        if self._breaths:  # numpy.random is large, and nothing else needs it
            self._random = np.random.default_rng(style.seed)
        self._used = 0  # sounds
        self._since = 0  # frames of speech since the last breath
        self._pause: int | None = 0  # frames of this pause so far; None once its breath is decided
        self._power = np.zeros(0, np.float32)  # of the last seconds of speech, by frames

    def vector(self, mood: str) -> np.ndarray:
        """The voice vector for a sentence."""
        if mood == NEUTRAL or mood not in self.tags.moods:
            return self._voice
        return self._voice + np.float32(self.style.strength) * (self._moods[mood] - self._reference)

    def colour(self, mood: str) -> np.ndarray | None:
        """What goes with the vector for a model that has this input; None if that is nothing."""
        if mood == NEUTRAL or mood not in self.tags.moods:
            return None
        none = np.zeros((1, 6), np.float32)
        change = self._colours.get(mood, none) - self._colours.get(REFERENCE, none)
        return np.float32(self.style.strength) * change if change.any() else None

    def _gain(self) -> float:
        """What makes a recording fit to the speech before it."""
        now, usual = loudness(self._power), self._takes.level if isinstance(self._takes, Recordings) else 0.0
        return float(np.clip(now / usual, 0.5, 2)) if now and usual else 1.0

    def sound(self, name: str) -> np.ndarray:
        """The next recording of a sound."""
        takes = self._takes[name]
        self._used, self._since, self._pause = self._used + 1, 0, 0
        return takes[(self.style.seed + self._used) % len(takes)] * np.float32(self._gain())

    def breath(self) -> np.ndarray | None:
        """The breath before a sentence of a voice that waits until it has breathed in; None if it does not do that now."""
        if not self._breaths:
            return None
        b = breathe(self._name, ENOUGH, self._since / FRAME_RATE, [0.0] * len(self._breaths), self._random)
        self._pause = None
        if b is None:
            return None
        self._since = 0
        return self._breaths[b.take] * np.float32(b.gain * self._gain())

    def add_breaths(self, audio: np.ndarray) -> np.ndarray:
        """The next piece of speech, with a breath in some of its pauses. They stay as long as they are."""
        if not self._takes:
            return audio
        power, size = frame_power(audio, self._rate), self._rate // FRAME_RATE
        self._power = np.concatenate([self._power, power])[-3 * FRAME_RATE :]
        if not self._breaths or not len(power):
            return audio
        out = audio.copy()
        edges = [0, *(np.flatnonzero(np.diff(power < QUIET)) + 1), len(power)]
        for start, stop in zip(edges, edges[1:]):
            if power[start] >= QUIET:
                self._since += stop - start
                self._pause = 0
            elif self._pause is not None:
                heard = self._pause / FRAME_RATE  # of this pause, in the piece before
                self._pause = pause = self._pause + int(stop - start)
                if pause < PAUSE:
                    continue
                lengths = [heard + len(b) / self._rate for b in self._breaths]
                b = breathe(self._name, pause / FRAME_RATE, self._since / FRAME_RATE, lengths, self._random)
                self._pause = None
                if b:
                    take = self._breaths[b.take]
                    end = stop * size - round(b.lead * self._rate)
                    out[end - len(take) : end] += take * np.float32(b.gain * self._gain())
                    self._since = 0
        return out
