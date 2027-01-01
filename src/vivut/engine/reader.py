"""ViVút Pro: a reader that decides how a sentence is read, and a mouth that says it.

A sentence becomes units: its sounds, and after every word a boundary. reader_encoder.onnx sees all of
them at once. reader_step.onnx then goes from one to the next and draws how long it lasts (a boundary:
how long the voice pauses there, mostly not at all) and its pitch, knowing all that it has drawn before.
mouth.onnx makes the sound of tokens that have these lengths. It follows the pitch of the reader and adds the
small movements of a voice.

Both look ahead, so a sentence can be spoken before all of it is there: the reader sees some words more than
it reads (``Reading.know``), and for the sound of a moment the mouth has to know a little of what comes next
(``Score.chunk``). What has been drawn is never changed. live_reader.py goes through a text with this.

A mood asks the reader for another manner. What the reader cannot do of it is done to what it has read, evenly, and the mouth
makes the sound brighter or darker (``Wish``).

The folder of a model has reader_encoder, reader_step and mouth as .onnx, reader.json and mouth.json with what
else the program needs to know of them, vocab.json, voices/<voice>.bin, and if there are any, moods.json with what
every mood changes and voices/sounds.npz with laughs, sighs and breaths, as in style.py.
"""
from __future__ import annotations

import json
import logging
import math
import re
from bisect import bisect_left, bisect_right
from collections.abc import Generator, Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from ..text.textnorm_vi import TONE_IDS, VI_TOKEN_IDS
from .base import SAMPLE_RATE, wants_style
from .onnx import Graph, _require_ort, quietly
from .style import VoiceFiles, _recordings, load_voice

VOICED, VOICELESS, BOUNDARY = 0, 1, 2  # kinds of units
SHORT_STOP = 7  # frames; a shorter stop at a boundary without a mark is a long space and not a pause
HURRY = {"kimoanh": 2.5, "giahuy": 1.5}  # steps of "pace": their teacher reads 10 to 20% slower than the two voices of the North, and a listener liked them faster
LONGEST = 300  # units of a sentence that is read in one go; the longest of the training had 320
CRUMB = 24  # frames at the end of a sentence that go with the chunk before them
LEAST_PAUSE = 12  # frames of a pause that has to be there: 0.15 s
MOST = 3.0  # standard deviations by which the reader can be asked for more or less than usual
# The version of ONNX Runtime from which on GroupQueryAttention can go on with two units at once. Older ones say nothing
# and lose their place in the sentence.
OLDEST = 1, 20

_TYPES: dict[str, Any] = {"tensor(float)": np.float32, "tensor(int64)": np.int64, "tensor(int32)": np.int32}
_SPELLING = re.compile(r"[^\s,.;:!?…—\"“”()‿-]+")


# From tokens to units


class Alphabet:
    """What the tokens of a vocabulary are to the reader."""

    def __init__(self, vocab: dict[str, int], voiceless: list[int]):
        self.vocab, self.voiceless = vocab, frozenset(voiceless)
        self.space, self.comma, self.glide = vocab[" "], vocab[","], vocab["w"]
        self.marks = frozenset(vocab[c] for c in ";:,.!?—…" if c in vocab)
        self.between = self.marks | {self.space, 0}  # 0: both ends of a sentence
        self.tones = {t: n for n, t in enumerate(sorted(TONE_IDS), 1)}
        self.codas = frozenset(i for t, i in VI_TOKEN_IDS.items() if t.startswith("-"))

    def words(self, ids: list[int]) -> list[tuple[int, int]]:
        """Where each word begins and ends in ``ids``. What is too long for a word is taken for several."""
        out, begin = [], None
        for i, token in enumerate(ids):
            if begin is not None and (token in self.between or i - begin == LONGEST // 2):
                out.append((begin, i))
                begin = None
            if begin is None and token not in self.between:
                begin = i
        return out


class Units(NamedTuple):
    """The units of a sentence. The first and the last are the silence at both ends."""

    tok: np.ndarray
    tone: np.ndarray  # of the syllable: 1 to 8, 0 for none
    role: np.ndarray  # 0 no sound, 1 onset, 2 glide, 3 nucleus, 4 coda, 5 sound of a word without a tone
    start: np.ndarray  # 1 for the first unit of a word and for all without sound
    word: np.ndarray  # which word it is in, -1 for the two ends
    kind: np.ndarray
    tones: list[list[int]]  # the tone tokens before the sound, which the mouth gets for one frame each


def to_units(ids: list[int], a: Alphabet, closed: bool = True) -> Units:
    """``ids`` begin and end with 0. If the sentence is not ``closed``, more words will follow: then it has no silence
    at its end, and what stands after its last word is not known yet."""
    rows, tones, words = [(0, 0, 0, 1, -1, VOICELESS)], [[]], a.words(ids)
    for w, (begin, end) in enumerate(words):
        marked = [i for i in range(begin, end) if ids[i] in a.tones]
        first, waiting = 1, []
        for i in range(begin, end):
            token = ids[i]
            if token in a.tones:
                waiting.append(token)
                continue
            tone, role = 0, 5
            if marked:
                tone = a.tones[ids[marked[0]]]
                role = 1 if i < marked[0] else 4 if token in a.codas else 3
                role = 2 if role == 1 and token == a.glide and i > begin else role
            rows.append((token, tone, role, first, w, VOICELESS if token in a.voiceless else VOICED))
            tones.append(waiting)
            first, waiting = 0, []
        after = ids[end : words[w + 1][0] if w + 1 < len(words) else len(ids)]
        mark = next((t for t in after if t in a.marks), a.space)
        rows.append((mark, 0, 0, 1, w, BOUNDARY))
        tones.append([])
    if closed:
        rows.append(rows[0])
        tones.append([])
    return Units(*np.array(rows, np.int64).T.copy(), tones=tones)


def part_of(ids: list[int], a: Alphabet, first: int = 0, least: int = 0) -> int:
    """With which word the next part of a sentence begins, if one begins with the word ``first``: a part has at
    most ``LONGEST`` units. It ends at a mark if there is one in its second half, but not before the word ``least``.
    The number of all words if the rest is one part."""
    words = a.words(ids)
    stop, total, good = first, 0, 0
    while stop < len(words):
        begin, end = words[stop]
        size = sum(ids[i] not in a.tones for i in range(begin, end)) + 1
        if total + size > LONGEST and stop > first:
            return good or stop
        total += size
        stop += 1
        if total > LONGEST // 2 and stop >= least and not a.marks.isdisjoint(ids[end : end + 1]):
            good = stop
    return stop


@lru_cache(maxsize=1 << 14)
def word_rows(word: str, buckets: int) -> tuple[int, int]:
    """The two rows of a word in the table of the reader: hashes of its spelling. Row 0 is no word."""
    a, b = 0x811C9DC5, 0x050C5D1F
    for byte in word.encode("utf-8"):
        a = ((a ^ byte) * 0x01000193) & 0xFFFFFFFF
        b = ((b ^ byte) * 0x01000193) & 0xFFFFFFFF
    return 1 + a % (buckets - 1), 1 + (b ^ (b >> 15)) % (buckets - 1)


def spelled(words: list[str]) -> list[str]:
    """The words of a sentence as the table of the reader knows them."""
    return [w for word in words for w in _SPELLING.findall(word.lower())]


# From lengths and pitch to what the mouth needs


def pitch_features(semitones: np.ndarray) -> np.ndarray:
    """What the mouth is told of a pitch ``[frames]`` in semitones from the middle of the voice: how high it
    is, that squared, and how it moves: ``[frames, 3]``."""
    z = np.clip(semitones.astype(np.float32) / 6, -3, 3)
    slope = np.zeros_like(z)
    slope[2:-2] = np.clip((z[4:] - z[:-4]) * 1.5, -3, 3)
    return np.stack([z, z * z * 0.5, slope], axis=1)


class Chunk(NamedTuple):
    """Some tokens for the mouth, and all that their sound depends on."""

    tokens: list[int]
    lengths: list[int]
    spoken: int  # how many of the tokens; the others follow them
    pitch: np.ndarray  # pitch_features


class Score:
    """What the mouth says: tokens, their lengths, and a pitch that goes in straight lines from point to
    point. It grows unit by unit, while its beginning is already spoken."""

    def __init__(self, a: Alphabet, english: int = 0, reach: tuple[int, int] = (17, 8)):
        """``english`` is added to the tokens of words without tones. ``reach``: how many frames the mouth
        looks ahead, and how many tokens from there."""
        self.alphabet, self.english = a, english
        self.halo, self.look = reach
        self.speed, self.higher, self.wider = 1.0, 0.0, 1.0  # what is done to what comes: pitch * wider + higher, in semitones
        self.units: Units | None = None
        self.closed = False  # whether the units are all that there will be
        self.done = 0  # units
        self.tokens: list[int] = []
        self.lengths: list[int] = []
        self.ends: list[int] = []  # frames up to the end of every token
        self.word_ends: list[int] = []  # how many tokens there are up to the end of every word and the pause after it
        self.at: list[float] = []  # the points of the pitch, in frames
        self.pitch: list[float] = []  # and in semitones from the middle of the voice
        self.spoken = 0  # tokens that have been given away in chunks

    def know(self, units: Units, closed: bool) -> None:
        """All units that are known by now; the first of them may have been added already."""
        self.units, self.closed = units, closed
        self._last_word = int(units.word.max()) if closed else -2

    @property
    def complete(self) -> bool:
        return self.closed and self.units is not None and self.done == len(self.units.tok)

    @property
    def frames(self) -> int:
        return self.ends[-1] if self.ends else 0

    def _sound(self, i: int) -> int:
        """The token of unit ``i``, which is not a boundary."""
        assert self.units is not None
        return int(self.units.tok[i]) + (self.english if self.units.role[i] == 5 else 0)

    def _say(self, token: int, length: int) -> None:
        self.tokens.append(token)
        self.lengths.append(length)
        self.ends.append(self.frames + length)

    def add(self, length: int, points: np.ndarray, most: int | None = None) -> None:
        """The next unit with what the reader has drawn for it. ``most`` frames may be left of it, if it is a pause."""
        i, u, space = self.done, self.units, self.alphabet.space
        assert u is not None
        token, frames, last = int(u.tok[i]), max(round(length / self.speed), 1), u.word[i] == self._last_word
        if most is not None:
            frames = max(min(frames, most), 1)
        if u.kind[i] != BOUNDARY:
            for tone in u.tones[i]:
                self._say(tone, 1)
            self.at += [self.frames + frames * (j + 0.5) / len(points) for j in range(len(points))]
            self.pitch += (points * self.wider + self.higher).tolist()
            self._say(self._sound(i), frames)
        elif token != space and (length or last):
            self._say(token, frames)
        elif token == space and (length >= SHORT_STOP or last and length):  # a pause needs a mark
            self._say(self.alphabet.comma, frames)
        elif not last:
            self._say(space, frames)
        if u.kind[i] == BOUNDARY:
            self.word_ends.append(len(self.tokens))
        self.done += 1

    def melody(self, begin: int, end: int, whole: bool) -> np.ndarray:
        """``pitch_features`` of the frames ``begin`` to ``end``. ``whole``: nothing comes after the last frame."""
        low, high = max(begin - 2, 0), min(end + 2, self.frames) if whole else end + 2
        frames = np.arange(low, high) + 0.5
        semitones = np.interp(frames, self.at, self.pitch) if self.at else np.full(high - low, self.higher)
        return pitch_features(semitones)[begin - low : end - low]

    def _next(self) -> tuple[list[int], bool]:
        """The tokens that follow, whatever will be drawn: up to the next boundary, which may be a pause.
        And whether there are no more after them."""
        out, u = [], self.units
        assert u is not None
        for i in range(self.done, len(u.tok)):
            if u.kind[i] == BOUNDARY:
                return out, False
            out += [*u.tones[i], self._sound(i)]
        return out, self.closed

    def _certain(self, ahead: int, to_end: bool) -> int:
        """How many tokens have their final sound, if ``ahead`` more are known after those that have been drawn."""
        if not self.at:
            return 0
        # The pitch is certain up to its last point, and the slope up to two frames before that.
        last, known = int(self.at[-1] + 0.5) - 2, len(self.tokens) + ahead - self.look - 1
        if not to_end and known < len(self.tokens):
            last = min(last, self.ends[known]) if known >= 0 else -1
        return bisect_right(self.ends, last - self.halo)

    def chunk(self, frames: float, least: float | None = None, stop: bool = False) -> Chunk | None:
        """The next tokens, ``frames`` frames or more. None if there are none, or if the reader is not far
        enough: nothing that it draws later may change their sound. With ``least``, those that have their final sound
        are enough if they last for so many frames. ``stop``: the voice falls silent here, so all that has been drawn
        is said, and nobody has to know what follows."""
        first, n = self.spoken, len(self.tokens)
        begin = self.ends[first - 1] if first else 0
        if first == n:
            return None
        whole = stop or self.complete
        ahead, to_end = ([], True) if stop else self._next()
        end = bisect_left(self.ends, begin + frames) + 1
        if whole:
            if stop or end >= n or self.frames - self.ends[end - 1] < CRUMB:
                end = n
            need = min(self.ends[end - 1] + self.halo, self.frames)
        else:
            certain = self._certain(len(ahead), to_end)
            if end > certain:
                if least is None or certain <= first or self.ends[certain - 1] - begin < least:
                    return None
                end = certain
            need = self.ends[end - 1] + self.halo
        until = bisect_left(self.ends, need) + self.look + 1
        self.spoken = end
        return Chunk(
            (self.tokens[first:] + ahead)[: until - first], (self.lengths[first:] + [1] * len(ahead))[: until - first],
            end - first, self.melody(begin, need, whole),
        )

    @property
    def words_spoken(self) -> int:
        """How many words have been given away in chunks, with the pause after them."""
        return bisect_right(self.word_ends, self.spoken)


# The networks


class Wish(NamedTuple):
    """In which manner a sentence is to be said."""

    knobs: tuple[float, ...]  # what the reader is asked for, and for each of them 1 if it is asked at all
    faster: float = 1.0  # what is done to what it has read, as in ``Score``
    higher: float = 0.0
    wider: float = 1.0
    colour: np.ndarray = np.zeros((1, 6), np.float32)  # brighter or darker, as in style.py


class Drawer:
    """reader_step.onnx for one sentence: gives the length and the points of the pitch of one unit after the
    other.

    A state is input and output in the same memory, which has room for the whole sentence, so nothing is
    copied from one unit to the next."""

    def __init__(self, session: Any, settings: dict[str, float], no_pause: np.ndarray, room: int):
        ort = _require_ort()
        self._session, self._settings, self._no_pause = session, settings, no_pause
        inputs, outputs = session.get_inputs(), session.get_outputs()
        # "units" is a size of 1 or 2, "room" that of the sentence.
        sizes: dict[Any, Any] = {"units": 2, "room": room}
        two = {v.name: np.zeros([sizes.get(d, d) for d in v.shape], _TYPES[v.type])
               for v in [*inputs, *outputs] if not v.name.startswith("new_")}
        two["said"][0, 1] = no_pause
        for name, value in settings.items():
            two[name][...] = value
        one = two | {k: two[k][:1] for k in ("kind", "noise", "length")} | {k: two[k][:, :1] for k in ("row", "said")}
        self._values, self._bindings = two, []
        states = {name: ort.OrtValue.ortvalue_from_numpy(a) for name, a in one.items()}
        for arrays in (one, two):
            binding = session.io_binding()
            held = {k: states[k] if a is one[k] else ort.OrtValue.ortvalue_from_numpy(a) for k, a in arrays.items()}
            for v in inputs:
                binding.bind_ortvalue_input(v.name, held[v.name])
            for v in outputs:
                name = v.name.removeprefix("new_")
                binding.bind_ortvalue_output(v.name, held[name] if name == v.name else states[name])
            self._bindings.append(binding)

    def _run(self, at: int, rows: np.ndarray, kinds: np.ndarray, noise: np.ndarray) -> None:
        """Draw the units from ``at`` on that these are, one or two."""
        v, n = self._values, len(kinds)
        v["row"][0, :n], v["kind"][:n], v["noise"][:n], v["at"][0] = rows, kinds, noise, at + n - 1
        self._session.run_with_iobinding(self._bindings[n - 1])

    def _memory(self) -> tuple[np.ndarray, np.ndarray]:
        return self._values["said"][0, 0].copy(), self._values["recent"].copy()

    def _back_to(self, memory: tuple[np.ndarray, np.ndarray]) -> None:
        self._values["said"][0, 0], self._values["recent"][:] = memory

    def draw(self, at: int, rows: np.ndarray, kinds: np.ndarray, noise: np.ndarray) -> tuple[int, np.ndarray]:
        """One unit: its length in frames, and the points of its pitch, if it has any."""
        self._run(at, rows, kinds, noise)
        v = self._values
        return int(v["length"][0]), v["pitch"][0, : v["points"][0]].copy()

    def quiet(self, at: int, rows: np.ndarray, kinds: np.ndarray, noise: np.ndarray, share: float) -> list[tuple[int, np.ndarray]]:
        """A boundary without a mark. It is hardly ever a pause (2 or 3 of 100), so it is drawn together with the unit after
        it, if there is one, as if it were none; if it is one after all, it is drawn again. Only the ``share`` of these
        pauses is made."""
        v, memory, none, wanted = self._values, self._memory(), np.zeros(0, np.float32), noise[0, 1] < share
        if len(kinds) == 1:
            length, _ = self.draw(at, rows, kinds, noise)
            if length and not wanted:
                length, v["said"][0, 0] = 0, self._no_pause
            return [(length, none)]
        self._run(at, rows, kinds, noise)
        if v["length"][0] == 0 or not wanted:
            return [(0, none), (int(v["length"][1]), v["pitch"][0, : v["points"][0]].copy())]
        self._back_to(memory)
        return [self.draw(at, rows[:1], kinds[:1], noise[:1])]

    def pause(self, at: int, rows: np.ndarray, kinds: np.ndarray, noise: np.ndarray) -> int:
        """A boundary at which the voice has to pause. If the reader would not, it is asked again with luck that favours
        longer lengths."""
        v, memory, noise, length = self._values, self._memory(), noise.copy(), 0
        v["least"][...], v["top"][...] = 0.0, 1.0  # no length is too rare
        for _ in range(16):
            self._back_to(memory)
            length, _ = self.draw(at, rows, kinds, noise)
            if length >= LEAST_PAUSE:
                break
            noise[0, 0] = (1 + noise[0, 0]) / 2
        v["least"][...], v["top"][...] = self._settings["least"], self._settings["top"]
        return max(length, LEAST_PAUSE)


class Reading:
    """A sentence, or a part of a long one, on its way from text to sound.

    ``know`` tells what is known of its text, which can be more every time. ``draw`` reads its next unit, ``say`` gives the
    sound of what has been read."""

    def __init__(self, backend: ReaderBackend, voice: str, wish: Wish, random: np.random.Generator, share: float = 1.0,
                 speed: float = 1.0):
        self.backend, self.voice, self._random, self._share = backend, voice, random, share
        self.score, self._speed = Score(backend.alphabet, backend.english, backend.reach), speed
        self.ask(wish)
        self._noise = np.zeros((0, backend.noise), np.float32)
        self._rows = np.zeros(0, np.float32)
        self._drawer: Drawer | None = None
        self._states = backend.silence()

    def ask(self, wish: Wish) -> None:
        """For another manner from here on, which is only well done while the voice is silent, and before ``know``."""
        self.wish, score = wish, self.score
        score.speed, score.higher, score.wider = self._speed * wish.faster, wish.higher, wish.wider

    @property
    def known(self) -> int:
        """How many units are known."""
        return len(self._units.tok)

    def know(self, ids: list[int], words: list[str], closed: bool) -> None:
        """The tokens from its beginning to the last word that is known, how these words are spelled, if somebody
        knows, and whether they are all."""
        a = self.backend.alphabet
        self._units = units = to_units(ids, a, closed)
        self._rows, no_pause = self.backend.encode(units, words, self.voice, self.wish.knobs)
        self._quiet = (units.kind == BOUNDARY) & (units.tok == a.space)
        self.score.know(units, closed)
        if (more := self.known - len(self._noise)) > 0:
            self._noise = np.concatenate([self._noise, self._random.random((more, self.backend.noise), np.float32)])
        if self._drawer is None:
            # One that is not closed grows, until it is cut.
            self._drawer = self.backend.drawer(no_pause, self.known if closed else LONGEST + 2)

    @property
    def words_drawn(self) -> int:
        """Words that have been read, with the pause after them."""
        return len(self.score.word_ends)

    @property
    def pauses(self) -> bool:
        """Whether the voice pauses after the last word that has been read."""
        score = self.score
        return bool(score.word_ends) and score.word_ends[-1] == len(score.tokens) and score.lengths[-1] >= LEAST_PAUSE

    def unit_after(self, words: int) -> int:
        """The first unit after so many words and the boundary behind the last of them."""
        return 1 + int(np.count_nonzero(self._units.word[1:] < words)) - int(self._units.word[-1] < 0)

    def draw(self, until: int) -> None:
        """Read the next unit, or the next two, but not the unit ``until``."""
        at, drawer = self.score.done, self._drawer
        assert drawer is not None and at < until
        if self._quiet[at]:
            these = slice(at, min(at + 2, until))
            for length, points in drawer.quiet(at, self._rows[these], self._units.kind[these], self._noise[these], self._share):
                self.score.add(length, points)
        else:
            these = slice(at, at + 1)
            self.score.add(*drawer.draw(at, self._rows[these], self._units.kind[these], self._noise[these]))

    def draw_pause(self, most: int | None = None) -> None:
        """Read the next unit, which is a boundary, as a pause, of at most so many frames."""
        at, drawer = self.score.done, self._drawer
        assert drawer is not None
        these = slice(at, at + 1)
        length = drawer.pause(at, self._rows[these], self._units.kind[these], self._noise[these])
        self.score.add(length, np.zeros(0, np.float32), most)

    def say(self, frames: float, least: float | None = None, stop: bool = False) -> tuple[Chunk, np.ndarray] | None:
        """The next chunk of ``score`` and its sound."""
        if (chunk := self.score.chunk(frames, least, stop)) is None:
            return None
        audio, self._states = self.backend.sound(chunk, self._states, self.voice, self.wish.colour)
        return chunk, audio

    def all(self, frames: float = float("inf")) -> Iterator[np.ndarray]:
        """The sound of a sentence that is known to its end, in chunks of so many frames."""
        while not self.score.complete:
            self.draw(self.known)
            while said := self.say(frames):
                yield said[1]


class ReaderBackend:
    """The three networks of a model folder. Nothing of an utterance is kept in the object, so any number of threads can
    use it at once."""

    sample_rate = SAMPLE_RATE

    def __init__(self, folder: str | Path, num_threads: int | None = None):
        """``num_threads`` for the mouth and for the text; one sound is too little work for two threads."""
        with quietly():
            self._load(folder, num_threads)

    def _load(self, folder: str | Path, num_threads: int | None) -> None:
        version = _require_ort().__version__
        if tuple(map(int, version.split(".")[:2])) < OLDEST:
            raise RuntimeError(f"ViVút Pro needs ONNX Runtime {OLDEST[0]}.{OLDEST[1]} or later, and this is {version}: pip install -U onnxruntime")
        self.model_path, folder = str(folder), Path(folder)
        self.vocab_path = folder / "vocab.json"
        about = {n: json.loads((folder / f"{n}.json").read_text(encoding="utf-8")) for n in ("reader", "mouth")}
        self.about, mouth = about["reader"], about["mouth"]
        from ..text.split import load_vocab

        self.alphabet = Alphabet(load_vocab(self.vocab_path), self.about["voiceless"])
        self.english, self.reach, self.noise = mouth["english"], (mouth["halo"], mouth["look"]), self.about["noise"]
        self._settings = self.about["draw"]  # how far a reading may be from the likeliest one, and the limits of it
        self._numbers = {v: i for i, v in enumerate(self.about["voices"]) if v}
        moods = folder / "moods.json"
        self.moods: dict[str, dict[str, Any]] = json.loads(moods.read_text(encoding="utf-8")) if moods.exists() else {}
        self._knobs = self.about.get("knobs", ["pace", "lively"])
        self.voices: dict[str, VoiceFiles] = {}
        for voice, a in mouth["voices"].items():
            if voice in self._numbers:
                path = folder / "voices" / a["file"]
                vector = load_voice(path, a["dim"])
                self.voices[voice] = VoiceFiles(voice, vector, dict.fromkeys(self.moods, vector), vector, {}, _recordings(path))
        self.voice_dim = next(iter(self.voices.values())).vector.shape[1]
        self._encoder = Graph(find_graph(folder, "reader_encoder"), num_threads)
        # One unit is too little for the arena of ONNX Runtime, too.
        self._step = Graph(find_graph(folder, "reader_step"), arena=False)
        self._mouth = Graph(find_graph(folder, "mouth"), num_threads)
        self._takes = self._names(self._encoder)
        made, self._coloured = {v.name for v in self._mouth.session.get_outputs()}, "colour" in self._names(self._mouth)
        self._zeros = {v.name: np.zeros(v.shape, _TYPES[v.type]) for v in self._mouth.session.get_inputs() if f"new_{v.name}" in made}
        for zeros in self._zeros.values():
            zeros.flags.writeable = False

    @staticmethod
    def _names(graph: Graph) -> set[str]:
        session = graph.session  # what may be left out is not among its inputs
        return {v.name for v in [*session.get_inputs(), *session.get_overridable_initializers()]}

    def wish(self, voice: str, pace: float = 0.0, liveliness: float = 0.0, pitch: float = 0.0, mood: str = "", strength: float = 1.0) -> Wish:
        """moods.json tells what a mood changes in natural units: pace, lively and rest are logarithms (of the
        speed, of how far the pitch moves, of the length of the pauses), height is in semitones."""
        want, manner = {"pace": pace, "lively": liveliness}, Wish((), higher=pitch)
        number = self._numbers[voice]
        # What one step of each knob really changes, which is less than its standard deviation.
        effects = self.about["knob_effect"][number] if "knob_effect" in self.about else self.about["knob_scale"][number][1]
        if mood:
            change = self.moods[mood]
            left = {k: strength * v for k, v in change.items() if k != "colour"}
            for name, effect in zip(self._knobs, effects):
                steps = min(max(left[name] / effect, -MOST), MOST)
                want[name] = want.get(name, 0.0) + steps
                left[name] -= steps * effect
            manner = Wish((), math.exp(left["pace"]), pitch + left["height"], math.exp(left["lively"]), strength * np.array([change["colour"]], np.float32))
        values = [min(max(want.get(name, 0.0), -MOST), MOST) for name in self._knobs]
        if hurry := HURRY.get(voice):  # what its knob cannot do is done evenly to what it has read
            at = self._knobs.index("pace")
            values[at], more = min(values[at] + hurry, MOST), max(values[at] + hurry - MOST, 0.0)
            manner = manner._replace(faster=manner.faster * math.exp(more * effects[at]))
        return manner._replace(knobs=(*values, *(float(v != 0) for v in values)))

    def silence(self) -> dict[str, np.ndarray]:
        """The states of the mouth before a sentence."""
        return dict(self._zeros)

    def drawer(self, no_pause: np.ndarray, room: int) -> Drawer:
        return Drawer(self._step.session, self._settings, no_pause, room)

    def encode(self, units: Units, words: list[str], voice: str, knobs: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
        """What the drawer is told of every unit, and of a boundary that is no pause."""
        feed: dict[str, np.ndarray] = {name: getattr(units, name) for name in ("tok", "tone", "role", "start")}
        feed["voice"], feed["knobs"] = np.array([self._numbers[voice]], np.int64), np.array([knobs], np.float32)
        if "words" in self._takes:
            table = [word_rows(w, self.about["cfg"]["buckets"]) if w else (0, 0) for w in words] + [(0, 0)]
            feed["words"] = np.array(table, np.int64)[units.word if len(table) > 1 else np.full_like(units.word, -1)]
        rows, no_pause = self._encoder.session.run(["rows", "no_pause"], feed)
        return rows, no_pause

    def sound(self, chunk: Chunk, states: dict[str, np.ndarray], voice: str, colour: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """The sound of a chunk, and the new states."""
        feed = {
            "phoneme_chunk": np.array([chunk.tokens], np.int64), "durations": np.array(chunk.lengths, np.int64),
            "pitch_features": chunk.pitch, "voice_vec": self.voices[voice].vector, "commit_len": np.array([chunk.spoken], np.int64), **states,
        }
        if self._coloured and colour.any():
            feed["colour"] = colour
        audio, *new = self._mouth.session.run(["audio_chunk", *(f"new_{name}" for name in states)], feed)
        return audio.reshape(-1), dict(zip(states, new))

    def stream(self, text: str, voice: str, **how: Any) -> Generator[np.ndarray, None, None]:
        """A whole text in chunks, the first of them as soon as possible. ``how`` is what ``LiveReader`` takes."""
        from .live_reader import LiveReader  # which imports this module

        live = LiveReader(self, voice, markdown=False, tagged=wants_style(text, voice, how.get("style")), **how)
        yield from live.finish(text)
        if not live.made:
            yield self._nothing()

    def _nothing(self) -> np.ndarray:
        """A tenth of a second of silence: a file or a player can do more with it than with no sound at all."""
        logging.getLogger("vivut").info("The text has nothing to read aloud.")
        return np.zeros(self.sample_rate // 10, np.float32)

    def warm_up(self) -> None:
        """Run everything once, so that the first request is not slow."""
        a, voice = self.alphabet, next(iter(self.voices))
        reading = Reading(self, voice, self.wish(voice), np.random.default_rng(0))
        reading.know([0, *(a.glide, min(a.tones), a.vocab["aː"], a.space) * 4, 0], [], True)
        for _ in reading.all():
            pass


def find_graph(folder: Path, name: str) -> Path:
    """A graph of a model folder. Training writes some in 32 and in 8 bits: the reader is as good in 8, the mouth is not."""
    names = [f"{name}.onnx", f"{name}_int8.onnx"]
    for wanted in names if name == "mouth" else names[::-1]:
        if (folder / wanted).exists():
            return folder / wanted
    raise FileNotFoundError(f"{folder} is not a usable model directory: no {name}.onnx")
