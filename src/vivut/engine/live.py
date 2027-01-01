"""Speech for a text that is still being written, such as the answer of a language model."""
from __future__ import annotations

import queue
import re
import time
import unicodedata
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable, Iterator, Sequence
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ..text.phrasing import LIGHT_COMMA, add_pauses, belong_together, light_commas
from ..text.split import (
    HTML,
    HTML_NAMES,
    LINK,
    LOOKAHEAD_TOKENS,
    MAX_TOKENS,
    PARAGRAPH_PAUSE,
    SENTENCE_PAUSE,
    _cut_long,
    _pieces,
    _vi_sentences,
    _warn_unknown,
    load_vocab,
)
from ..text.textnorm_vi import _SYLLABLE, _pipeline, is_vietnamese_voice, text_to_vi_ids
from .base import VOCODER_STATES, ChunkedBackend, Clock, Spoken, check_speed
from .style import AROUND, EDGE, FRAME_RATE, OWN_PAUSE, Manner, Style, Tags, VoiceFiles, drop_marks, pause_of
from .words import Word, find_words

# The encoder looks ahead in tokens, the decoder and the vocoder in frames. LOOKAHEAD_TOKENS is
# the worst case, in which every token lasts for a single frame.
ENCODER_TOKENS = 8
DECODER_FRAMES = LOOKAHEAD_TOKENS - ENCODER_TOKENS
FIRST_CHUNK, CHUNK_GROWTH, MAX_CHUNK = 8, 16, 40  # in tokens

# Where the speakers of the training data pause without a comma: before a word of the first group
# in 33% of the cases, before one of the second in 9%, before all others in 1%, and after one of
# the last group in 0.2%.
_BEFORE = set("nhưng nếu và hoặc thì mà vì để nên khiến bởi hay là đều".split())
_MAYBE_BEFORE = set("cũng khi do vẫn sẽ rồi như đã với tại sau đang trong có ở từ về".split())
_NOT_AFTER = _BEFORE | set(
    "cũng khi vẫn sẽ như đã với đang trong có ở từ về của các những một mỗi còn rất không bị được phải "
    "cho cần muốn mười mươi trăm nghìn".split()
)
# After a pause the voice goes on when it has a whole phrase or this many tokens (ten syllables),
# so that slow text gives few long phrases and not many short ones.
ENOUGH_TOKENS = 42
# When the text stops, in seconds: the first words are spoken after START_WAIT even if they are
# few, a pause is made RESERVE before all has been heard, and it lasts for PAUSE_WAIT if there is
# something to say after it.
START_WAIT, RESERVE, PAUSE_WAIT = 0.4, 0.15, 1.0
# So long after the last text also that is said which could still turn out to be another word, but a number only much later:
# silence costs less than a wrong sum.
STALLED, NUMBER_WAIT = 1.4, 5.0
PLENTY = 1.0  # with so many seconds left to hear, it is not worth trying how far the voice can go,
NEWS = 24  # nor looking at every few letters: only at so many of them
SETTLE = 600  # after so many new characters, what has been spoken is put aside
AT_ONCE = 1000  # characters that are taken before the voice goes on, however many there are: they may have no end
SILENT = 2000  # so much waits behind the voice only if there is nothing to say in it, such as a program or empty lines

_MARKS, _ENDS = "\"'“”‘’()[]{}«».,;:!?…", ",.;:!?…—"
_SENTENCE_END = re.compile(r"[\"'”’)»\]]*(?:[.!?…]+[\"'”’)»\]]*(?:\s|$)|\n)")
_ITEM = r"(?:#{1,6}\s+|>\s*|[-*+•–]\s+|\d{1,3}[.)]\s+|\d\ufe0f?\u20e3\s*)+"  # how it begins
_MARKDOWN = [
    (re.compile(pattern, re.M | re.S), new)
    for pattern, new in (
        (r"^[ \t]*(```|~~~)[^\n`]*$.*?(?:^[ \t]*\1[^\n]*$|\Z)", ""),  # code, also before it ends
        (r"^[ \t|:*_=-]+$", ""),  # rules, also those of tables
        (r"\]\([^)\s]*\)?|!?\[|\]", ""),
        (LINK, r" \1 "),
        (HTML, " "),
        (r"(?:https?://|www\.)\S*[^\s.,;:!?)]", ""),
        (rf"^[^\S\n]*{_ITEM}", "\n"),
        (r"(?<=\d) ?\* ?(?=\d)", " x "),
        (r"\*+|`+|~~|~(?!\d)|(?<!\w)_+|(?<!_)_+(?!\w)", ""),
        (r"\|", ","),
    )
]
_NOT_LATIN = re.compile(r"[^\x00-\u024f\u1e00-\u1eff]")
# Where the text may be cut in two that are read on their own: after a line or after a sentence. How the second half has
# to begin: with a word that is known, or inside of a line with what can never be Markdown or belong to a line break.
_CUT = re.compile(r"(?:\n|[.!?…][\"'”’)»*_]*[^\S\n])\s*(?=\S)")
_BEGINS = re.compile("[ \ue000-\uf8ff]*\\w\\w")
_GOES_ON = re.compile(r"[^\s\d#<>*+•–|:_=~`-][^\n]{40}")
# What may be the beginning of a link or of HTML: anything without a space, a name and what could be an attribute, a name
# that is known and attributes.
_HTML_BEGUN = (
    r"</?(?:[^\s<>]{0,200}|[a-zA-Z][a-zA-Z0-9]{0,11}\s+[a-zA-Z:-]{0,20}\s*"
    rf"|(?:{HTML_NAMES})(?:\s+[a-zA-Z:-]+\s*=[^<>\n]{{0,200}}|\s*/))"
)
_LAST_TAG = re.compile(rf"(?:\[[^\[\]\n]{{1,30}}\]|{_HTML_BEGUN})$")  # "[...](" is a link
# For a text that comes no further: whether it ends with a sentence or a line, and what at its end may be the half of something.
# "1." is no end, because "250.000" may follow it, nor "vivut." before "org": only with a space, or after "đồng".
_ENDED = re.compile(r"(?:(?:[!?…]|\.\.)[\"'”’)»\]]*\s*|[.:](?:[\"'”’)»\]]+\s*|\s+)|[^\x00-\x7f][a-zA-Z]{0,3}[.:]|\n)$")
# "1", "1.", "1tr", "7h": the rest of it may still come.
_NUMBER = re.compile(r"\d[a-zA-ZđĐ]{0,3}[.,:/%–-]?[*_`]*$")
_HALF = re.compile(rf"(?:\[[^\[\]\n]{{0,30}}\]?|{_HTML_BEGUN}|(?:https?://|www\.)\S*)$")
# Marks of tags, before an item of a list or alone in a line.
_TAGGED = re.compile("[\ue000-\uf8ff]")
_TAGS = " *[\ue000-\uf8ff][\ue000-\uf8ff ]*"
_TAGS_BEFORE_ITEM = re.compile(rf"^({_TAGS})({_ITEM})", re.M)
_ONLY_TAGS = re.compile(rf"^({_TAGS})\n+", re.M)


def plain(text: str) -> str:
    """The text without Markdown, code blocks, links, emoji and tags in square brackets.

    Paragraphs are separated by an empty line, and every item of a list is a paragraph.
    """
    return _plain(Tags().mark(text))


def _plain(text: str, markdown: bool = True) -> str:
    """``plain`` for a text in which the tags have been marked: the marks stay."""
    text = unicodedata.normalize("NFC", text)
    if markdown:
        text = _TAGS_BEFORE_ITEM.sub(r"\2\1", text)
        for pattern, new in _MARKDOWN:
            text = pattern.sub(new, text)
    text = _NOT_LATIN.sub(
        lambda m: "" if "\ufe00" <= m[0] <= "\ufe0f"
        or unicodedata.category(m[0]) in ("So", "Sk", "Me", "Cf", "Cs") else m[0], text)
    text = re.sub(r"[^\S\n]+", " ", text)
    # But "48 : 6" is a division, and ":D" a face.
    text = re.sub(r" (?=[,.!?;…\n]|:(?!\S)(?!(?<=\d :) \d))|(?<=\n) ", "", text)
    # A line break inside a sentence, as in split_vi_text.
    text = re.sub(r"(?<=[^\n]{40})\n(?=(\w))", lambda m: " " if m[1].islower() else "\n", text)
    text = _ONLY_TAGS.sub(r"\1 ", text)  # they are for what follows
    return re.sub(r"\n+", "\n\n", text).lstrip()


@lru_cache(maxsize=1 << 14)
def _is_ordinary(word: str) -> bool:
    """A Vietnamese syllable in small letters: nothing that follows changes how it is read."""
    return (word.isalpha() and word[1:] == word[1:].lower() and (len(word) > 1 or not word.isascii())
            and bool(_SYLLABLE.fullmatch(str(_pipeline().g2p.convert(word.lower(), prefer_vi=True)))))


def certain(text: str) -> int:
    """How much of an unfinished text is read in the same way whatever comes next.

    That part ends with an ordinary word. Numbers, abbreviations, signs and foreign words are only
    certain when two more words follow; for a foreign word one that is clearly Vietnamese will do.
    Words without diacritics, such as "do" and "bay", need a clearly Vietnamese one in their
    sentence. The mark after the last word is not certain: a short sentence can still be joined to
    the next one, and "." may become "...".
    """
    words = list(re.finditer(r"\S+", text))
    if words and not re.search(r"[\s,;:!?.…)”»]\W*$", text):
        words.pop()  # there may be more letters
    end = wait = 0
    foreign = vietnamese = False
    for m in words:
        word = m[0].strip(_MARKS)
        if _is_ordinary(word):
            vietnamese = vietnamese or not word.isascii()
            wait -= 2 if foreign and not word.isascii() else 1
            if wait <= 0 and vietnamese:
                end = m.start() + len(m[0].rstrip(_MARKS))
        else:
            wait, foreign = 2, len(word) > 1 and word.isalpha() and not word.isupper()
        vietnamese = vietnamese and not re.search(r"[.!?…]\W*$", m[0])
    return end


def _closed(text: str) -> str:
    """The text with its open brackets closed: only a pair of them is read as two pauses."""
    ends = ""
    for c in text:
        if c in "([":
            ends = ")]"["([".index(c)] + ends
        elif ends and c == ends[0]:
            ends = ends[1:]
    return text + ends


@lru_cache(maxsize=256)
def _split(text: str) -> list[str]:
    return [sentence for sentence, _ in _vi_sentences(text)]


@lru_cache(maxsize=1024)
def _with_pauses(sentence: str, voice: str, strength: float | None, final: bool) -> str:
    return add_pauses(sentence, voice, strength, final)


@lru_cache(maxsize=1024)
def _tokens(sentence: str, vocab_path: Path) -> tuple[list[int], list[int]]:
    """The ids of a sentence, and where in them every word ends, together with the mark after it."""
    vocab, words = load_vocab(vocab_path), sentence.rstrip(" ,;:…—")
    if words.rfind("<en>") > words.rfind("</en>"):  # it goes on, perhaps in the middle of English letters
        words += "</en>"
    if words and words[-1] not in ".!?":
        words += "."
    ids, unknown = text_to_vi_ids(words, vocab, normalized=True)
    _warn_unknown(unknown)
    marks = {vocab[c] for c in " ;:,.!?—…" if c in vocab}
    ends = [i for i in range(2, len(ids)) if ids[i - 1] in marks and ids[i] not in marks]
    return ids, [*ends[:-1], len(ids)]


class _Part(NamedTuple):
    text: str  # what is normalized in one go
    pause: float  # silence before it, in seconds
    mood: str
    sounds: list[tuple[int, str]]  # how many characters come before it, its name


class _Sentence(NamedTuple):
    text: str  # normalized
    ids: list[int]
    ends: list[int]  # the last word of a sentence that is not complete has no mark and no end yet
    pause: float  # silence before it, in seconds
    complete: bool
    mood: str = ""
    sounds: Sequence[tuple[int, str]] = ()  # how many words come before it, its name
    stop: int = 0  # the voice pauses after so many words, although more of them are there


class LiveSpeech:
    """One answer, spoken while it is being written.

        live = LiveSpeech(backend, "vf_mai_anh", voice_path=path)
        for piece in pieces:
            for audio in live.feed(piece):
                play(audio)
        for audio in live.finish():
            play(audio)

    The audio is that of ``backend.stream(plain(text))``. Every word is spoken as soon as nothing
    that may follow can change its reading or its sound, and every chunk ends with a word.

    Tags such as [vui] and [cười] are never read. They set the mood of the sentences after them, or
    play a sound, if the voice has the files for it: see ``style``, which also tells the rest of
    what a ``Style`` can do.

    ``pause`` is for text that comes more slowly than the speech: call it when the listener has
    nearly heard everything. ``follow`` takes the text from another thread and does that itself.
    To interrupt, stop asking for audio; ``heard`` tells what has been said by then.
    """

    def __init__(self, backend: ChunkedBackend, voice: str, *, voice_path: str | Path | VoiceFiles,
                 speed: float = 1.0, sentence_pause: float = SENTENCE_PAUSE, trim: bool = False,
                 style: Style | None = None, markdown: bool = True, phrasing: float | None = 0.0,
                 pitch: float = 0.0):
        """``trim`` leaves out the silence before the first word, ``markdown`` removes Markdown."""
        self._check(voice)
        self.backend, self.speed, self.pitch = backend, check_speed(speed), pitch
        self.made = 0  # samples
        self._spoken: list[Spoken] = []  # where every word begins and ends, if the model tells
        self._saying: tuple[list[int], Sequence[int]] = [], ()  # the tokens of the next chunk, and how long they are
        self._manner = Manner(voice_path, style or Style(), backend.voice_dim, backend.sample_rate)
        self._voice = None  # what the model gets of it for this sentence
        self._vocab = load_vocab(backend.vocab_path)
        self._clock = Clock(self._vocab)
        self._commas = {self._vocab[c] for c in ",;:—…" if c in self._vocab}
        self._hop = backend.sample_rate // FRAME_RATE
        self._pauses = sentence_pause, sentence_pause + PARAGRAPH_PAUSE - SENTENCE_PAUSE
        self._trim, self._markdown = trim, markdown
        self._phrasing = voice, phrasing  # for the pauses that the text does not show
        self._text = ""
        self._aside = 0  # so much of the text has been spoken and need not be read again,
        self._behind = 0, 0  # with so many words and sounds
        self._within: str | None = None  # the mood that goes on after it, if that is inside a paragraph
        self._settle_at = SETTLE  # the length of the rest at which more of it is put aside
        self._seen = 0  # so much of the text has been looked at
        self._open = "", ""  # the last piece of the text: what is certain, and the rest
        self._words = 0  # spoken so far
        self._sounds = 0  # played so far
        self._sound_end = 0  # samples after the last of them
        self._rest = 0.0  # seconds of silence that it needs
        self._log = [(0, 0)]  # samples and words after each chunk
        self._states: dict | None = None  # of the model after the last word
        self._begin = 0  # the token of the sentence with which this run of the model began
        self._frames: dict[int, int] = {}  # up to a token of this run
        self._last: tuple = None, None, None  # states, input and result of the last step
        self._chunk = FIRST_CHUNK
        self._stopped = False  # by pause(), after this many words:
        self._paused = 0
        self._gap = 0.0  # silence before the next chunk, in seconds
        self._late = False  # the listener already waits in silence
        self._hurry = self._plenty = False  # how much the next words are needed,
        self._followed = False  # if ``follow`` knows that
        self._patience = 0.0  # how long the listener may wait for the next words, in seconds

    # How a text is read. The Pro edition does this in another way, see live_reader.py

    def _check(self, voice: str) -> None:
        if not is_vietnamese_voice(voice):
            raise ValueError(f"Live speech needs a Vietnamese voice (vf_* or vm_*), not {voice!r}.")

    def _certain(self, text: str) -> int:
        return certain(text)

    def _split(self, text: str) -> list[str]:
        return _split(text)

    def _tokens(self, sentence: str) -> tuple[list[int], list[int]]:
        return _tokens(sentence, self.backend.vocab_path)

    def _said_for(self, sentence: str) -> int | None:
        """How many words the voice says for a sentence; None if ``find_words`` can count them."""
        return None

    @property
    def _read_words(self) -> int:
        """So many words have been read, and nothing can change them any more."""
        return self._words

    @property
    def tags(self) -> Tags:
        """Those that have an effect with this voice and style."""
        return self._manner.tags

    def feed(self, text: str) -> Iterator[np.ndarray]:
        """The audio that can be made now that this text has been added."""
        self._text += text
        waiting = len(self._text) - self._aside
        if waiting > SILENT and len(self._text) - self._seen < waiting // 100:
            return  # to read all of it again for every letter would take forever
        self._seen = len(self._text)
        self._settle()
        yield from self._speak(self._sentences())

    def finish(self, text: str = "") -> Iterator[np.ndarray]:
        """The rest of the audio: no more text than this will come."""
        self._text += text
        yield from self._speak(self._sentences(final=True))

    def pause(self, everything: bool = False) -> Iterator[np.ndarray]:
        """Say what is certain and end it like a phrase, so that silence can follow.

        The voice stops at the end of the sentence if that has come, else where a sound is wanted,
        else after the last comma, else before the last word that often opens a phrase, else after
        the last word that can end one. Numbers and foreign words at the end of a sentence are said, too, although more
        text could still change how they are read: to wait for it would be worse. With ``everything`` also those that
        are not at the end of a sentence.
        """
        made = self.made
        yield from self._pause(everything)
        if everything and self.made == made:
            yield from self._say_all()

    def _say_all(self) -> Iterator[np.ndarray]:
        """All that is there, as if it was the end of the text."""
        text, within = self._ahead()
        text = _HALF.sub("", text)
        if not self._marked(f"{text}\n\nabc").endswith("abc"):
            return  # inside a program
        before = self._words, self._sounds
        yield from self._speak(self._sentences(text=text))
        if (self._words, self._sounds) != before:
            # What has been said is never looked at again: with more text behind it, it could be read otherwise.
            self._aside, self._behind, self._settle_at = self._aside + len(text), (self._words, self._sounds), SETTLE
            self._within = self._parts(self._marked(text), within)[-1].mood
            self._stopped, self._paused = True, self._words
            self._patience, self._frames, self._states = PAUSE_WAIT, {}, None

    def _pause(self, everything: bool) -> Iterator[np.ndarray]:
        sentences = list(self._sentences())
        rest = self._open[1]
        if _ENDED.search(rest) or everything and any(map(str.isalnum, rest)):
            yield from self._say_all()
            return
        if not sentences or sentences[-1].complete:
            return
        before = sentences[:-1]
        last: _Sentence | None = sentences[-1]
        first = self._behind[0] + sum(len(s.ends) for s in before)
        text, rest = self._open
        if end := _SENTENCE_END.match(rest):
            text = self._add_pauses(self._split(_closed(text + rest[: end.end()]))[-1])
            ids, ends = self._tokens(text)
            ids, _ = light_commas(ids, self._vocab, self._phrasing[0])
            last = sentences[-1]._replace(text=text, ids=ids, ends=ends, complete=True)
        else:
            last = self._phrase(sentences[-1], self._read_words - first, max(self._paused - first, 0), rest)
        if last:
            yield from self._speak([*before, last])
            self._stopped, self._paused = True, self._words
            self._patience, self._frames = PAUSE_WAIT, {}
            if end:
                self._states = None

    def follow(self, pieces: queue.Queue, played: Callable[[], int],
               clock: Callable[[], float] = time.monotonic) -> Iterator[np.ndarray]:
        """Speak the text that another thread puts into the queue, until it puts None.

        An empty text means that no more will come for a while: what is there is spoken at once.
        ``played`` tells how many samples the listener has heard so far. When that shows that the
        text is late, a ``pause`` is made; START_WAIT, RESERVE and PAUSE_WAIT say when.
        """
        def left() -> float:
            return (self.made - played()) / self.backend.sample_rate

        made, due, idle, news = 0, 0.0, True, 0  # idle: nothing can be said before more text comes
        self._followed = True
        came = usual = 0.0  # when the last text came; ``due`` if more of it comes
        while True:
            try:
                text = pieces.get(timeout=None if idle else max(due - clock(), 0.0))
            except queue.Empty:
                silent = came + (NUMBER_WAIT if _NUMBER.search(self._text[-20:]) else STALLED)
                stalled = clock() >= silent
                patience = -RESERVE if stalled else self._patience
                # It may be played later than it was made. ``played`` may be a little behind.
                if left() + min(patience, 0.0) > 0.05:
                    due = clock() + left() + patience
                    continue
                # First the words that only lack what the decoder looks ahead: their pitch changes
                # by 0.1 semitone at most, and the text may come before the voice has to stop.
                self._late, self._plenty = left() <= 0, False
                sentences = list(self._sentences())
                if not (stalled or _ENDED.search(self._open[1])):
                    self._hurry = True
                    yield from self._speak(sentences)
                    self._hurry = False
                paused = self.made == made
                if paused:
                    yield from self.pause(everything=stalled)
                if self.made == made:
                    idle, due = stalled, silent
                elif paused and not stalled:  # what is left follows without a hole
                    made, usual = self.made, clock() + left() + self._patience
                    due = max(silent, clock() + left() - RESERVE)
            else:
                came = clock()
                while text is not None and news < AT_ONCE and not pieces.empty():
                    self._text += text
                    news += len(text)
                    text = pieces.get()
                self._late, self._plenty = left() <= 0, left() > PLENTY
                if text is None:
                    yield from self.finish()
                    return
                news += len(text)
                if self._plenty and text and news < NEWS:
                    self._text += text
                    idle = False  # it is looked at when little is left to hear, if nothing more comes until then
                    continue
                news = 0
                yield from self.feed(text) if text else self.pause(everything=True)
                idle, due = False, usual if made else clock() + START_WAIT
            if self.made > made:
                made, due = self.made, clock() + left() + self._patience
                usual = due

    def heard(self, samples: int, tags: bool = False) -> str:
        """The text that has been spoken after so many samples, without Markdown.

        ``tags`` keeps those that had an effect.
        """
        i = min(max(bisect_left(self._log, (samples, 0)), 1), len(self._log) - 1)
        (start, before), (stop, after) = self._log[max(i - 1, 0)], self._log[i]
        words = before + (after - before) * min((samples - start) / max(stop - start, 1), 1)
        text = self._marked()
        ends = [m.end() for m in re.finditer("[^\\s\ue000-\uf8ff]+", text)]
        n = bisect_right(ends, words, key=lambda end: self._count(text[:end]))
        text = text[: ends[n - 1]] if n else ""
        return self._manner.tags.spell(text) if tags else drop_marks(text)

    @property
    def words(self) -> list[Word]:
        """The words that have been said, as they were written, and where they are in the sound, in seconds."""
        parts = self._parts(re.sub(r"\n+$", "\n", self._marked()))
        pieces = ((part.text, self._split(_closed(part.text))) for part in parts)
        return find_words(pieces, self._spoken, self.backend, self._said_for)

    # Text

    def _marked(self, text: str | None = None) -> str:
        """The plain text, with marks for the tags."""
        return _plain(self._manner.tags.mark(self._text if text is None else text), self._markdown)

    def _parts(self, text: str, within: str | None = None) -> list[_Part]:
        """The parts of a marked text that are normalized one by one.

        ``within`` is the mood that goes on if the text begins inside a paragraph.
        """
        between, before = self._pauses
        out = []
        pause, mood = (before, self._manner.mood) if within is None else (between, within)
        for paragraph in text.split("\n\n"):
            for segment in self._manner.tags.segments(paragraph, mood):
                start = 0
                for piece in _pieces(segment.text):
                    stop, last = start + len(piece), len(segment.text)
                    here = [(at - start, name) for at, name in segment.sounds
                            if start <= at < stop or at == stop == last]
                    out.append(_Part(piece, pause, segment.mood, here))
                    start, pause = stop, between
            pause, mood = before, self._manner.mood
        return out

    def _add_pauses(self, sentence: str, final: bool = True) -> str:
        """The sentence with the pauses that the voice makes on its own; unfinished, only what is settled of it."""
        if self._phrasing[1] == 0:
            return sentence if final else sentence.rstrip(_ENDS + " ")
        return _with_pauses(sentence, *self._phrasing, final)

    def _length(self, text: str) -> int:
        """How many words are spoken for a part."""
        return sum(len(self._tokens(sentence)[1]) for sentence in self._split(_closed(text)))

    def _count(self, text: str) -> int:
        """How many words are spoken for a marked text."""
        return sum(self._length(part.text) for part in self._parts(text))

    def _settle(self) -> None:
        """Put aside what has been spoken, so that a long text does not have to be read from its start for every
        piece that comes. It is cut only where both halves on their own are read like the whole, now and later."""
        text, within = self._ahead()
        if len(text) < self._settle_at:
            return
        self._settle_at = len(text) + SETTLE // 2
        parts = self._parts(self._marked(text), within)  # the last of them is still being written
        spoken: list[tuple[int, int]] = [self._behind]  # words and sounds after each part, as far as all of them have been heard
        for part in parts[:-1]:
            words, sounds = spoken[-1][0] + self._length(part.text), spoken[-1][1] + len(part.sounds)
            if words > self._words or sounds > self._sounds:
                break
            spoken.append((words, sounds))
        cuts = [m.end() for m in _CUT.finditer(text.rstrip())]

        def until(cut: int) -> tuple[str, list[_Part]]:
            marked = self._marked(text[:cut]).rstrip("\n")
            return marked, self._parts(marked, within)

        # The last cut with no more than has been spoken before it, or one of those before that.
        last = bisect_left(cuts, len(spoken), key=lambda cut: len(until(cut)[1]))
        for cut in cuts[max(last - 8, 0) : last][::-1]:
            head, rest = text[:cut], text[cut:]
            (marked, before), after = until(cut), self._marked(rest)
            n = len(before)
            if before != parts[:n]:
                continue
            if "\n" in head[len(head.rstrip()) :]:
                if not _BEGINS.match(after):
                    continue  # it may still turn out to go on with the line before
                goes_on = None
            else:
                if not _GOES_ON.match(rest) or _TAGGED.search(marked.split("\n\n")[-1]):
                    continue
                goes_on = parts[n].mood
            if self._parts(after, goes_on) == parts[n:]:
                self._aside, self._behind, self._within = self._aside + cut, spoken[n], goes_on
                self._settle_at = len(rest) + SETTLE
                return

    def _ahead(self) -> tuple[str, str | None]:
        """The text that has not been put aside, and the mood that goes on in it if it begins inside a paragraph."""
        text = self._text[self._aside :]
        return text, None if re.match(r"\s*\n", text) else self._within

    def _sentences(self, final: bool = False, text: str | None = None) -> Iterator[_Sentence]:
        """All that is certain and has not been put aside; all of it if it is ``final``, or this ``text`` from there on."""
        rest, within = self._ahead()
        if text is not None:
            final = True
        else:
            text = rest if final else _LAST_TAG.sub("", rest)
        parts = self._parts(re.sub(r"\n+$", "\n", self._marked(text)), within)
        for n, (part, pause, mood, sounds) in enumerate(parts):
            complete = final or n < len(parts) - 1
            end = len(part)
            if not complete:
                end = self._certain(part)
                self._open = part[:end], part[end:]
            places = [(min(self._length(part[:at]), self._length(part[:end])), name)
                      for at, name in sounds if at <= end]
            first = 0
            for i, text in enumerate(sentences := self._split(part if complete else _closed(part[:end]))):
                known = complete or i < len(sentences) - 1
                settled = self._add_pauses(text, known)
                # The words after the settled ones are only there because they can change a reading.
                text = " ".join([settled, *text.split()[len(settled.split()) :]])
                ids, ends = self._tokens(text)
                last = first + len(ends)
                # A sound between two sentences of a part belongs to the first of them.
                here = [(k - first, name) for k, name in places if first < k <= last or k == first == 0]
                if not known:  # without the mark after the last word, which is not certain
                    n = len(self._tokens(settled)[1])
                    ids, ends = ids[: ends[n - 1] - (2 if n == len(ends) else 1)], ends[: n - 1]
                ids, end = light_commas(ids, self._vocab, self._phrasing[0], final=known)
                if end < len(ids):
                    ids, ends = ids[:end], [e for e in ends if e <= end]
                yield _Sentence(text, ids, ends, pause, known, mood, here)
                pause, first = self._pauses[0], last
            if places and not first:  # nothing but sounds
                yield _Sentence("", [], [], pause, True, mood, places)

    def _phrase(self, s: _Sentence, said: int, begin: int, rest: str) -> _Sentence | None:
        """The sentence up to the best place for a pause, or None if it is too early for one.

        ``said`` words have been spoken, and the phrase began with the word ``begin``.
        """
        comma, space = self._vocab[","], self._vocab[" "]
        ids, ends = self._tokens(s.text)  # also what is not settled
        ids, _ = light_commas(ids[:-2], self._vocab, self._phrasing[0], final=False)
        s = s._replace(ids=ids, ends=ends[:-1])
        ids = [*s.ids, comma if re.match(r"\W*[,;:–—-]", rest) else space]
        ends = [*s.ends, len(ids)]
        sounds = [k for k, _ in s.sounds]
        words = [w.strip(_MARKS) for w in s.text.split()] + re.findall(r"\w+", rest)[:1]
        words += [""] * len(ends)  # a foreign word can be read as several

        def worth(i: int) -> int:
            word, following = words[i : i + 2]
            if i + 1 in sounds:
                return 5
            if ids[ends[i] - 1] != space:
                return 4
            if i < begin + 2 or belong_together(word, following):  # two words are no phrase
                return 0
            if following in _BEFORE | _MAYBE_BEFORE:
                return 3 if following in _BEFORE else 2
            return word not in _NOT_AFTER

        i = max(range(said, len(ends)), key=lambda i: (worth(i), i), default=None)
        if i is None or not worth(i):
            return None
        return self._until(s._replace(ids=ids, ends=ends), i + 1)

    def _until(self, s: _Sentence, n: int) -> _Sentence:
        """The first ``n`` words of a sentence, ending like a phrase: with their mark or a comma."""
        if s.complete and n == len(s.ends):
            return s
        end = s.ends[n - 1]
        mark = s.ids[end - 1]
        silent = mark not in (self._vocab[" "], self._vocab.get(LIGHT_COMMA))
        ids = [*s.ids[: end - 1], mark if silent else self._vocab[","]]
        sounds = [(k, name) for k, name in s.sounds if k <= n]
        return s._replace(ids=ids, ends=s.ends[:n], complete=True, sounds=sounds)

    # Audio

    def _speak(self, sentences: Iterable[_Sentence]) -> Iterator[np.ndarray]:
        """The audio of the words that have not been spoken yet, as far as it is certain."""
        words, sounds = self._behind
        for s in sentences:
            first, words = words, words + len(s.ends)
            for k, name in s.sounds:
                sounds += 1
                if sounds <= self._sounds:
                    continue
                if self._words < first + k:
                    if k > len(s.ends):
                        return  # the mark before the sound is not certain
                    yield from self._say(self._until(s, k), self._words - first)
                    if self._words < first + k:
                        return
                if len(audio := self._play(name, s, k)):  # a short pause is there already
                    yield audio
            if self._words < words:
                yield from self._say(s, self._words - first)
                if self._words < words:
                    return

    def _wait(self, seconds: float) -> None:
        """Silence before the next chunk, unless it is the first or the listener has waited already."""
        self._gap = seconds if self.made and not self._late else 0.0

    def _play(self, name: str, s: _Sentence, k: int) -> np.ndarray:
        """A sound or a pause after ``k`` words of a sentence."""
        inside = k and not (s.complete and k == len(s.ends))  # then the phrase has ended with a pause
        if (seconds := pause_of(name)) is not None:
            if self.made and self._sound_end != self.made:
                seconds -= OWN_PAUSE
            sound = np.zeros(round(max(seconds, 0.0) * self.backend.sample_rate), np.float32)
            wait, self._rest = 0.0, 0.0 if inside else EDGE  # nothing comes on top of it
        else:
            sound = self._manner.sound(name)
            before, self._rest = next(v for kind, v in AROUND.items() if name.startswith(kind))
            wait = 0.0 if inside else max(before - EDGE, (self._pauses[0] if k else s.pause) / 2)
        self._wait(wait)
        self._sounds += 1
        self._trim = False
        audio = self._out(sound, 0)
        self._sound_end = self.made
        # The sentence may go on, but with a new phrase.
        self._frames, self._paused = {}, self._words
        return audio

    def _say(self, s: _Sentence, said: int) -> Iterator[np.ndarray]:
        """A sentence of which so many words have been spoken."""
        at = s.ends[said - 1] if said else 0
        rest = s.ids[at:]
        enough = s.complete or len(rest) >= ENOUGH_TOKENS or not self._commas.isdisjoint(rest)
        if self._stopped and not enough:
            return
        after_sound = self._sound_end == self.made
        if not said or self._stopped or after_sound:  # in silence: only here the voice can change
            colour = self._manner.colour(s.mood) if "colour" in self.backend.controls else None
            more: dict = {} if colour is None else {"colour": colour}
            if self.pitch:
                more["pitch"] = self.pitch
            self._voice = self.backend._voice_input(self._manner.vector(s.mood), self.speed, **more)
            self._last = None, None, None  # it was made with the voice before
        self._stopped = False
        if said:
            self._wait(self._rest if after_sound else 0.0)
        else:
            self._wait(self._rest - EDGE if after_sound else s.pause)
            self._states = None
        yield from self._read(s, at)

    def _read(self, s: _Sentence, at: int) -> Iterator[np.ndarray]:
        """The audio of a sentence from its token ``at`` on, in the parts of split_vi_text."""
        begin = 0
        for part in _cut_long(s.ids, self._vocab, 0.0):
            cut, shift = begin + part.stop - part.start, begin - part.start
            stop = cut
            if not s.complete and cut == len(s.ids):  # a comma in the second half may end the part
                half = max(MAX_TOKENS // 2 + 1, part.start) + shift
                stop = next((i for i in range(cut, half, -1) if s.ids[i - 1] in self._commas), min(half, cut))
            if at < cut and (self._states is None or self._begin != begin):
                if not self._start(part.ids, at - shift, s.complete):
                    return
                self._begin = begin
            while at < cut:
                ends = [e - shift for e in (*s.ends, cut) if at < e <= stop]
                n = self._reach(part.ids, at - shift, ends, s.complete)
                if not n:
                    return
                audio, self._states = self._step(part.ids, at - shift, n)
                self._chunk = min(self._chunk + CHUNK_GROWTH, MAX_CHUNK)
                self._frames[at - shift + n] = self._frames.get(at - shift, 0) + len(audio) // self._hop
                words = sum(at < e <= at + n for e in s.ends)
                self._saying = s.ids[at : at + n], self._states.get("frames", ())
                at += n
                yield self._out(audio, words)
            begin = cut

    def _start(self, ids: list[int], at: int, complete: bool) -> bool:
        """Begin a run of the model at a token. Those before it are only context."""
        if at and not complete and len(ids) - at < LOOKAHEAD_TOKENS:
            return False
        sound = {k: v for k, v in (self._states or {}).items() if k in VOCODER_STATES}
        self._states, self._frames = self.backend._init_states(), {}
        if at:
            self._states = {**self._step(ids, 0, at)[1], **sound}
        return True

    def _step(self, ids: list[int], at: int, n: int) -> tuple[np.ndarray, dict]:
        window = ids[at : at + n + LOOKAHEAD_TOKENS]
        states, tried, result = self._last
        assert self._states is not None  # _start has been here
        if states is not self._states or tried != (n, window):
            result = self.backend._step(window, n, self._voice, self._states)
            self._last = self._states, (n, window), result  # _frame often tries the next step
        return result

    def _reach(self, ids: list[int], at: int, ends: list[int], complete: bool) -> int:
        """How many tokens from ``at`` on have their final sound; 0 if that takes more text.

        LOOKAHEAD_TOKENS more tokens are always enough. With less it depends on how long they last.
        """
        sure = [e for e in ends if complete or len(ids) - e >= LOOKAHEAD_TOKENS]
        if sure and (sure[-1] == ends[-1] or sure[-1] - at >= FIRST_CHUNK):
            return next((e for e in sure if e >= at + self._chunk), sure[-1]) - at
        if self._plenty:
            return 0
        near = [e for e in ends if len(ids) - e >= ENCODER_TOKENS]  # their length is final
        if near and self._hurry:  # but one or two words are no phrase
            return near[-1] - at if self._words - self._paused + len(near) > 2 else 0
        if len(near) > 1:
            last = self._frame(ids, at, near[-1])
            pace = (last - self._frames.get(at, 0)) / (near[-1] - at)
            for e in near[-2::-1]:
                # Every try is a run of the model, so leave out those that will hardly do.
                if e not in self._frames and (near[-1] - e) * pace < DECODER_FRAMES:
                    continue
                if last - self._frame(ids, at, e) >= DECODER_FRAMES:
                    return e - at
        return 0

    def _frame(self, ids: list[int], at: int, end: int) -> int:
        """The frame at which the token ``end`` begins, by the predicted durations."""
        if end not in self._frames:
            audio, _ = self._step(ids, at, end - at)
            self._frames[end] = self._frames.get(at, 0) + len(audio) // self._hop
        return self._frames[end]

    def _out(self, audio: np.ndarray, words: int, speech: bool = False) -> np.ndarray:
        """A chunk with the silence before it, written down for ``heard`` and ``words``. It is ``speech`` if it has words,
        or a part of one."""
        rate, whole = self.backend.sample_rate, len(audio)
        if self._trim:
            loud = np.flatnonzero(np.abs(audio) > 0.01)
            audio = audio[max(0, (loud[0] if loud.size else len(audio)) - rate // 50) :]
            self._trim = not loud.size
        silence = np.zeros(round(self._gap / self.speed * rate), dtype=np.float32)
        (ids, frames), self._saying = self._saying, ([], ())
        self._spoken += self._clock.hear(ids, frames, self.made + len(silence) + len(audio) - whole, self._hop)
        for part, n in ((silence, 0), (audio, words)):
            if len(part):
                self.made += len(part)
                self._words += n
                self._log.append((self.made, self._words))
        self._gap, self._late, self._patience = 0.0, False, -RESERVE
        audio = np.concatenate([silence, audio])
        return self._manner.add_breaths(audio) if words or speech else audio
