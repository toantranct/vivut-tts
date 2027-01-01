"""Vietnamese and English in one text, for the Pro edition: a language and sounds for every word.

``textnorm_vi`` reads a word that could be Vietnamese as Vietnamese, also "the", "a" and "I am" in the
middle of an English sentence. Here the whole sentence decides: how a word is spelled, how common it
is in either language, and that few sentences change between them after every word. English words get
English sounds, not those that Vietnamese people give them.

bilingual_words.json has how often a word that can be a Vietnamese syllable without its marks comes in the
Vietnamese sentences that the voices have learned from, and in English sentences that were written like them.
"""
from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from .split import _normalize, read_pieces
from .textnorm_en import normalize_en
from .textnorm_vi import _READINGS, _bare, _pipeline, _vietnamese_reading

WORDS = Path(__file__).with_name("bilingual_words.json")
CHANGE = 3.2  # the price of another language than that of the word before, in nats
START = (-0.2, -1.7)  # log-probability that a sentence begins in Vietnamese, in English
UNSEEN = 2e-6  # the share of a word that is not in the table
_WORD = re.compile(r"[^\W\d_]+(?:['’][a-z]+)?")

# English clauses in a text: a run of English words with at least one of these is a sentence and not
# only a term, so that its numbers are said in English too.
_GRAMMAR = frozenset("""the a an is are was were be been am i you he she it we they my your his her our their this that
these those of to in on at for with from by and or but not don't doesn't didn't isn't aren't wasn't can can't could
will won't would should have has had haven't do does did what when where who how why which please let's there here as
if than then so just about into over up down out all any some no yes i'm it's you're we're they're i've i'll that's
what's me him them us""".split())
_LETTERS = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")
_CLAUSE_END = re.compile(r"[.!?…:;]+[\"'”’)\]]*$")
_ABBREVIATION = re.compile(r"(?:^|\W)(?:mr|mrs|ms|dr|prof|st|vs|no|dec|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|p\.?m|a\.?m|[a-z])\.$", re.I)
# What has to be written out before it can be read; a clause of plain words stays as it is.
_WRITTEN = re.compile(r"[\d&@#%$€£+=/]|\b(?:Mr|Mrs|Ms|Dr|Prof|St|vs|etc|approx|Inc|Ltd|Co|dept|[Nn]o|[a-z]\.[a-z])\."
                      r"|\b[A-Z]{2,5}s?\b|\b(?:[A-Z]\.){2}")


class Word(NamedTuple):
    text: str  # with the marks around it
    sounds: str  # IPA, with the same marks
    english: bool


@lru_cache(maxsize=1)
def _table() -> dict:
    return json.loads(WORDS.read_text(encoding="utf-8"))


@lru_cache(maxsize=1 << 14)
def _scores(word: str) -> tuple[float, float]:
    """How likely the word is in Vietnamese and in English, as logarithms."""
    if not word.isascii():
        return 0.0, -30.0
    if "'" in word:
        return -30.0, 0.0
    if len(word) == 1 and word not in "ai":  # a letter
        return -6.0, -6.0
    if not _vietnamese_reading(word) and word not in _READINGS:  # "veo": sea-g2p does not know it
        return -14.0, -6.0
    t = _table()
    vietnamese, english = t["vi"].get(word, 0) / t["nvi"], t["en"].get(word, 0) / t["nen"]
    return math.log(vietnamese + UNSEEN), math.log(english + UNSEEN)


def _paths(words: list[str]) -> tuple[list[list[int]], list[float]]:
    """All ways to change between the languages at once: for every word after the first, the language of the one
    before it if its own is Vietnamese and if it is English; and how good the best way to either end is."""
    best, before = [START[k] + _scores(words[0])[k] for k in (0, 1)], []
    for word in words[1:]:
        score, row, new = _scores(word), [], []
        for k in (0, 1):
            ways = [best[j] - (CHANGE if j != k else 0) for j in (0, 1)]
            row.append(int(ways[1] > ways[0]))
            new.append(ways[row[-1]] + score[k])
        before.append(row)
        best = new
    return before, best


def are_english(words: list[str]) -> list[bool]:
    """Which words of a sentence are English: the likeliest of all ways to change between the languages."""
    if not words:
        return []
    before, best = _paths(words)
    out = [int(best[1] > best[0])]
    for row in reversed(before):
        out.append(row[out[-1]])
    return [bool(k) for k in reversed(out)]


def _english_sounds(words: list[str]) -> list[str]:
    def convert(text: str) -> list[str]:
        return str(_pipeline().g2p.convert(f"<en>{text}</en>", prefer_vi=True)).split()

    sounds = convert(" ".join(words))
    if len(sounds) != len(words):  # a word that sea-g2p splits
        sounds = ["".join(convert(w)) for w in words]
    return sounds


@lru_cache(maxsize=1 << 14)
def _vietnamese_sounds(word: str, bare: str) -> str:
    sounds = str(_pipeline().g2p.convert(word, prefer_vi=True))
    reading = _READINGS.get(bare) or (_vietnamese_reading(bare) if bare.isascii() else "")
    if reading:
        sounds = sounds.replace(_bare(sounds), reading) if _bare(sounds) else reading
    return "".join(sounds.split())


def phonemize_words(text: str, normalized: bool = False) -> list[Word]:
    """The words of a Vietnamese, English or mixed sentence. Joined with spaces their sounds are what
    ``tokenize_ipa`` takes. ``normalized`` when the text comes from ``normalize_mixed`` already."""
    norm = text if normalized else normalize_mixed(text)
    words = re.sub("</?en>", "", norm).split()
    # Letters that are spelled: the normalizer has put "<en>...</en>" around them.
    spelled, inside = [], False
    for word in norm.split():
        inside = inside or "<en>" in word
        spelled.append(inside)
        inside = inside and "</en>" not in word
    if len(spelled) != len(words):
        spelled = [False] * len(words)
    found = [_WORD.search(w) for w in words]
    bare = [m[0].replace("’", "'") if m else "" for m in found]
    tags = iter(are_english([b for b in bare if b]))
    # None for what has no letters: it goes with the words around it.
    english = [(next(tags) or s) if b else None for b, s in zip(bare, spelled)]
    out, i = [], 0
    while i < len(words):
        if not english[i]:
            out.append(Word(words[i], _vietnamese_sounds(words[i], bare[i]), False))
            i += 1
            continue
        end = i
        while end < len(words) and english[end] is not False:
            end += 1
        while english[end - 1] is None:
            end -= 1
        out += [Word(w, s, True) for w, s in zip(words[i:end], _english_sounds(words[i:end]))]
        i = end
    return out


def english_clauses(text: str) -> list[tuple[int, int]]:
    """Where the English clauses of a line begin and end.

    A clause has three English words in a row, one of them of English grammar, or no Vietnamese word at
    all. The numbers in it belong to it, and those at its end if no Vietnamese word follows. "Gửi file PDF
    lúc 3pm" has none: Vietnamese people say such numbers in Vietnamese.
    """
    spans = [m.span() for m in re.finditer(r"\S+", text)]
    tokens = [text[a:b] for a, b in spans]
    bare = {}  # not for numbers, signs and single letters: they go with the words around them
    for i, token in enumerate(tokens):
        found = _LETTERS.findall(token)
        word = max(found, key=len).lower().replace("’", "'") if found else ""
        if word and not any(c.isdigit() for c in token) and (len(word) > 1 or word in "ai"):
            bare[i] = word
    english = dict(zip(bare, are_english(list(bare.values()))))
    ends = [i + 1 for i, t in enumerate(tokens) if _CLAUSE_END.search(t) and not (_ABBREVIATION.search(t) and i + 1 < len(tokens))]
    out, first = [], 0
    for end in [*ends, *([len(tokens)] if not ends or ends[-1] < len(tokens) else [])]:
        only = all(english.get(i, True) for i in range(first, end))
        i = first
        while i < end:
            if not english.get(i, False):
                i += 1
                continue
            stop = i
            while stop < end and english.get(stop, True):
                stop += 1
            begin = first if not any(k in english for k in range(first, i)) else i
            last = stop
            while last < end and last - 1 not in english and not re.search(r"[,.;:!?]\W*$", tokens[last - 1]):
                last -= 1  # a number before a Vietnamese word is said in Vietnamese
            own = [bare[k] for k in range(begin, last) if k in bare]
            grammar = any(w in _GRAMMAR for w in own)
            if grammar and len(own) >= 3 or only and (len(own) >= 2 or grammar):
                out.append((spans[begin][0], spans[last - 1][1]))
            i = stop
        first = end
    return out


def normalize_mixed(text: str) -> str:
    """``normalize_vi`` for any input, but English clauses with numbers or abbreviations are written out in English,
    between ``<en>`` and ``</en>``."""
    parts, done = [], 0
    for begin, end in english_clauses(text):
        raw = text[begin:end]
        if not _WRITTEN.search(raw):
            continue
        before, said = text[done:begin], normalize_en(raw)
        if before.strip():
            norm = _normalize(before)
            if norm.endswith(".") and before.rstrip()[-1] not in ".!?…":  # here the sentence goes on
                norm = norm[:-1] + ("," if before.rstrip()[-1] in ":;," else "")
            parts.append(norm)
        said = re.sub(r"(?<=[^\W\d_])-(?=[^\W\d_])", " ", said)
        if text[end:].strip() and re.search(r"[,;:]\W*$", raw) and not re.search(r"[,.!?…]\W*$", said):
            said += ","
        words = re.sub(r"[^\w)\]]+$", "", said)
        if any(c.isalnum() for c in words):  # the marks behind it end the sentence, not only the English
            parts.append(f"<en>{words}</en>{said[len(words):].rstrip()}")
        done = end
    if text[done:].strip():
        parts.append(_normalize(text[done:]))
    return " ".join(p for p in parts if p)


def split_mixed(text: str) -> list[str]:
    """The sentences of a text of any length that can be read, normalized, as ``phonemize_words`` takes them."""
    return [sentence for _, sentences, _ in read_pieces(text, normalize_mixed) for sentence in sentences]


# For a text that is still being written

_AROUND = "\"'“”‘’()[]{}«».,;:!?…"
_PLAIN_WORD = re.compile(r"[^\W\d_]+(?:['’][a-z]+)?")
_SENTENCE_END = re.compile(r"[.!?…][\"'”’)»\]]*$")
_VOWEL = re.compile(r"[aeiouyà-ỹ]")


def _is_plain(word: str) -> bool:
    """A word in small letters of either language, and no short form such as "Tp" and "Ms": it is read as it stands there."""
    return (bool(_PLAIN_WORD.fullmatch(word)) and word[1:] == word[1:].lower() and bool(_VOWEL.search(word.lower()))
            and (len(word) > 1 or not word.isascii() or word in "ai"))


def _settled(words: list[str]) -> int:
    """How many words from the first one on have their language, whatever follows them: the best ways through the
    sentence are the same up to there, whether it goes on in Vietnamese or in English."""
    if not words:
        return 0
    before, best = _paths(words)
    if abs(best[1] - best[0]) > CHANGE + 1e-6:  # one of them leads to both
        return len(words)
    ways, n = (0, 1), len(words)
    while ways[0] != ways[1] and n > 1:
        n -= 1
        ways = before[n - 1][ways[0]], before[n - 1][ways[1]]
    return n if ways[0] == ways[1] else 0


def certain_mixed(text: str) -> int:
    """How much of an unfinished text is read in the same way whatever comes next.

    That part ends with a plain word whose language is settled. Numbers, abbreviations and signs are only certain when
    two more words follow, or one that is clearly Vietnamese after a foreign name. Beside English words it
    also has to be clear whether these are an English clause, since then the number is said in English, too.
    The mark after the last word is not certain, as in ``certain`` of live.py.
    """
    found = list(re.finditer(r"\S+", text))
    if found and not re.search(r"[\s,;:!?.…)”»]\W*$", text):
        found.pop()  # there may be more letters
    begin = next((i for i in range(len(found) - 1, 0, -1) if _SENTENCE_END.search(found[i - 1][0])), 0)  # of the last sentence
    words, open_, ready, wait, foreign = [], [], [], 0, False
    for i, m in enumerate(found):
        word = m[0].strip(_AROUND)
        plain = _is_plain(word)
        if plain:
            wait = 1 if word in ("a", "i") else wait - (2 if foreign and not word.isascii() else 1)  # in a chat "a" is "anh"
        elif word:
            wait, foreign = 2, len(word) > 1 and word.isalpha() and not word.isupper()
        if i >= begin:
            if plain:
                words.append(word.lower().replace("’", "'"))
            else:
                open_.append((i, len(words)))  # so many words before it
        ready.append((wait <= 0 and plain, len(words)))
    known, last = _settled(words), len(found)
    english = are_english(words)
    for i, n in open_:
        # The words around it that may be one clause with it.
        low = high = n
        while low and english[low - 1]:
            low -= 1
        while high < len(words) and english[high]:
            high += 1
        if low == high or high < known and high < len(words):
            continue  # there is no English beside it, or a Vietnamese word has ended it
        if high - low >= 3 and high >= n + 1 and not _GRAMMAR.isdisjoint(words[low:high]):
            continue
        last = min(last, i)
    for i in range(last - 1, -1, -1):
        good, n = ready[i]
        # That part is read on its own, so its last words must not need those behind them.
        if good and (i < begin or n <= known and are_english(words[:n]) == english[:n]):
            return found[i].start() + len(found[i][0].rstrip(_AROUND))
    return 0
