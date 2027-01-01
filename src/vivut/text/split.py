"""From a text of any length to the parts that the model speaks in one go."""
from __future__ import annotations

import json
import logging
import re
import unicodedata
import warnings
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .phrasing import LIGHT_COMMA, add_pauses, light_commas
from .textnorm_vi import VI_TOKEN_IDS, is_vietnamese_voice, normalize_vi, text_to_vi_ids
from .textnorm_vi_rules import without_markdown

# Vietnamese models are trained on single sentences of at most 28 syllables, which is about this
# many tokens (data/vi/build_corpus.py), so longer text is spoken in parts.
MAX_TOKENS = 150
# The rest of a sentence that is cut starts this many tokens before the cut. They only give the
# model its context back: without them it would start a new phrase, and F0 would jump.
CONTEXT_TOKENS = 48
# With this look-ahead a chunk is exactly what the model makes of the whole sentence. The decoder
# and the vocoder look 17 frames ahead, those are at most 17 tokens, and the encoder looks from
# the last of them 8 tokens further.
LOOKAHEAD_TOKENS = 25
# A long line is normalized in pieces of this many characters, so that a long text does not have
# to be normalized to its end before the first sentence is heard.
MAX_CHARS = 500
# Extra silence before a sentence and before a paragraph, in seconds. Sentences start and end
# with 0.15 s of silence of their own.
SENTENCE_PAUSE, PARAGRAPH_PAUSE = 0.35, 0.55

# The word before the full stop tells the end of a sentence from an abbreviation ("TS. Lan").
_SENTENCE_END = re.compile(r"(?<=[a-zà-ỹđ]{2})[.!?…]+\s+")
# What nobody writes: 60 letters or 160 other signs without a space. sea-g2p needs a second for 500
# letters in a row, and gives up on numbers such as "1.1.1.1" when they go on for 220 signs.
_ENDLESS = re.compile(r"[^\W\d_]{60}(?=[^\W\d_])|\S{159}[^\w\s](?=\S)|\S{160}(?=\S)")
# A text without any of these has no Markdown, LaTeX or HTML. What has them is cleaned in blocks of about so many characters.
_MARKUP, BLOCK = re.compile(r"[]*_`#|<>$\\~=[]|^[ \t]*[-+•‣◦–:]", re.M), 2000
_PROGRAM = re.compile(r"[ \t]*(```|~~~)")  # begins and ends with such a line
# "<b>" and "<a href=...>", but not "<y và y>" in "x<y và y>z", nor "<A>", which is one of several answers.
_LONG_NAMES = (
    "(?i:abbr|article|aside|audio|big|blockquote|body|br|break|button|caption|center|cite|code|col|dd|del|details|dfn|div|dl|dt|em|figcaption|"
    "figure|font|footer|form|h[1-6]|head|header|hr|html|iframe|img|input|ins|kbd|label|li|link|main|mark|meta|nav|ol|option|pre|samp|script|section|select|"
    "small|source|span|speak|strike|strong|style|sub|summary|sup|svg|table|tbody|td|textarea|tfoot|th|thead|time|title|tr|tt|ul|var|video|wbr)"
)
HTML_NAMES = rf"[abipqsu]|A(?=\s+(?i:href)\s*=)|{_LONG_NAMES}"
HTML = rf"(?:</(?:[abipqsuA]|{_LONG_NAMES})\s*>|<(?:{HTML_NAMES})(?:\s+[a-zA-Z:-]+\s*=[^<>\n]*)?\s*/?>)"
LINK = r"<(https?://[^\s<>]+|[\w.+-]+@[\w-]+(?:\.[\w-]+)+)>"  # "<https://vivut.org>", "<lan@vivut.org>"
_NO_HTML = re.compile(rf"(?!{HTML})<(?=/?[a-zA-Z])")
_log = logging.getLogger("vivut")
_warned: set[str] = set()
_vocabs: dict[Path, dict[str, int]] = {}  # of the models that have been loaded


@dataclass(frozen=True)
class Part:
    """A piece of text for one run of the model."""

    ids: list[int]
    start: int  # the audio of ids[start:stop] is used, the tokens around it are only context
    stop: int
    pause: float = 0.0  # silence before it, in seconds


@lru_cache(maxsize=4)
def _read_vocab(path: Path, _mtime_ns: int) -> dict[str, int]:
    return {token: int(i) for token, i in json.loads(path.read_text(encoding="utf-8")).items()}


def load_vocab(path: str | Path) -> dict[str, int]:
    """The vocabulary, read again only when the file has changed."""
    path = Path(path)
    return _vocabs.get(path) or _read_vocab(path, path.stat().st_mtime_ns)


def hold_vocab(path: str | Path) -> None:
    """Read the vocabulary of a model that is being loaded. It stays as it is now, even if somebody removes the files
    or puts another version in their place while the program runs."""
    path = Path(path)
    _vocabs[path] = _read_vocab(path, path.stat().st_mtime_ns)


def _is_left_over(token: str) -> bool:
    """A letter or digit of the text that nobody has turned into a sound, such as the "Đ" of "khu Đ", or a mark on a
    sound, as on the last one of "cotton"."""
    return token not in VI_TOKEN_IDS and (token in "đ'" or token.isdigit() or len(unicodedata.normalize("NFD", token)) > 1
                                          or unicodedata.category(token[0]) == "Mn")


def _warn_unknown(tokens: Iterable[str]) -> None:
    """Sounds that are skipped: a note in the log, but a warning if they are sounds that every model must know."""
    new = sorted(set(tokens) - _warned)
    if new:
        _warned.update(new)
        problem = f"The model has no token for {new}; skipped."
        if all(map(_is_left_over, new)):
            _log.info(problem)
        else:
            warnings.warn(problem, stacklevel=3)


def text_to_phoneme_ids(text: str, vocab_path: str | Path, voice: str = "vf_") -> list[int]:
    """The token ids of a sentence (BOS + phonemes + EOS)."""
    if not is_vietnamese_voice(voice):
        raise ValueError(f"Only Vietnamese voices (vf_* and vm_*) can speak here, not {voice!r}.")
    text = " ".join(text.strip().split())
    if not text:
        raise ValueError("Text is empty.")
    ids, unknown = text_to_vi_ids(text, load_vocab(vocab_path))
    _warn_unknown(unknown)
    if len(ids) <= 2:
        raise ValueError("No phonemes were produced for the input text: there is nothing in it to read.")
    return ids


def without_markup(text: str) -> str:
    """A text without its Markdown, LaTeX and HTML. Most texts have none and stay as they are."""
    if not _MARKUP.search(text):
        return text
    # With a space behind it, "<" is never taken for the beginning of a tag.
    text = _NO_HTML.sub("< ", re.sub(LINK, r" \1 ", text))
    return "".join(map(without_markdown, _blocks(text)))


def _blocks(text: str) -> Iterator[str]:
    """A long text in parts that can be cleaned on their own, so that none takes more time than its length. They end
    with an empty line, or else with any line, but never inside a program."""
    program, block, length = "", list[str](), 0
    for line in text.splitlines(keepends=True):
        if mark := _PROGRAM.match(line):
            program = "" if program == mark[1] else program or mark[1]
        while len(line) > BLOCK:  # cut before a word: anything else could seem to begin a list
            cut = max((m.end() for m in re.finditer(r"\s(?=\w)", line[:BLOCK])), default=BLOCK)
            yield "".join([*block, line[:cut]])
            block, length, line = [], 0, line[cut:]
        block.append(line)
        length += len(line)
        if length > BLOCK and not program and (not line.strip() or length > 4 * BLOCK):
            yield "".join(block)
            block, length = [], 0
    yield "".join(block)


def _pieces(line: str) -> Iterator[str]:
    """A line in pieces of at most ``MAX_CHARS``, cut between sentences or else between words."""
    start = 0
    while len(line) - start > MAX_CHARS:
        piece = line[start : start + MAX_CHARS]
        ends = [m.end() for m in _SENTENCE_END.finditer(piece)]
        cut = ends[-1] if ends else piece.rfind(" ") + 1 or MAX_CHARS
        yield piece[:cut]
        start += cut
    yield line[start:]


def _normalize(text: str) -> str:
    """``normalize_vi`` for any input."""
    if _ENDLESS.search(text):  # piece by piece, and none of the pieces is endless
        return " ".join(filter(None, map(_normalize, _ENDLESS.sub(r"\g<0>\n", text).split("\n"))))
    try:
        return normalize_vi(text)
    except BaseException as e:  # a Rust panic is not an Exception
        if type(e).__name__ != "PanicException" or len(text) < 2:
            raise
        middle = len(text) // 2
        return f"{_normalize(text[:middle])} {_normalize(text[middle:])}"


def read_pieces(text: str, normalize: Callable[[str], str] = _normalize) -> Iterator[tuple[str, list[str], bool]]:
    """A text in the pieces that are normalized in one go: what is written, its sentences as they are said, and
    whether it begins a line. ``normalize`` is for texts with other rules, see bilingual.py."""
    text = text.encode("utf-8", "ignore").decode("utf-8")  # half an emoji is not valid Unicode
    text = "\n".join(text.splitlines())
    # A line break inside a sentence, as in text copied from a PDF or an e-mail.
    text = re.sub(r"(?<=[^\n]{40})\n(?=(\w))", lambda m: " " if m[1].islower() else "\n", text)
    for line in text.split("\n"):
        for i, piece in enumerate(_pieces(line)):
            # Numbers and abbreviations are words now: a full stop is the end of a sentence.
            sentences = re.split(r"(?<=[.!?])\s+", normalize(piece))
            yield piece, [s for s in sentences if any(c.isalnum() for c in s)], i == 0


def _vi_sentences(text: str) -> Iterator[tuple[str, float]]:
    """``(normalized sentence, pause before it)`` for everything in the text that can be read."""
    pause = 0.0
    for _, sentences, begins in read_pieces(text):
        if pause and begins:
            pause = PARAGRAPH_PAUSE
        for sentence in sentences:
            yield sentence, pause
            pause = SENTENCE_PAUSE


def _cut_long(ids: list[int], vocab: dict[str, int], pause: float) -> Iterator[Part]:
    """Cut a sentence that is too long for the model after a comma, or else after a word."""
    commas = {vocab[c] for c in ",;:—…" if c in vocab}
    words = commas | {vocab[c] for c in (" ", LIGHT_COMMA) if c in vocab}

    def last_after(tokens: set[int], low: int, high: int) -> int | None:
        return next((i for i in range(high, low, -1) if ids[i - 1] in tokens), None)

    begin, done = 1, 0  # the window is BOS and ids[begin:], ids[:done] has been spoken
    while done < len(ids):
        if done:  # step back for context, to the start of a word
            begin = done - CONTEXT_TOKENS
            begin = last_after(words, max(begin - CONTEXT_TOKENS, 0), begin) or begin
        cut = len(ids)
        if cut - begin > MAX_TOKENS:
            low, high = max(begin + MAX_TOKENS // 2, done), begin + MAX_TOKENS
            cut = last_after(commas, low, high) or last_after(words, low, high) or high
        shift = begin - 1
        window = ids[:1] + ids[begin : cut + LOOKAHEAD_TOKENS]
        yield Part(window, max(done - shift, 0), cut - shift, pause)
        pause, done = 0.0, cut


def split_vi_text(
    text: str, vocab_path: str | Path, voice: str = "", phrasing: float | None = 0.0
) -> Iterator[Part]:
    """Vietnamese text of any length as parts for the model; none if there is nothing to read.

    ``phrasing`` is the strength of ``add_pauses`` for this voice. Without a voice there are only
    the pauses of the text.
    """
    vocab = load_vocab(vocab_path)
    for sentence, pause in _vi_sentences(text):
        ids, unknown = text_to_vi_ids(sentence if phrasing == 0 else add_pauses(sentence, voice, phrasing), vocab, normalized=True)
        _warn_unknown(unknown)
        yield from _cut_long(light_commas(ids, vocab, voice)[0], vocab, pause)
