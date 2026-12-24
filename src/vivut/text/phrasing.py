"""Where a Vietnamese voice pauses: commas where it breathes, and commas that it reads through.

The acoustic model pauses only at marks. People, and the voices it has learned from, also pause
between phrases, mostly before a connective when the last pause is some syllables away:

    tôi gọi cho anh ấy ba lần nhưng không ai nghe máy
    tôi gọi cho anh ấy ba lần, nhưng không ai nghe máy

``add_pauses`` puts these commas into a normalized sentence. A small network, trained by
training/vi/phrasing.py on the pauses of the teacher voices, tells how likely each voice pauses
between two syllables. It sees three syllables before the place and four after it, the marks
among them, and how far away the last pause is.

A pause in the wrong place is worse than a missing one. There is never one inside a number or an
<en> phrase, or between two syllables that belong together ("học sinh", "thành phố Hồ Chí Minh").
The marks of the writer all stay.

Two of the voices do not pause at every comma, though. ``light_commas`` tells at which ones they
read on, and gives them the token of a comma without silence.
"""
from __future__ import annotations

import unicodedata
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from zlib import crc32

import numpy as np

MODEL = Path(__file__).with_name("phrasing_vi.npz")
BEFORE, AFTER = 3, 4  # syllables that the network sees
START, END, OTHER = 0, 1, 2  # rows of the word vectors; those of the known words follow
FAR = 20  # syllables; a pause further back than this counts as this far
SHORTEST = 3  # syllables of a phrase that begins or ends with a pause of ours
STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)  # for which the model has limits
HASHES = 7  # bits per pair in the filter of the pairs that belong together
# Four syllables of text take time to arrive. The network is asked first with only the next one,
# and a place that is this far below the limit is settled. So five of six words that arrive leave
# nothing to wait for, and not one of 1,456 pauses changed.
SURELY_NOT = 2.0

LIGHT_COMMA = "‿"  # its token: only the syllable before it is long, as before every comma
READ_ON = frozenset({"vf_mai_anh", "vm_adam"})
SHORT = 2  # syllables of a phrase beside which they do so
BREATH = 12  # syllables after which they pause at the next comma, whatever stands beside it

_MARKS = ",.;:!?…—"
_TONES = "\u0300\u0301\u0303\u0309\u0323"
_DIGITS = frozenset(
    "không một hai ba bốn năm sáu bảy tám chín mười mươi mốt tư lăm nhăm linh lẻ trăm nghìn ngàn "
    "triệu tỷ tỉ phẩy".split()
)


@lru_cache(maxsize=1 << 14)
def spelling(word: str) -> str:
    """One spelling for "hóa" and "hoá": the tone mark goes to the end of the word."""
    letters = unicodedata.normalize("NFD", word.lower())
    tone = "".join(c for c in letters if c in _TONES)
    return unicodedata.normalize("NFC", "".join(c for c in letters if c not in _TONES)) + tone


def pair_bits(first: str, second: str, size: int) -> list[int]:
    """The bits of two neighbours in a Bloom filter of ``size`` bits."""
    pair = f"{first} {second}".encode()
    start, step = crc32(pair), crc32(pair, 1) | 1
    return [(start + k * step) % size for k in range(HASHES)]


@lru_cache(maxsize=1)
def load_model() -> SimpleNamespace:
    with np.load(MODEL) as f:
        m = SimpleNamespace(**{k: v.astype(np.float32) if v.dtype == np.float16 else v
                               for k, v in f.items()})
    m.vectors = m.vectors * m.scale
    m.rows = {w: i for i, w in enumerate(m.words.tobytes().decode().split(), OTHER + 1)}
    m.voices = m.voices.tobytes().decode().split()
    return m


@lru_cache(maxsize=1 << 14)
def belong_together(first: str, second: str) -> bool:
    """Whether a pause between the two words would tear a word, a name or a number apart."""
    if first.lower() in _DIGITS and second.lower() in _DIGITS:
        return True
    pairs = load_model().pairs
    bits = pair_bits(spelling(first), spelling(second), 8 * len(pairs))
    return all(pairs[i >> 3] >> (i & 7) & 1 for i in bits)


def find_pauses(
    words: list[str], voice: int, limit: float, final: bool = True
) -> tuple[list[int], int]:
    """The words after which to add a pause, and up to which word that is settled.

    ``limit`` is the least score of a pause: the log-odds that the voice makes one there.
    """
    m, n = load_model(), len(words)
    bare = [w.replace("<en>", "").replace("</en>", "").strip(_MARKS) for w in words]
    english = np.cumsum([w.count("<en>") - w.count("</en>") for w in words])  # 1: goes on
    marked = [w[-1] in _MARKS for w in words]
    ends = [w[-1] in ".!?" for w in words]
    marked[-1] = ends[-1] = final

    rows = [START] * (BEFORE - 1) + [m.rows.get(spelling(w), OTHER) for w in bare] + [END] * AFTER
    x = m.vectors[np.array(rows)[np.arange(n)[:, None] + np.arange(BEFORE + AFTER)]]
    # The part of the first layer that needs one more word, and the part of the three after it.
    split = (BEFORE + 1) * m.vectors.shape[1]
    x = x.reshape(n, -1)
    soon = x[:, :split] @ m.mix[:split] + m.bias
    unknown = np.tile(m.vectors[OTHER], AFTER - 1) @ m.mix[split:]
    later = x[:, split:] @ m.mix[split:]

    pauses = []
    since, first = 0, FAR  # syllables since the last pause, which is the start of the sentence
    for i in range(n - 1):
        since += 1
        if not marked[i]:
            if since < SHORTEST or english[i] or belong_together(bare[i], bare[i + 1]):
                continue
            h = soon[i] + m.last[min(since, FAR) - 1 + first]
            out, bias = m.out[:, voice], m.out_bias[voice]
            if np.maximum(h + unknown + m.next[0], 0) @ out + bias < limit - SURELY_NOT:
                continue
            if not final and i + AFTER >= n:
                return pauses, i
            mark = next((k for k in range(1, AFTER) if marked[min(i + k, n - 1)]), 0)
            if 0 < mark < SHORTEST:
                continue
            h += later[i] + m.next[mark + (AFTER - 1) * (mark > 0 and ends[min(i + mark, n - 1)])]
            if np.maximum(h, 0) @ out + bias < limit:
                continue
            pauses.append(i)
        since = first = 0
    return pauses, n - 1


def add_pauses(sentence: str, voice: str, strength: float | None = None, final: bool = True) -> str:
    """The normalized sentence with a comma wherever the voice would probably pause.

    ``strength`` is the number of added pauses, compared with the teacher voice: 0 leaves the
    sentence as it is, 1 adds as many as the teacher makes, the most likely ones come first. None
    is what is recommended for the voice. Voices that the model does not know get no pauses.

    With ``final=False`` the sentence is still being written. The result ends with the last word
    up to which everything is settled, without the mark after it, and more text only extends it.
    """
    m, words = load_model(), sentence.split()
    v = m.voices.index(voice) if voice in m.voices else None
    if strength is None and v is not None:
        strength = float(m.default[v])
    if v is None or strength <= 0 or not words:
        return sentence if final else sentence.rstrip(_MARKS + " ")
    pauses, last = find_pauses(words, v, float(np.interp(strength, STRENGTHS, m.limits[v])), final)
    for i in pauses:
        words[i] += ","
    if not final:
        words[last:] = [words[last].rstrip(_MARKS)]
    return " ".join(words)


@lru_cache(maxsize=1)
def _numerals() -> tuple[tuple[str, ...], ...]:
    """The tokens of every word that numbers are made of."""
    from .textnorm_vi import phonemize_vi, tokenize_ipa

    words = (tokenize_ipa(phonemize_vi(w)) for w in sorted(_DIGITS))
    return tuple(tuple(t for t in word if t not in _MARKS) for word in words)


def light_commas(
    ids: list[int], vocab: dict[str, int], voice: str, final: bool = True
) -> tuple[list[int], int]:
    """The tokens of a sentence with light commas where the voice reads on, and up to which token
    that is settled.

    The teacher of Mai Anh and Adam pauses at 35% and 31% of the commas beside a phrase of one or
    two syllables ("Dạ, em nghe", "cam, táo, ổi"), but at 87% and 76% of the others. This rule
    decides like the recordings at 82% and 75% of 11,400 commas; pausing at all of them would at
    74% and 65%. Two numbers stay apart: without its pause "mười, hai mươi" is another number.

    A model that has not learnt the light comma has no token for it and gets the full ones. With
    ``final=False`` the sentence is still being written, up to its last word: what is settled ends
    before the first comma that depends on the words to come.
    """
    light, comma = vocab.get(LIGHT_COMMA), vocab.get(",")
    if light is None or voice not in READ_ON or comma not in ids:
        return ids, len(ids)
    marks = {vocab[c] for c in _MARKS if c in vocab}
    gaps = marks | {0, vocab[" "]}
    words: list[list[int]] = []  # where each one begins and ends
    for i, token in enumerate(ids):
        if token in gaps:
            continue
        if words and words[-1][1] == i:
            words[-1][1] += 1
        else:
            words.append([i, i + 1])
    n = len(words)
    after = [ids[end : words[k + 1][0] if k + 1 < n else len(ids)] for k, (_, end) in enumerate(words)]
    marked = [not marks.isdisjoint(gap) for gap in after]
    out = list(ids)
    before = since = 0  # syllables since the last mark, and since the last pause
    for k in range(n):
        before, since = before + 1, since + 1
        if not marked[k]:
            continue
        end = words[k][1]
        if after[k] == [comma] and since < BREATH:
            length = next((j - k for j in range(k + 1, n) if marked[j]), None)  # of the next phrase
            if length is None:
                length = n - 1 - k
                if not final and (not length or before > SHORT >= length):
                    return out, end
            if length and min(before, length) <= SHORT:
                numbers = {tuple(vocab.get(t) for t in word) for word in _numerals()}
                if any(tuple(ids[slice(*words[j])]) not in numbers for j in (k, k + 1)):
                    out[end], before = light, 0
                    continue
        before = since = 0
    return out, len(ids)
