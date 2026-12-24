"""Which written words the spoken ones stand for: "ngày 15/3" is read as "ngày mười lăm tháng ba"."""
from __future__ import annotations

from collections.abc import Callable
from difflib import SequenceMatcher
from functools import lru_cache
from itertools import accumulate

from .textnorm_vi import _pipeline

_MARKS = "\"'“”‘’()[]{}«».,;:!?…—–-*_"


def _bare(word: str) -> str:
    """The letters of a word, without its marks and the signs that follow it."""
    word = word.split()[0]
    return word.replace("<en>", "").replace("</en>", "").strip(_MARKS).lower()


@lru_cache(maxsize=1024)
def _groups(word: str) -> int:
    """As how many words the voice says a word that is no ordinary one: "qwen" is two."""
    return len(str(_pipeline().g2p.convert(word, prefer_vi=True)).split())


def spoken_words(sentence: str, count: Callable[[str], int]) -> list[str]:
    """What stands in a normalized sentence for each of the words that the voice says; ``count`` tells how many it
    says for the beginning of a sentence or for all of it."""
    parts = [w for w in sentence.split() if any(c.isalnum() for c in _bare(w))]
    words, total = list(map(_bare, parts)), count(sentence)
    if len(words) == total:
        return words
    groups = [_groups(w) for w in words]
    if sum(groups) != total:  # among others, a foreign word may be read in another way than alone
        ends = [min(count(" ".join(parts[:i])), total) for i in range(1, len(parts))]
        ends = [*accumulate(ends, max), total]
        groups = [b - a for a, b in zip([0, *ends], ends)]
    return [w for w, n in zip(words, groups) for _ in range(n)] or [""] * total


def written_words(text: str, spoken: list[str]) -> list[tuple[str, int]]:
    """The words of a text as they were written, each with how many of the ``spoken`` ones stand for it.

    Words that are the same in both are found first; what is between them belongs together, one to one if there
    are as many on both sides. Nothing is added to the text: what was not written belongs to the word before it.
    """
    own: list[str] = []
    for w in text.split():
        if own and not any(c.isalnum() for c in w):  # a sign belongs to the word before it
            own[-1] += f" {w}"
        else:
            own.append(w)
    same = SequenceMatcher(None, [_bare(w) for w in own], spoken, autojunk=False).get_matching_blocks()
    out: list[tuple[str, int]] = []
    i = j = early = 0
    for k, l, size in same:  # noqa: E741
        if k - i == l - j:
            out += [(w, 1) for w in own[i:k]]
        elif l > j and k > i:
            out.append((" ".join(own[i:k]), l - j))
        elif l > j and out:
            word, _, signs = out[-1][0].partition(" ")
            if signs:  # so they are read: "Ăn & uống"
                out[-1:] = [(word, out[-1][1]), (signs, l - j)]
            else:
                out[-1] = (word, out[-1][1] + l - j)
        elif l > j:
            early = l - j  # there is no word before it
        elif out and k > i:  # signs that are not read, such as a lone "–"
            out[-1] = (" ".join([out[-1][0], *own[i:k]]), out[-1][1])
        out += [(w, 1) for w in own[k : k + size]]
        i, j = k + size, l + size
        if early and out:
            out[0], early = (out[0][0], out[0][1] + early), 0
    return out
