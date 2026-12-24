"""Which written words the spoken ones stand for: "ngày 15/3" is read as "ngày mười lăm tháng ba"."""
from __future__ import annotations

from difflib import SequenceMatcher
from functools import lru_cache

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


def spoken_words(sentence: str, count: int) -> list[str]:
    """What stands in a normalized sentence for each of the ``count`` words that the voice says."""
    words = [w for w in map(_bare, sentence.split()) if any(c.isalnum() for c in w)]
    if len(words) == count:
        return words
    groups = [_groups(w) for w in words]
    if sum(groups) != count:  # nobody can tell: what is too much belongs to the last word
        return [*words[:count], *words[-1:] * (count - len(words))] if words else [""] * count
    return [w for w, n in zip(words, groups) for _ in range(n)]


def written_words(text: str, spoken: list[str]) -> list[tuple[str, int]]:
    """The words of a text as they were written, each with how many of the ``spoken`` ones stand for it.

    Words that are the same in both are found first; what is between them belongs together, one to one if there
    are as many on both sides. What was not written, such as a word that the voice adds, counts as itself.
    """
    own: list[str] = []
    for w in text.split():
        if own and not any(c.isalnum() for c in w):  # a sign belongs to the word before it
            own[-1] += f" {w}"
        else:
            own.append(w)
    same = SequenceMatcher(None, [_bare(w) for w in own], spoken, autojunk=False).get_matching_blocks()
    out: list[tuple[str, int]] = []
    i = j = 0
    for k, l, size in same:  # noqa: E741
        if k - i == l - j:
            out += [(w, 1) for w in own[i:k]]
        elif l > j:
            out.append((" ".join(own[i:k]) or " ".join(spoken[j:l]), l - j))
        elif out and k > i:  # signs that are not read, such as a lone "&"
            out[-1] = (" ".join([out[-1][0], *own[i:k]]), out[-1][1])
        out += [(w, 1) for w in own[k : k + size]]
        i, j = k + size, l + size
    return out
