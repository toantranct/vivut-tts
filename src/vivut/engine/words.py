"""Where the words of a text are in its sound."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from itertools import islice

from ..audio import Word
from ..text.split import load_vocab
from ..text.textnorm_vi import text_to_vi_ids
from ..text.written import spoken_words, written_words
from .base import ChunkedBackend, Clock, Spoken


def find_words(pieces: Iterable[tuple[str, list[str]]], spoken: list[Spoken], backend: ChunkedBackend,
               own_count: Callable[[str], int | None] = lambda sentence: None) -> list[Word]:
    """The words as they were written. ``pieces``: a part of the text and its sentences as they are said;
    ``spoken``: where every word that was said begins and ends, in samples. ``own_count`` tells how many words the voice says for
    a sentence or its beginning, if it reads them in another way."""
    vocab, out, rest = load_vocab(backend.vocab_path), list[Word](), iter(spoken)
    clock = Clock(vocab)

    def said_for(sentence: str) -> int:
        if sentence.rfind("<en>") > sentence.rfind("</en>"):  # the beginning of one
            sentence += "</en>"
        if (n := own_count(sentence)) is not None:
            return n
        return clock.count(text_to_vi_ids(sentence, vocab, normalized=True)[0])

    for text, sentences in pieces:
        said = [w for s in sentences for w in spoken_words(s, said_for)]
        for word, count in written_words(text, said):
            own = list(islice(rest, count))
            if len(own) < count:
                return out  # it has not been said yet
            out.append(Word(word, own[0][0] / backend.sample_rate, own[-1][1] / backend.sample_rate))
    return out
