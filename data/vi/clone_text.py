"""Which lines an invented speaker reads: some twenty, short and long, that together have many rimes in many tones.

A student that learns a voice from a vector must hear how this voice says every sound, and there is only about a
minute of each speaker. So the lines of a speaker are picked one after the other, always the one that adds most rimes
(vowel, final sound and tone) that this speaker has not read yet, rare ones first. Different speakers read different
lines, and no line of the corpus is read twice before nearly all of them were read once. Speakers that are held out
for the test read lines that are held out as well.

There are also a few lines that everybody reads (kind "common"). They tell the speakers apart by their accent and
their pitch without the influence of the words.
"""
from __future__ import annotations

import zlib
from collections import Counter

import numpy as np

from vivut.text.textnorm_vi import TONE_TOKENS, tokenize_ipa
from data.vi.qc_asr import is_vietnamese, words

# (syllables from, to, lines) for a speaker: replies of 1 to 2 seconds, then sentences of 2 to 8 seconds.
LENGTHS = ((2, 5, 4), (6, 10, 5), (11, 16, 6), (17, 22, 5), (23, 27, 2))
CANDIDATES = 60  # lines to choose each line from
SHORT = 5  # syllables: up to here a line has to come from the conversations


def rimes(ipa: str) -> list[tuple[str, ...]]:
    """(tone, vowel, final sound or "") of every Vietnamese syllable, and (onset,) of those that have one."""
    out: list[tuple[str, ...]] = []
    for word in words(ipa):
        for i, t in enumerate(word):
            if t in TONE_TOKENS and i + 1 < len(word):
                coda = word[i + 2] if i + 2 < len(word) and word[i + 2].startswith("-") else ""
                out.append((t, word[i + 1], coda))
                onset = [x for x in word[:i] if x != "w"]
                if onset:
                    out.append((onset[-1],))
    return out


def usable(row: dict) -> bool:
    """Vietnamese words only: recognizers spell foreign names in their own way, so nobody could check them."""
    return all(map(is_vietnamese, words(row["ipa"]))) and len(tokenize_ipa(row["ipa"])) > 3


class Lines:
    """Hands out the lines of a corpus. ``seed`` decides who gets which."""

    def __init__(self, corpus: list[dict], seed: int = 0) -> None:
        self.rows = [r for r in corpus if usable(r)]
        self.sounds = [frozenset(rimes(r["ipa"])) for r in self.rows]
        count = Counter(s for r in self.rows for s in rimes(r["ipa"]))
        self.worth = {s: n**-0.5 for s, n in count.items()}
        self.seed, self.read = seed, np.zeros(len(self.rows), int)
        n = np.array([r["n_syll"] for r in self.rows])
        talk = np.array([r["source"] in ("talk", "ending", "conversation", "practical") for r in self.rows])
        self.groups = [np.flatnonzero((n >= low) & (n <= high) & (talk | (n > SHORT))) for low, high, _ in LENGTHS]

    def draw(self, name: str, scale: float = 1.0) -> list[dict]:
        """The lines of one speaker, ``scale`` times as many as LENGTHS says."""
        rng = np.random.default_rng([self.seed, zlib.crc32(name.encode())])
        heard: set = set()
        out = []
        for group, (_, _, number) in zip(self.groups, LENGTHS):
            if not len(group):
                continue
            for _ in range(max(1, round(number * scale))):
                # Among the lines that were read least often, some at random, and of these the best.
                few = self.read[group]
                order = np.lexsort((rng.random(len(group)), few))
                some = [i for i in group[order[:CANDIDATES]] if self.rows[i] not in out]
                if not some:
                    break
                gain = [sum(self.worth[s] for s in self.sounds[i] - heard) / max(len(self.sounds[i]), 1) ** 0.5
                        for i in some]
                best = some[int(np.argmax(gain))]
                heard |= self.sounds[best]
                self.read[best] += 1
                out.append(self.rows[best])
        return out


def lines_of(speaker: str, rows: list[dict], split: str, takes: int, kind: str = "") -> list[dict]:
    """Rows for data.vi.clone_takes."""
    return [{"clip": f"{speaker}-{r['id']}", "corpus_id": r["id"], "voice": speaker, "text": r["text"], "ipa": r["ipa"],
             "n_syll": r["n_syll"], "source": r["source"], "kind": kind or r.get("kind", r["source"]), "split": split,
             "takes": takes} for r in rows]
