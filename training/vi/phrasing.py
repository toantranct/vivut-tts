"""Train vivut.text.phrasing: where do the teacher voices pause without a mark?

    python -m training.vi.phrasing            # 11 minutes on 8 slow cores, no GPU
    python -m training.vi.phrasing --test     # only scores the file on the val and test clips

The corpus has the marks of the writer, and data.vi.align has moved them to where the voice of the
clip pauses. Only the pauses at spaces are learned. The commas that a voice reads through are not:
a network finds one in five of them, and a quarter of what it finds is wrong.

1. Two syllables that are neighbours much more often than by chance, and between which the voices
   hardly ever pause, are a word, a name or a set phrase. These pairs go into a filter.
2. A large network learns where writers put commas, from Wikipedia and Tatoeba, and then where the
   voices pause. It also sees the statistics of the pairs.
3. The large network reads sentences of Wikipedia, and the small one learns from its answers and
   from the clips. Of the pauses it adds at half strength, 82% are then those of the teacher;
   from the clips alone it is 78%.
4. A tenth of the training sentences is left out of all this. It gives the limits for the
   strengths, that is, how many pauses are added.

The result is src/vivut/cli/phrasing_vi.npz. F1 of all pauses of the val and test clips, and
how many of the added ones tear a word, a name or a number apart (segmented by hand):

    marks of the writer                          65%
    the best list of words to pause before       74%    6 of 133
    recommended strengths                        76%    1 of 91
    full strength                                78%    4 of 149
    the voices themselves                                8 of 156
"""
from __future__ import annotations

import argparse
import re
import sys
import time
import zlib
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vivut.text import phrasing
from vivut.text.phrasing import AFTER, BEFORE, END, FAR, OTHER, START, STRENGTHS, spelling
from data.vi.build_corpus import article_sentences, is_prose, read_articles, read_tatoeba
from data.vi.synthesize_vieneu import read_jsonl

# What a listener gets if nothing else is asked for. The phrases of all voices then last 2.2 to 2.4
# seconds on average, and 7 to 11% of them more than 4, not 15 to 33% as with the marks alone. At
# full strength Đức Trí makes a pause every 1.7 seconds.
DEFAULT = {"vf_mai_anh": 1.0, "vm_duc_tri": 0.5, "vf_kim_thanh": 0.75, "vm_adam": 1.0}
WORDS, DIM, HIDDEN = 2500, 8, 24  # of the small network; larger ones are not better
PAIRS, BITS_PER_PAIR = 20000, 10  # the most frequent ones; they cover 99% of their occurrences
OWN = 20  # how much more our own sentences count than Wikipedia when the frequent words are chosen
MARGIN = 8  # words around every sentence, so that all windows fit


class Clip(NamedTuple):
    id: str
    split: str
    voice: int
    words: list[str]  # of the normalized sentence, with the marks of the writer
    pauses: list[bool]  # of the voice, after every word but the last


def read_clips(audio: Path, corpus: Path, voices: list[str]) -> list[Clip]:
    texts = {r["id"]: r for r in read_jsonl(corpus)}
    aligned = {r["id"]: r["ipa"].split() for r in read_jsonl(audio / "durations.jsonl")}
    out = []
    for r in read_jsonl(audio / "metadata.jsonl"):
        words, heard = texts[r["corpus_id"]]["norm"].split(), aligned.get(r["id"], [])
        # The lists of rare words in the "coverage" sentences are not how people talk.
        if len(words) == len(heard) and texts[r["corpus_id"]]["source"] != "coverage":
            pauses = [w[-1] in phrasing._MARKS for w in heard[:-1]]
            out.append(Clip(r["corpus_id"], r["split"], voices.index(r["voice"]), words, pauses))
    return out


def read_prose(cache: Path) -> Iterator[list[str]]:
    """The sentences of Wikipedia and Tatoeba that need no normalizer, as normalized words."""
    def sentences() -> Iterator[str]:
        for _, text in read_articles(next(cache.glob("*.parquet"))):
            yield from article_sentences(text)
        for _, sentence in read_tatoeba(next(cache.glob("*.tsv.bz2"))):
            yield sentence

    for s in sentences():
        if not re.search(r"[\d%]", s) and is_prose(s):
            yield re.sub("[;:]", ",", s.lower()).split()


class Text:
    """Sentences as one row of word numbers. A gap is the place after a word, except the last."""

    def __init__(self, sentences: list[list[str]], number: dict[str, int], pauses: list[list[bool]] | None = None,
                 voice: list[int] | None = None):
        size = np.array([len(s) for s in sentences])
        first = np.cumsum(size + 2 * MARGIN) - size - MARGIN
        at = np.repeat(first - np.cumsum(size) + size, size) + np.arange(size.sum())
        tokens = {t: (number.get(spelling(t.strip(phrasing._MARKS)), OTHER), self.kind(t))
                  for t in {t for s in sentences for t in s}}
        self.word = np.full(first[-1] + size[-1] + MARGIN, END)
        self.mark = np.zeros(len(self.word), dtype=np.int64)  # after a word: 1 comma, 2 end
        self.word[at], self.mark[at] = np.array([tokens[t] for s in sentences for t in s]).T
        self.mark[first + size - 1] = 2
        for k in range(1, MARGIN + 1):
            self.word[first - k] = START
        self.pause = self.mark > 0
        if pauses is not None:
            self.pause[at] = [p for s in pauses for p in (*s, True)]
        self.gap = np.delete(at, np.cumsum(size) - 1)
        self.first = np.repeat(first, size - 1)
        self.voice = np.repeat(voice if voice is not None else np.zeros(len(size), int), size - 1)
        self.space = np.flatnonzero(self.mark[self.gap] == 0)  # the gaps without a mark
        self.since = self.distance(self.pause)

    @staticmethod
    def kind(token: str) -> int:
        return 2 if token[-1] in ".!?" else int(token[-1] in phrasing._MARKS)

    def distance(self, pause: np.ndarray) -> np.ndarray:
        """Row of ``last`` in the network for every gap: how far away the last pause is."""
        last = np.maximum.accumulate(np.where(pause, np.arange(len(pause)), -1))[self.gap - 1]
        begins = last < self.first
        return np.minimum(self.gap - np.where(begins, self.first - 1, last), FAR) - 1 + FAR * begins


class Pairs:
    """How often words are neighbours, compared with chance, and how often with a comma."""

    def __init__(self, text: Text, n: int):
        self.n, self.word = n, np.bincount(text.word, minlength=n).astype(float)
        self.word[:OTHER] = 0
        code = self.code(text.word[text.gap], text.word[text.gap + 1])
        mark = text.mark[text.gap]
        self.joined, self.comma = (np.unique(code[mark == k], return_counts=True) for k in (0, 1))

    def code(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a.astype(np.int64) * self.n + b

    @staticmethod
    def find(table: tuple[np.ndarray, np.ndarray], code: np.ndarray) -> np.ndarray:
        at = np.minimum(np.searchsorted(table[0], code), len(table[0]) - 1)
        return np.where(table[0][at] == code, table[1][at], 0)

    def __call__(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(count, log of count / chance, share with a comma)"""
        count, comma = (self.find(t, self.code(a, b)) for t in (self.joined, self.comma))
        chance = self.word[a] * self.word[b] / self.word.sum()
        return count, np.log((count + 0.5) / (chance + 0.5)), (comma + 0.02) / (count + comma + 1)

    def together(self, own: Text, size: int) -> list[tuple[int, int]]:
        """The most frequent pairs that belong together: words, names and set phrases.

        They are neighbours 12 times as often as by chance. That is also true for "hơn so" and
        "xem là", where the voices often pause. For a pair that they have hardly read, the pauses
        before its second word count: many before "là", none before "sinh".
        """
        a, b = np.divmod(self.joined[0], self.n)
        count, more, _ = self(a, b)
        at = own.gap[own.space]
        code, second, pause = self.code(own.word[at], own.word[at + 1]), own.word[at + 1], own.pause[at]
        usual = np.bincount(second, pause, self.n) / np.maximum(np.bincount(second, minlength=self.n), 1)
        read, paused = (self.find(np.unique(c, return_counts=True), self.joined[0]) for c in (code, code[pause]))
        good = (more >= 2.5) & (count >= 5) & ((paused + 10 * usual[b]) / (read + 10) < 0.1)
        use = np.where(good & (np.minimum(a, b) > OTHER), count + OWN * read, 0)
        best = np.argsort(-use, kind="stable")[: min(size, np.count_nonzero(use))]
        return [(int(a[i]), int(b[i])) for i in best]


class Net(nn.Module):
    """Log-odds of a pause for every voice, and as the last output those of a comma.

    ``pairs`` makes it the large network: it sees their statistics and has another layer.
    """

    def __init__(self, words: int, dim: int, hidden: int, before: int, after: int, outputs: int,
                 pairs: Pairs | None = None):
        super().__init__()
        self.words, self.before, self.after, self.pairs = words, before, after, pairs
        self.vectors = nn.Embedding(words, dim)
        self.mix = nn.Linear((before + after) * dim, hidden)
        self.last = nn.Embedding(2 * FAR, hidden)
        self.next = nn.Embedding(2 * after - 1, hidden)
        if pairs:
            self.stats, self.deep = nn.Linear(9, hidden, bias=False), nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, outputs)
        nn.init.normal_(self.vectors.weight, 0, 0.3)
        for table in (self.last, self.next):
            nn.init.zeros_(table.weight)

    def forward(self, text: Text, k: np.ndarray, since: np.ndarray, known: np.ndarray | None = None,
                drop: float = 0.0) -> torch.Tensor:
        """For the gaps ``k``. ``known``: how many words after the gap have arrived."""
        at = text.gap[k][:, None] + np.arange(1 - self.before, self.after + 1)
        word, mark = text.word[at], text.mark[at[:, self.before : -1]]
        if known is not None:
            late = np.arange(1, self.after + 1) > known[:, None]
            word[:, self.before :][late] = OTHER
            mark = np.where(late[:, 1:], 0, mark)
        near = np.where(mark > 0, np.arange(1, self.after), self.after).min(1)
        kind = np.take_along_axis(mark, np.minimum(near, self.after - 1)[:, None] - 1, 1)[:, 0]
        near = np.where(near < self.after, near + (self.after - 1) * (kind == 2), 0)
        x = torch.from_numpy(np.where(word < self.words, word, OTHER))
        if drop:
            x = torch.where((torch.rand(x.shape) < drop / 3) & (x > OTHER), OTHER, x)
        h = self.mix(self.vectors(x).flatten(1)) + self.last(torch.from_numpy(since[k])) + self.next(torch.from_numpy(near))
        if self.pairs:
            c = self.before
            found = [self.pairs(word[:, c + j], word[:, c + j + 1]) for j in (-2, -1, 0)]
            x = np.stack([y for n, more, comma in found for y in (np.log1p(n) / 5, more / 4, np.log(comma) / 4)], 1)
            h = F.dropout(F.relu(h + self.stats(torch.from_numpy(x.astype(np.float32)))), drop, self.training)
            h = self.deep(h)
        return self.out(F.dropout(F.relu(h), drop if self.pairs else 0.0, self.training))


class Lesson(NamedTuple):
    text: Text
    gaps: np.ndarray  # the ones to draw from
    since: np.ndarray
    target: np.ndarray  # [all gaps, outputs], NaN where it is not known
    share: float = 1.0  # of every batch


def lesson(text: Text, outputs: int, share: float = 1.0) -> Lesson:
    """The pauses that were heard, each by one voice."""
    target = np.full((len(text.gap), outputs), np.nan, dtype=np.float32)
    target[np.arange(len(text.gap)), text.voice] = text.pause[text.gap]
    return Lesson(text, text.space, text.since, target, share)


def train(net: Net, lessons: list[Lesson], steps: int, batch: int, lr: float, decay: float, drop: float, rng,
          hurry: float = 0.0, name: str = "") -> None:
    """``hurry``: share of the examples in which only one word after the gap is known."""
    adam = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=decay)
    plan = torch.optim.lr_scheduler.OneCycleLR(adam, lr, total_steps=steps, pct_start=0.1)
    begin, total = time.time(), 0.0
    net.train()
    for step in range(1, steps + 1):
        loss = 0.0
        for text, gaps, since, target, share in lessons:
            k = gaps[rng.integers(0, len(gaps), int(batch * share))]
            known = np.where(rng.random(len(k)) < hurry, 1, net.after) if hurry else None
            y = torch.from_numpy(target[k])
            z = net(text, k, since, known, drop)
            loss = loss + share * F.binary_cross_entropy_with_logits(z[~y.isnan()], y[~y.isnan()])
        adam.zero_grad()
        loss.backward()
        adam.step()
        plan.step()
        total += loss.item()
        if step % (steps // 4) == 0:
            print(f"{name} step {step} loss {total / (steps // 4):.4f} ({time.time() - begin:.0f}s)", flush=True)
            total = 0.0
    net.eval()


@torch.inference_mode()
def answers(net: Net, text: Text, since: np.ndarray, known: int | None = None) -> np.ndarray:
    """Probabilities for every gap; ``known``: words after it that have arrived."""
    parts = np.array_split(np.arange(len(text.gap)), len(text.gap) // 32768 + 1)
    return torch.cat([
        torch.sigmoid(net(text, k, since, known and np.full(len(k), known))) for k in parts]).numpy()


def loss_of(p: np.ndarray, text: Text) -> float:
    """Mean surprise at what the voices do at the spaces, in nats."""
    p, y = p[text.space, text.voice[text.space]], text.pause[text.gap[text.space]]
    return float(-np.log(np.clip(np.where(y, p, 1 - p), 1e-6, 1)).mean())


def export(net: Net, words: list[str], pairs: list[tuple[int, int]], voices: list[str], path: Path) -> None:
    """The model file, still without limits for the strengths."""
    vectors = net.vectors.weight.detach().numpy()
    scale = np.abs(vectors).max(0) / 127
    size = (len(pairs) * BITS_PER_PAIR + 7) // 8
    filled = np.zeros(size, dtype=np.uint8)
    for a, b in pairs:
        for i in phrasing.pair_bits(words[a], words[b], 8 * size):
            filled[i >> 3] |= 1 << (i & 7)

    def small(x: torch.Tensor) -> np.ndarray:
        return x.detach().numpy().astype(np.float16)

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, words=np.frombuffer("\n".join(words[OTHER + 1 : net.words]).encode(), np.uint8),
        vectors=np.round(vectors / scale).astype(np.int8), scale=scale.astype(np.float32),
        mix=small(net.mix.weight.T), bias=small(net.mix.bias), last=small(net.last.weight),
        next=small(net.next.weight), out=small(net.out.weight.T), out_bias=small(net.out.bias),
        pairs=filled, voices=np.frombuffer("\n".join(voices).encode(), np.uint8),
        default=np.array([DEFAULT.get(v, 1.0) for v in voices], np.float32),
    )


def use(path: Path) -> None:
    """Let the library read this model file."""
    phrasing.MODEL = path
    phrasing.load_model.cache_clear()
    phrasing.belong_together.cache_clear()


def set_limits(path: Path, clips: list[Clip], n_voices: int) -> None:
    """The scores above which as many pauses are added as the strengths ask for."""
    use(path)
    grid = np.arange(-4.0, 4.01, 0.25)
    limits = np.full((n_voices, len(STRENGTHS)), 9.0, dtype=np.float32)
    for v in range(n_voices):
        own = [c for c in clips if c.voice == v]
        teacher = sum(p and not Text.kind(w) for c in own for w, p in zip(c.words, c.pauses))
        added = [sum(len(phrasing.find_pauses(c.words, v, x)[0]) for c in own) for x in grid]
        limits[v, 1:] = [np.interp(-s * teacher, -np.array(added), grid) for s in STRENGTHS[1:]]
    with np.load(path) as f:
        np.savez_compressed(path, **{**f, "limits": limits})
    use(path)


# -- scores ------------------------------------------------------------------------------
def rates(pairs: list[tuple[bool, bool]]) -> tuple[float, float, float]:
    """Precision, recall and F1 in percent of (heard, predicted)."""
    n = Counter(pairs)
    hit, wrong, missed = n[True, True], n[False, True], n[True, False]
    return tuple(100 * a / max(b, 1) for a, b in (
        (hit, hit + wrong), (hit, hit + missed), (2 * hit, 2 * hit + wrong + missed)))


def report(clips: list[Clip], voices: list[str]) -> None:
    """How well the pauses of the voices are met, for the marks alone and for each strength."""
    print("precision / recall / F1 of all pauses; of the added ones: per 100 sentences, precision / recall")
    for v, voice in [*enumerate(voices), (None, "all voices")]:
        own = [c for c in clips if v in (None, c.voice)]
        for strength in (0.0, 0.25, 0.5, 0.75, 1.0, None):
            every, added = [], []
            for c in own:
                got = phrasing.add_pauses(" ".join(c.words), voices[c.voice], strength).split()
                for before, after, heard in zip(c.words, got, c.pauses):
                    every.append((heard, Text.kind(after) > 0))
                    if not Text.kind(before):
                        added.append(every[-1])
            per = 100 * sum(p for _, p in added) / len(own)
            print(f"{voice:13} {'default' if strength is None else strength:>7}  "
                  "{:5.1f} / {:5.1f} / {:5.1f}".format(*rates(every))
                  + f"   {per:5.1f}: " + "{:.0f} / {:.0f}".format(*rates(added)))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--audio", type=Path, default=Path("runs/vi/audio"), help="metadata.jsonl, durations.jsonl")
    ap.add_argument("--corpus", type=Path, default=Path("runs/vi/corpus/corpus.jsonl"))
    ap.add_argument("--texts", type=Path, default=Path("runs/vi/cache"), help="the files of build_corpus")
    ap.add_argument("--out", type=Path, default=phrasing.MODEL)
    ap.add_argument("--steps", type=int, nargs=3, default=(4000, 1700, 8000), metavar="N",
                    help="commas and pauses for the large network, then the small one")
    ap.add_argument("--read", type=int, default=170000, help="sentences for the large network to read")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--test", action="store_true", help="only score --out on the val and test clips")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    rng, voices = np.random.default_rng(0), list(DEFAULT)
    clips = read_clips(args.audio, args.corpus, voices)
    if args.test:
        use(args.out)
        report([c for c in clips if c.split != "train"], voices)
        return

    left_out = [c for c in clips if c.split == "train" and zlib.crc32(c.id.encode()) % 10 == 0]
    ours = [c for c in clips if c.split == "train" and zlib.crc32(c.id.encode()) % 10]
    unseen = {" ".join(c.words) for c in clips} - {" ".join(c.words) for c in ours}
    prose = [s for s in read_prose(args.texts) if 3 <= len(s) <= 60 and " ".join(s) not in unseen]
    count = Counter(t for s in prose for t in s)
    count.update({t: OWN * n for t, n in Counter(t for c in ours for t in c.words).items()})
    known: Counter = Counter()
    for token, n in count.items():
        known[spelling(token.strip(phrasing._MARKS))] += n
    words = ["", "", "", *(w for w, _ in known.most_common())]
    number = {w: i for i, w in enumerate(words) if i > OTHER}
    text = Text(prose, number)
    own, tune = (Text([c.words for c in x], number, [c.pauses for c in x], [c.voice for c in x]) for x in (ours, left_out))
    print(f"{len(prose)} sentences of prose, {len(text.gap)} gaps; {len(ours)} clips, {len(own.gap)} gaps, "
          f"{own.pause[own.gap[own.space]].sum()} pauses at a space", flush=True)
    pairs = Pairs(text, len(words))

    # The last output is the comma. It is not asked about gaps with a mark, except to learn commas.
    n = len(voices) + 1
    commas = np.full((len(text.gap), n), np.nan, dtype=np.float32)
    commas[:, -1] = text.mark[text.gap] == 1
    inner = np.flatnonzero(text.mark[text.gap] < 2)
    large = Net(30000, 48, 192, 6, 6, n, pairs)
    train(large, [Lesson(text, inner, text.since, commas)], args.steps[0], 4096, 2e-3, 0.01, 0.1, rng, name="commas")
    train(large, [lesson(own, n)], args.steps[1], 1024, 1e-3, 0.01, 0.2, rng, name="pauses")
    print(f"large network: {loss_of(answers(large, tune, tune.since), tune):.4f} nats on the sentences left out", flush=True)

    # Any distance from the last pause can be asked about; the marks are pauses here.
    some = Text([prose[i] for i in rng.permutation(len(prose))[: args.read]], number)
    since = some.distance((some.mark > 0) | (rng.random(len(some.word)) < 0.12))
    read = answers(large, some, since)[:, :-1]
    small = Net(OTHER + 1 + WORDS, DIM, HIDDEN, BEFORE, AFTER, len(voices))
    train(small, [lesson(own, len(voices), 0.2), Lesson(some, some.space, since, read, 0.8)], args.steps[2], 4096,
          3e-3, 0.003, 0.1, rng, hurry=0.3, name="small")
    print(f"small network: {loss_of(answers(small, tune, tune.since), tune):.4f} nats, "
          f"with one word after the gap {loss_of(answers(small, tune, tune.since, known=1), tune):.4f}")
    new = args.out.with_suffix(".new.npz")  # the library may be using the old file
    export(small, words, pairs.together(own, PAIRS), voices, new)
    set_limits(new, left_out, len(voices))
    new.replace(args.out)
    use(args.out)
    print(f"{args.out}: {args.out.stat().st_size / 1000:.0f} kB. On the sentences left out:")
    report(left_out, voices)


if __name__ == "__main__":
    main()
