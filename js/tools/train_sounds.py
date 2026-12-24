"""Train the small network with which js/src/text/sounds.js reads foreign words: python js/tools/train_sounds.py

It learns from the 1.1 million English words of the dictionary of sea-g2p. Letters go in, two layers of gated
units (GRU) read them in both directions, and each letter says up to two sounds; the CTC loss finds out which
letter says which. The frequent words of words.txt.gz are shown four times as often. An hour on four slow
cores. Writes sounds.npz; run build_text.py afterwards. Needs PyTorch.
"""
from __future__ import annotations

import argparse
import gzip
import random
import time
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from build_text import TOOLS, sea_dictionary, textnorm_vi
from torch import nn

LETTERS = "abcdefghijklmnopqrstuvwxyz'"
FOLD = str.maketrans({"đ": "d", "ø": "o", "ł": "l", "ı": "i", "ß": "ss", "æ": "ae"})
BATCH, FRAMES = 1024, 2  # words; sounds that a letter can say
LONGEST, RARE = 24, 100  # letters of a word; words that a sound must have to be learnt
Data = dict[str, tuple[list[int], list[int]]]  # word: its letters and its sounds as numbers from 1


def letters(word: str) -> str:
    """Without accents: "café" -> "cafe"."""
    return "".join(c for c in unicodedata.normalize("NFD", word.translate(FOLD)) if not unicodedata.combining(c))


def sounds(phonemes: str) -> list[str]:
    """The tokens of a word; the mark of the stress belongs to the vowel after it."""
    out: list[str] = []
    for part in phonemes.replace("<en>", "").split():
        for token in textnorm_vi._word_tokens(part):
            if out and out[-1] in ("ˈ", "ˌ"):
                out[-1] += token
            else:
                out.append(token)
    return out


def dictionary() -> tuple[Data, list[str]]:
    """The words, and the names of the sounds."""
    single, both = sea_dictionary()
    read = {w: sounds(p) for w, p in single.items() if p.startswith("<en>")} | {w: sounds(en) for w, (_, en) in both.items()}
    count = Counter(s for spoken in read.values() for s in spoken)
    known = [s for s, n in count.most_common() if n >= RARE and not s.startswith("<")]
    number, letter = {s: i for i, s in enumerate(known, 1)}, {c: i for i, c in enumerate(LETTERS, 1)}
    out = {}
    for word in sorted(read, key=lambda w: (w == letters(w), w)):  # a word without accents is the better example
        plain, spoken = letters(word), read[word]
        frames = len(spoken) + sum(a == b for a, b in pairwise(spoken))
        if len(plain) <= LONGEST and set(plain) <= set(LETTERS) and set(spoken) <= set(known) and 0 < frames <= FRAMES * len(plain):
            out[plain] = [letter[c] for c in plain], [number[s] for s in spoken]
    return out, known


class Net(nn.Module):
    def __init__(self, n_sounds: int, width: int, hidden: int, layers: int):
        super().__init__()
        self.e = nn.Embedding(len(LETTERS) + 1, width, padding_idx=0)
        self.g = nn.GRU(width, hidden, layers, bidirectional=True, batch_first=True)
        self.o = nn.Linear(2 * hidden, FRAMES * (n_sounds + 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o(self.g(self.e(x))[0]).view(len(x), FRAMES * x.shape[1], -1)


def by_length(words: Iterable[str]) -> Iterable[list[str]]:
    groups = defaultdict(list)
    for word in words:
        groups[len(word)].append(word)
    return groups.values()


def loss(net: Net, words: list[str], data: Data) -> torch.Tensor:
    total = torch.zeros(())
    for group in by_length(words):
        y = net(torch.tensor([data[w][0] for w in group])).log_softmax(-1).transpose(0, 1)
        spoken = [data[w][1] for w in group]
        total = total + nn.functional.ctc_loss(
            y, torch.tensor([s for x in spoken for s in x]), torch.full((len(group),), len(y)),
            torch.tensor([len(x) for x in spoken]), reduction="sum", zero_infinity=True,
        )
    return total / len(words)


@torch.no_grad()
def right(net: Net, words: list[str], data: Data) -> float:
    """The share of words with every sound and every stress as in the dictionary."""
    n = 0
    for group in by_length(words):
        for at in range(0, len(group), 4096):
            part = group[at : at + 4096]
            for word, row in zip(part, net(torch.tensor([data[w][0] for w in part])).argmax(-1).tolist()):
                n += [s for i, s in enumerate(row) if s and (not i or s != row[i - 1])] == data[word][1]
    return n / len(words)


def batches(words: list[str], rnd: random.Random) -> Iterator[list[str]]:
    """Words of about the same length together."""
    words, many = rnd.sample(words, len(words)), 40 * BATCH
    parts = [sorted(words[at : at + many], key=len) for at in range(0, len(words), many)]
    out = [part[at : at + BATCH] for part in parts for at in range(0, len(part), BATCH)]
    yield from rnd.sample(out, len(out))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the network of js/src/text/sounds.js.")
    parser.add_argument("--hidden", type=int, default=56)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--width", type=int, default=24, help="how many numbers stand for a letter")
    parser.add_argument("--epochs", type=float, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, default=TOOLS / "sounds.npz")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(1)
    rnd = random.Random(5)

    data, known = dictionary()
    held = [w for w in sorted(data) if rnd.random() < 0.01]
    new = set(held)
    frequent = [w for w in gzip.decompress((TOOLS / "words.txt.gz").read_bytes()).decode().split() if w in data and w not in new]
    train = [w for w in sorted(data) if w not in new] + 3 * frequent
    net = Net(len(known), args.width, args.hidden, args.layers)
    print(f"{len(data)} words, {len(known)} sounds, {sum(p.numel() for p in net.parameters())} weights")

    steps, step, start = int(args.epochs * len(train) / BATCH), 0, time.time()
    optimizer = torch.optim.AdamW(net.parameters(), weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 6e-3, total_steps=steps + 1, pct_start=0.1)
    while step < steps:
        for batch in batches(train, rnd):
            value = loss(net, batch, data)
            optimizer.zero_grad()
            value.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            step += 1
            if step % 250 == 0 or step == steps:
                print(f"{step}/{steps} loss {value:.2f}, right: {right(net, held[:3000], data):.1%} of new words, "
                      f"{right(net, frequent[:10000], data):.1%} of frequent ones, {time.time() - start:.0f} s", flush=True)
            if step == steps:
                break
    names = {k: np.frombuffer("\n".join(v).encode(), np.uint8) for k, v in (("letters", LETTERS), ("sounds", known))}
    np.savez_compressed(args.out, **names, **{k: v.numpy().astype(np.float16) for k, v in net.state_dict().items()})


if __name__ == "__main__":
    main()
