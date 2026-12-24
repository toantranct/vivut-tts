"""Text of the second round: conversation, single words, compounds and lists.

    python -m data.vi.build_talk --out runs/vi/round2

The first corpus is prose. Of its 28,920 training clips only 977 are replies as short as those of
a conversation, 237 have one syllable, and none of these has the tone ngã. This one has

  talk      lines of 1 to 20 syllables, written by hand (talk.txt), and the short replies of the
            first corpus (conversation.txt) once more, now with their question marks
  ending    the same words as a statement, a question and an exclamation
  single    one word on its own, all tones on all rimes and onsets (words.txt)
  word      compounds of two or three syllables
  tones, finals, series    lists: "mả, mã, mạ." / "bát, bác, mát, mác." / "cam, quýt, bưởi."

A line in northern or southern wording is read by the voices of that region, any other line by
every voice. The single words, compounds and lists are shared out; DOUBLE voices get twice as many.
The lists of words that sound alike are put together from single words (splice_lists), so these are
read by the same voice. Lines like those of heldout_talk.jsonl and heldout.tsv are left out.

Writes corpus/corpus.jsonl (one row per text, with "voices" and "takes") and corpus_stats.json.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import zlib
from collections import Counter, defaultdict
from pathlib import Path

from vivut.text.textnorm_vi import (
    TONE_TOKENS,
    normalize_vi,
    phonemize_vi,
    tokenize_ipa,
    tokens_to_ids,
)
from data.vi.build_corpus import CONVERSATION, HELD_OUT, bare_words, parse_word, write
from data.vi.splice_lists import SPLICED

HERE = Path(__file__).parent
TALK, WORDS, HELD_OUT_TALK = HERE / "talk.txt", HERE / "words.txt", HERE / "heldout_talk.jsonl"
REGIONS = {"all": ("Bắc", "Nam"), "bac": ("Bắc",), "nam": ("Nam",)}
# Lines of conversation.txt that only a southerner would say; the first round had all voices read them.
SOUTHERN = re.compile(r"\b(?:xíu|hông|nè|hén|nha|ủa)\b", re.I)
DOUBLE = ("vm_adam",)  # is hard to understand on single syllables
SHARE = {"word": 400, "tones": 130, "finals": 45, "series": 50}  # lines per voice
ROUNDS = 1, 3  # single words for every tone on every rime, 3 for a DOUBLE voice: with the words of
# the lists, which are read one by one too, it has twice as many
TAKES, TAKES_MARKED = 3, 6  # how often the teacher reads a line; TAKES_MARKED: a short "?" or "!"
SHORT = 5  # syllables
LIST_LENGTH = (3, 6)
NEAR = 80  # similarity in percent from which a longer line counts as a held-out one


def sections(path: Path) -> dict[tuple[str, ...], list[str]]:
    """{words of the heading: lines below it} of a file with headings "## kind region"."""
    out: dict[tuple[str, ...], list[str]] = defaultdict(list)
    key: tuple[str, ...] = ()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("##"):
            key = tuple(line.split()[1:])
        elif line.strip() and not line.startswith("#"):
            out[key].append(line.strip())
    return dict(out)


def spread_endings(line: str) -> list[str]:
    """"Xong rồi [.?!]" -> the three sentences, any other line as it is."""
    m = re.fullmatch(r"(.+?) \[([.?!]+)\]", line)
    return [m[1] + mark for mark in m[2]] if m else [line]


def sentence(words: list[str]) -> str:
    text = ", ".join(words)
    return f"{text[0].upper()}{text[1:]}."


# --- rows ------------------------------------------------------------------------------------


class Rows:
    """Collects the rows; a text that was seen before only gets more voices."""

    def __init__(self, vocab: dict[str, int], held_out: list[str]) -> None:
        self.vocab = vocab
        self.held_out = [bare_words(normalize_vi(t)) for t in held_out]
        self.held_out_lists = [set(w) for w, text in zip(self.held_out, held_out) if "," in text]
        self.held_out_sets = {tuple(sorted(w)) for w in self.held_out}
        self.rows: dict[str, dict] = {}
        self.dropped: Counter = Counter()

    def is_held_out(self, words: list[str], is_list: bool = False) -> bool:
        from rapidfuzz import fuzz

        if tuple(sorted(words)) in self.held_out_sets:  # the same words in another order, too
            return True
        if is_list and any(w <= set(words) for w in self.held_out_lists):
            return True
        text = " ".join(words)
        return len(words) > SHORT and any(
            fuzz.ratio(text, " ".join(w)) >= NEAR for w in self.held_out if len(w) > SHORT)

    def add(self, text: str, source: str, kind: str, voices: list[str]) -> bool:
        norm = normalize_vi(text)
        ipa = phonemize_vi(norm)
        tokens = tokenize_ipa(ipa)
        words, phones = bare_words(norm), ipa.split()
        if self.is_held_out(words, source in ("tones", "finals", "series")):
            self.dropped["held out"] += 1
            return False
        if len(words) != len(phones) or tokens_to_ids(tokens, self.vocab)[1]:
            self.dropped["not readable"] += 1
            return False
        if ipa[-1] != text[-1]:
            raise ValueError(f"{text!r} loses its mark: {ipa}")
        if source not in ("talk", "ending") and not all(parse_word(p)[0] for p in phones):
            self.dropped["not a Vietnamese syllable"] += 1
            return False
        if norm in self.rows:
            row = self.rows[norm]
            row["voices"] += [v for v in voices if v not in row["voices"]]
            self.dropped["duplicate"] += 1
            return True
        n_syll = sum(t in TONE_TOKENS for t in tokens)
        marked = text[-1] in "?!" and n_syll <= SHORT
        # The id comes from the text, so adding lines does not make the finished audio useless.
        self.rows[norm] = {
            "id": f"{source}_{zlib.crc32(norm.encode()):08x}", "text": text, "norm": norm, "ipa": ipa,
            "n_syll": n_syll, "source": source, "kind": kind, "round": 2, "split": "train",
            "voices": list(voices),
            "takes": 0 if source in SPLICED else TAKES_MARKED if marked else TAKES,
        }
        if source == "series":  # with commas the fast voices run the words of a list together
            self.rows[norm]["read"] = ipa.replace(",", ".")
        return True


def syllable(word: str) -> tuple[str, str, str, str, str] | None:
    """(onset, glide, nucleus, coda, tone)"""
    return parse_word(phonemize_vi(word).rstrip("."))[0]


def choose_singles(words: list[str], rounds: int, taken: Counter, rng: random.Random) -> list[str]:
    """For every tone on every rime ``rounds`` words, those with the rarest onset x tone first.

    ``taken`` counts how often other voices have a word: they should have different ones.
    """
    by_rime: dict[tuple, list[tuple[str, tuple]]] = defaultdict(list)
    for w in words:
        if s := syllable(w):
            by_rime[s[1:]].append((w, (s[0], s[4])))
    onsets: Counter = Counter()
    chosen: list[str] = []
    for _ in range(rounds):
        for rime in rng.sample(sorted(by_rime), len(by_rime)):
            left = [x for x in by_rime[rime] if x[0] not in chosen]
            if left:
                word, onset = min(left, key=lambda x: (taken[x[0]], onsets[x[1]], rng.random()))
                chosen.append(word)
                onsets[onset] += 1
    taken.update(chosen)
    return chosen


def deal(items: list, n: int, dealt: Counter, rng: random.Random) -> list:
    """``n`` items, those that were dealt least often first; more than there are: in several rounds."""
    out: list = []
    while len(out) < n:
        order = sorted(range(len(items)), key=lambda i: (dealt[i], rng.random()))[: n - len(out)]
        dealt.update(order)
        out += [items[i] for i in order]
    return out


def make_list(words: list[str], rng: random.Random, keep_order: bool) -> list[str]:
    """Three to six of the words."""
    n = min(len(words), rng.randint(*LIST_LENGTH))
    picked = sorted(rng.sample(range(len(words)), n))
    if not keep_order:
        rng.shuffle(picked)
    return [words[i] for i in picked]


def build(vocab: dict[str, int], voices: list[dict], seed: int = 0) -> tuple[list[dict], Counter]:
    held_out = [json.loads(x)["text"] for x in HELD_OUT_TALK.read_text(encoding="utf-8").splitlines()]
    held_out += [x.split("\t")[2] for x in HELD_OUT.read_text(encoding="utf-8").splitlines()]
    rows = Rows(vocab, held_out)

    def of_region(region: str) -> list[str]:
        return [v["name"] for v in voices if v["region"] in REGIONS[region]]

    for (kind, region), lines in sections(TALK).items():
        for line in lines:
            for text in spread_endings(line):
                rows.add(text, "ending" if kind == "ending" else "talk", kind, of_region(region))
    for text in filter(None, CONVERSATION.read_text(encoding="utf-8").split("\n")):
        rows.add(text, "talk", "reread", of_region("nam" if SOUTHERN.search(text) else "all"))

    parts = {key[0]: lines for key, lines in sections(WORDS).items()}
    singles = [w for line in parts["single"] for w in line.split()]
    compounds = [w.strip() for line in parts["words"] for w in line.split(",")]
    lists = {
        "tones": [line.split() for line in parts["tones"]],
        "finals": [line.split() for line in parts["finals"]],
        "series": [[w.strip() for w in line.split(",")] for line in parts["series"]],
    }
    whole_sets = [w for w in lists["tones"] if len(w) == 6]  # six tones on one syllable
    taken: Counter = Counter()
    dealt: dict[str, Counter] = defaultdict(Counter)
    for v in sorted(voices, key=lambda v: v["name"] not in DOUBLE):
        name, times = v["name"], 2 if v["name"] in DOUBLE else 1
        rng = random.Random(f"{seed}/{name}")
        for word in choose_singles(singles, ROUNDS[times - 1], taken, rng):
            rows.add(sentence([word]), "single", "single", [name])
        for words in whole_sets:
            for word in words:
                rows.add(sentence([word]), "single", "single", [name])
        for word in deal(compounds, times * SHARE["word"], dealt["word"], rng):
            rows.add(sentence([word]), "word", "word", [name])
        for kind, sets in lists.items():
            for words in deal(sets, times * SHARE[kind], dealt[kind], rng):
                some = make_list(words, rng, kind == "series")
                if rows.add(sentence(some), kind, kind, [name]) and kind in SPLICED:
                    for word in some:
                        rows.add(sentence([word]), "single", "single", [name])
    return list(rows.rows.values()), rows.dropped


# --- statistics ------------------------------------------------------------------------------


def seconds(row: dict) -> float:
    """Expected length of one clip, from the clips of the first round."""
    return 0.25 + 0.22 * row["n_syll"] + 0.3 * row["norm"][:-1].count(",")


def summary(rows: list[dict], voices: list[str]) -> dict:
    clips = [(r, v) for r in rows for v in r["voices"]]
    per_voice = {s: {v: sum(v == w for r, w in clips if r["source"] == s) for v in voices}
                 for s in dict.fromkeys(r["source"] for r in rows)}
    tones = Counter(t for r, _ in clips for t in tokenize_ipa(r["ipa"]) if t in TONE_TOKENS)
    alone = {v: Counter() for v in voices}
    pairs = {v: set() for v in voices}
    for r, v in clips:
        if r["n_syll"] == 1 and (s := parse_word(r["ipa"].rstrip(".?!"))[0]):
            alone[v][s[4]] += 1
            pairs[v].add(s[1:])
    return {
        "texts": len(rows), "clips": len(clips), "takes": sum(r["takes"] for r, _ in clips),
        "hours": round(sum(seconds(r) for r, _ in clips) / 3600, 2),
        "hours_of_takes": round(sum(r["takes"] * seconds(r) for r, _ in clips) / 3600, 2),
        "texts_per_source": dict(Counter(r["source"] for r in rows)),
        "texts_per_kind": dict(Counter(f"{r['source']}/{r['kind']}" for r in rows)),
        "texts_per_wording": dict(Counter("+".join(r["voices"]) if len(r["voices"]) < len(voices)
                                          else "all" for r in rows if r["source"] in ("talk", "ending"))),
        "clips_per_voice": per_voice,
        "marks": dict(Counter(r["norm"][-1] for r in rows)),
        "syllables": dict(sorted(Counter(r["n_syll"] for r in rows).items())),
        "tones": {t: tones[t] for t in TONE_TOKENS},
        "tones_of_single_syllables": {v: dict(sorted(c.items())) for v, c in alone.items()},
        "tone_x_rime_of_single_syllables": {v: len(p) for v, p in pairs.items()},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("runs/vi/round2"), help="run directory")
    ap.add_argument("--vocab", type=Path, default=Path("runs/vi/vocab.json"))
    ap.add_argument("--voices", type=Path, default=HERE / "voices.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    from data.vi.align import load_vocab

    voices = json.loads(args.voices.read_text(encoding="utf-8"))
    rows, dropped = build(load_vocab(args.vocab), voices, args.seed)
    out = args.out / "corpus"
    out.mkdir(parents=True, exist_ok=True)
    write(out / "corpus.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    stats = {"seed": args.seed, "left_out": dict(dropped), **summary(rows, [v["name"] for v in voices])}
    write(out / "corpus_stats.json", json.dumps(stats, ensure_ascii=False, indent=1))
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
