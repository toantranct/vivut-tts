"""Text of the moods: what a voice reads to learn to sound glad, gentle, sad, surprised, hurried, annoyed.

    python -m data.vi.build_moods --out runs/vi/moods

moods.txt has, for every mood, lines that a person would say in it: half of them for an assistant
that talks to its user, half from daily life. A line in northern or southern wording is read by the
voices of that region only. The shared lines are plain statements and questions. Every voice reads
them in every mood and also neutrally: with the same words in all of them, what differs is the mood.

Writes corpus/corpus.jsonl, rows like those of build_talk with "mood" (a shared line has one row for
each mood), corpus/heldout.jsonl, the lines to judge with, and corpus/corpus_stats.json. A line that
resembles one of any held-out set is left out.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from vivut.text.textnorm_vi import TONE_TOKENS, tokenize_ipa
from data.vi.build_corpus import HELD_OUT, write
from data.vi.build_talk import HELD_OUT_TALK, REGIONS, Rows, seconds, sections

HERE = Path(__file__).parent
LINES = HERE / "moods.txt"
NEUTRAL = "neutral"
MOODS = ("vui", "an_can", "buon", "ngac_nhien", "gap", "buc")  # the first ones matter most
TAKES = 3


def build(vocab: dict[str, int], voices: list[dict]) -> tuple[list[dict], list[dict], Counter]:
    """(rows to train on, held-out rows, number of lines left out per reason)"""
    parts = sections(LINES)
    if wrong := {mood for mood, _, _ in parts} - {NEUTRAL, *MOODS}:
        raise ValueError(f"unknown moods in {LINES}: {sorted(wrong)}")
    held_out = [json.loads(x)["text"] for x in HELD_OUT_TALK.read_text(encoding="utf-8").splitlines()]
    held_out += [x.split("\t")[2] for x in HELD_OUT.read_text(encoding="utf-8").splitlines()]
    held_out += [x for (_, kind, _), lines in parts.items() if kind == "heldout" for x in lines]
    dropped: Counter = Counter()

    def rows_of(mood: str, split: str) -> list[dict]:
        found = Rows(vocab, held_out if split == "train" else [])
        for (name, kind, region), lines in parts.items():
            wanted = name == mood or kind == "shared"
            if wanted and (kind == "heldout") == (split == "heldout"):
                names = [v["name"] for v in voices if v["region"] in REGIONS[region]]
                for line in lines:
                    found.add(line, "talk", kind, names)
        dropped.update(found.dropped)
        return [{**row, "id": row["id"].replace("talk", mood.replace("_", "")), "round": 3,
                 "split": split, "takes": TAKES, "mood": mood} for row in found.rows.values()]

    train, held = ([row for mood in (NEUTRAL, *MOODS) for row in rows_of(mood, split)]
                   for split in ("train", "heldout"))
    return train, held, dropped


def summary(rows: list[dict], voices: list[str]) -> dict:
    out: dict = {
        "rows": len(rows), "clips": sum(len(r["voices"]) for r in rows),
        "takes": sum(r["takes"] * len(r["voices"]) for r in rows),
        "hours": round(sum(seconds(r) * len(r["voices"]) for r in rows) / 3600, 2), "moods": {},
    }
    for mood in dict.fromkeys(r["mood"] for r in rows):
        mine = [r for r in rows if r["mood"] == mood]
        tones = Counter(t for r in mine for t in tokenize_ipa(r["ipa"]) if t in TONE_TOKENS)
        out["moods"][mood] = {
            "lines_per_voice": {v: sum(v in r["voices"] for r in mine) for v in voices},
            "minutes_per_voice": round(
                sum(seconds(r) * len(r["voices"]) for r in mine) / 60 / len(voices), 1),
            "kinds": dict(Counter(r["kind"] for r in mine)),
            "marks": dict(Counter("..." if r["text"].endswith("...") else r["text"][-1]
                                  for r in mine)),
            "tones": dict(sorted(tones.items())),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("runs/vi/moods"), help="run directory")
    ap.add_argument("--vocab", type=Path, default=Path("runs/vi/vocab.json"))
    ap.add_argument("--voices", type=Path, default=HERE / "voices.json")
    args = ap.parse_args(argv)
    from data.vi.align import load_vocab

    voices = json.loads(args.voices.read_text(encoding="utf-8"))
    rows, held, dropped = build(load_vocab(args.vocab), voices)
    out = args.out / "corpus"
    out.mkdir(parents=True, exist_ok=True)
    for name, some in (("corpus", rows), ("heldout", held)):
        write(out / f"{name}.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in some))
    stats = {"left_out": dict(dropped), "heldout": dict(Counter(r["mood"] for r in held)),
             **summary(rows, [v["name"] for v in voices])}
    write(out / "corpus_stats.json", json.dumps(stats, ensure_ascii=False, indent=1))
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
