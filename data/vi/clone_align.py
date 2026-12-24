"""Phoneme durations for speakers that the aligner does not know.

    python -m data.vi.clone_align --work runs/vi/clone/pilot --also runs/vi/audio/metadata.jsonl

data.vi.align learns the sounds of a few voices: its networks are told whose clip it is, and the usual lengths of the
sounds are kept for each voice. With hundreds of speakers and some twenty clips of each that cannot work. So here all
speakers are one voice to the networks. What tells them apart is taken out before: the features of every speaker get
mean 0 and variance 1, from all clips of this speaker. The usual lengths are those of all speakers, at the pace of
the clip, which align.length_prior estimates anyway.

``--also`` adds clips of the known voices to the training, so that the aligner is not only taught by itself.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numba
import torch

from data.vi import align
from data.vi.synthesize_vieneu import open_append, read_jsonl, write_jsonl

ANY = "any"


def level(clips: list[dict]) -> list[dict]:
    """The clips with features that are normalized for each speaker; from then on all are one voice."""
    align.normalize(clips, align.voice_scales(clips))
    for c in clips:
        c["speaker"], c["voice"] = c["voice"], ANY
    return clips


def spread_out(rows: list[dict], most: int, least: int = 8) -> list[dict]:
    """At most ``most`` clips, whole speakers or at least ``least`` clips of each."""
    by_voice: dict[str, list] = {}
    for r in sorted(rows, key=lambda r: r["id"][::-1]):
        by_voice.setdefault(r["voice"], []).append(r)
    each = max(least, most // max(len(by_voice), 1))
    out = [r for own in by_voice.values() for r in own[:each]]
    return out[:most]


def train(rows: list[tuple[Path, list[dict]]], vocab: dict[str, int], steps: int, seed: int, threads: int) -> dict:
    clips = []
    for root, part in rows:
        clips += align.load_clips(part, root, vocab, Counter(), threads)
    return align.train_aligner(level(clips), steps, seed)


def apply(state: dict, rows: list[dict], root: Path, vocab: dict[str, int], why: Counter, threads: int) -> list[dict]:
    """Durations of all clips of some speakers. ``rows`` must hold all clips of a speaker, or many of them."""
    clips = level(align.load_clips(rows, root, vocab, why, threads))
    known = [c for c in clips if set(c["sounds"]) <= set(state["symbols"])]
    why["sound the aligner does not know"] += len(clips) - len(known)
    return align.apply_aligner(state, known, vocab) if known else []


def parts_of(rows: list[dict], size: int = 2048) -> list[list[dict]]:
    """Whole speakers, about ``size`` clips at once."""
    by_voice: dict[str, list] = {}
    for r in rows:
        by_voice.setdefault(r["voice"], []).append(r)
    out: list[list[dict]] = [[]]
    for own in by_voice.values():
        if out[-1] and len(out[-1]) + len(own) > size:
            out.append([])
        out[-1] += own
    return [p for p in out if p]


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Durations of the clips of unknown speakers")
    ap.add_argument("--work", type=Path, required=True, help="directory with takes/metadata.jsonl")
    ap.add_argument("--aligner", type=Path, help="default: takes/aligner.pt; trained if it is missing")
    ap.add_argument("--also", type=Path, nargs="*", default=[], help="metadata.jsonl of known voices, for the training")
    ap.add_argument("--train-clips", type=int, default=6000)
    ap.add_argument("--vocab", type=Path, default=Path("runs/vi/vocab.json"))
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    numba.set_num_threads(min(args.threads, numba.config.NUMBA_NUM_THREADS))
    takes, vocab, t0, why = args.work / "takes", align.load_vocab(args.vocab), time.time(), Counter()
    rows, saved, out = read_jsonl(takes / "metadata.jsonl"), args.aligner or takes / "aligner.pt", takes / "durations.jsonl"
    if not saved.exists():
        sets = [(takes, spread_out(rows, args.train_clips))]
        sets += [(p.parent, spread_out([r for r in read_jsonl(p) if r["split"] == "train"], args.train_clips // 3))
                 for p in args.also]
        torch.save(train(sets, vocab, args.steps, args.seed, args.threads), saved)
        print(f"aligner trained on {[len(p) for _, p in sets]} clips after {time.time() - t0:.0f} s", flush=True)
    state = torch.load(saved)
    done = {r["id"]: r for r in read_jsonl(out)}
    fresh = {r["voice"] for r in rows if done.get(r["id"], {}).get("source") != align.fingerprint(r)}
    todo = [r for r in rows if r["voice"] in fresh]  # all clips of a speaker, for its mean and variance
    print(f"{len(fresh)} speakers with {len(todo)} clips to align", flush=True)
    with open_append(out) as f:
        for n, part in enumerate(parts_of(todo), 1):
            for r in apply(state, part, takes, vocab, why, args.threads):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                done[r["id"]] = r
            f.flush()
            print(f"part {n}, {time.time() - t0:.0f} s", flush=True)
    current = {r["id"]: align.fingerprint(r) for r in rows}
    kept = [r for r in done.values() if current.get(r["id"]) == r["source"]]
    write_jsonl(out, kept)
    print(align.summary(kept, vocab, dict.fromkeys(current, "all speakers")))
    print(f"left out: {dict(+why) or 'none'}\nwrote {out} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
