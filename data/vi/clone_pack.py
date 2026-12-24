"""The clips of the invented speakers as a pack for the training.

    python -m data.vi.clone_pack --work runs/vi/clone/work --like runs/vi/round2/pack --out runs/vi/clone/pack

The format is that of data.vi.build_pack. ``voice`` in clips.jsonl is the name of a speaker, and "voices" of meta.json
lists all of them in the order of the rows of

    speakers.npy     float32 [n, 192], the vector that the teacher spoke from
    speakers.jsonl   name, row, origin (preset, mix, design), gender, description, held_out, and what was measured
    vectors.npy      float32 [clips, 192], what the speaker encoder makes of each clip, in the order of clips.jsonl.
                     A voice that is cloned later comes from one such clip, so it is good to have learned from these

The statistics for the normalization are those of ``--like``, the pack of the model that will learn on, and the energy
is brought to its scale. The own ones are kept under "own". Clips of held-out speakers have the split "test" or "val".
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from data.vi.build_pack import ENERGY, build, select_clips
from data.vi.clone_takes import read_speakers
from data.vi.synthesize_vieneu import read_jsonl, write_jsonl

STATISTICS = ("energy_norm", "mcep_mean", "mcep_std", "lf0_mean", "lf0_std")
KEEP = ("source", "kind", "corpus_id", "n_syll", "likeness")  # of the picked takes, beside what build_pack writes
CHUNK = 1 << 18


def rescale_energy(path: Path, ours: dict, theirs: dict) -> None:
    feats = np.load(path, mmap_mode="r+")
    for k in range(0, len(feats), CHUNK):
        x = feats[k : k + CHUNK, ENERGY].astype(np.float64) * ours["std"] + ours["mean"]
        feats[k : k + CHUNK, ENERGY] = (x - theirs["mean"]) / theirs["std"]
    feats.flush()


def main(argv: list[str] | None = None) -> int:
    from data.vi.align import load_vocab

    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="A pack of the clips of invented speakers")
    ap.add_argument("--work", type=Path, required=True, help="directory with takes/picked.jsonl")
    ap.add_argument("--like", type=Path, default=Path("runs/vi/round2/pack"), help="pack whose statistics are used")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, default=Path("runs/vi/vocab.json"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    takes = args.work / "takes"
    picked = read_jsonl(takes / "picked.jsonl")
    speakers, x = read_speakers(args.work)
    have = {r["voice"] for r in picked}
    speakers = [s for s in speakers if s["name"] in have]
    x = x[[s["row"] for s in speakers]]
    aligned = {r["id"]: r for r in read_jsonl(takes / "durations.jsonl")}
    with np.load(takes / "f0.npz") as f:
        contours = {r["id"]: f[r["id"]] for r in picked}
    clips = select_clips(picked, aligned, contours, None, 0.0)
    part = args.out.with_name(args.out.name + ".new")
    meta = build(clips, contours, load_vocab(args.vocab), [s["name"] for s in speakers], takes, part, args.workers)

    like = json.loads((args.like / "meta.json").read_text(encoding="utf-8"))
    rescale_energy(part / "feats.npy", meta["energy_norm"], like["energy_norm"])
    meta |= {"own": {k: meta[k] for k in STATISTICS}} | {k: like[k] for k in STATISTICS}
    (part / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    about = {r["id"]: {k: r[k] for k in KEEP if k in r} for r in picked}
    rows = [{**r, **about[r["id"]]} for r in read_jsonl(part / "clips.jsonl")]
    write_jsonl(part / "clips.jsonl", rows)
    np.save(part / "speakers.npy", x.astype(np.float32))
    write_jsonl(part / "speakers.jsonl", [{**s, "row": k} for k, s in enumerate(speakers)])
    with np.load(takes / "vectors.npz") as z:
        where = {i: k for k, i in enumerate(z["ids"])}
        np.save(part / "vectors.npy", z["x"][[where[r["id"]] for r in rows]].astype(np.float32))
    from data.vi.build_pack import swap_dir

    swap_dir(part, args.out)
    shutil.rmtree(part, ignore_errors=True)
    split = {s: sum(r["split"] == s for r in rows) for s in dict.fromkeys(r["split"] for r in rows)}
    print(f"{args.out}: {len(speakers)} speakers, {len(rows)} clips {split}, {meta['hours']} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
