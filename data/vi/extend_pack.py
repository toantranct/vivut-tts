"""The pack of the first round plus the picked takes of the second round, as a new pack.

    python -m data.vi.extend_pack --old runs/vi/pack --takes runs/vi/round2/takes --out runs/vi/round2/pack

The old clips come first and keep their offsets and features bit for bit, and val and test do not
change. With ``--wrong``, a list of syllables that the teacher spoke wrongly goes into the pack and
replaces the one of the first syllables: no loss uses them. ``--back`` names rejected clips that can
be learned from after all, because the list covers what is wrong in them. The normalization statistics
stay those of the old pack too, because the model of the first round was trained with them; only the
energy of the new clips is brought to that scale.

Every row of clips.jsonl gets "round" (1 or 2) and "source". The new rows also have "kind" and
"take". Needs the alignment (durations.jsonl) and F0 (f0.npz) of the takes and picked.jsonl.

Takes that were read in a mood (data.vi.pick_moods) keep "system", "mood" and "mood_score", and the neutral
takes that come with them the mood "neutral": the moods are compared with these, not with the clips of the
earlier rounds, which have no mood.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from data.features import FS, HOP_80HZ
from data.vi.build_pack import ENERGY, build, select_clips, swap_dir
from data.vi.check_phones import source
from data.vi.synthesize_vieneu import read_jsonl, write_jsonl

CHUNK = 1 << 18  # rows that are copied at once


def append(old: Path, new: Path, out: Path, change=lambda x: x) -> None:
    """Write the rows of two .npy files one after the other. ``change`` is applied to the new ones."""
    a, b = (np.load(p, mmap_mode="r") for p in (old, new))
    if a.dtype != b.dtype or a.shape[1:] != b.shape[1:]:
        raise ValueError(f"{old} and {new} do not have the same kind of rows")
    x = np.lib.format.open_memmap(out, mode="w+", dtype=a.dtype, shape=(len(a) + len(b), *a.shape[1:]))
    for part, start, f in ((a, 0, lambda x: x), (b, len(a), change)):
        for k in range(0, len(part), CHUNK):
            x[start + k : start + min(k + CHUNK, len(part))] = f(np.array(part[k : k + CHUNK]))
    x.flush()


def fields(clip: dict) -> dict:
    """What the row of a new clip says beside the text."""
    more = ("system", "mood", "mood_score", "level_db")
    return {"round": clip["round"], "source": clip["source"], "kind": clip["kind"], "take": clip["attempt"],
            **{k: clip[k] for k in more if k in clip}}


def merge(old: Path, new: Path, out: Path, about: dict[str, dict], wrong: Path | None = None,
          back: set[str] = frozenset()) -> dict:
    """``about``: further fields for the row of each new clip id. ``back``: rejected clips to use."""
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    metas = [json.loads((p / "meta.json").read_text(encoding="utf-8")) for p in (old, new)]
    for key in ("format", "sample_rate", "hop", "voices"):
        if metas[0][key] != metas[1][key]:
            raise ValueError(f"The packs differ in {key}: {metas[0][key]} and {metas[1][key]}")

    ours, theirs = metas[1]["energy_norm"], metas[0]["energy_norm"]

    def rescale(x: np.ndarray) -> np.ndarray:
        energy = x[:, ENERGY].astype(np.float64) * ours["std"] + ours["mean"]
        x[:, ENERGY] = (energy - theirs["mean"]) / theirs["std"]
        return x

    for name, change in (("tokens", None), ("durs", None), ("feats", rescale), ("audio", None)):
        append(old / f"{name}.npy", new / f"{name}.npy", tmp / f"{name}.npy", *([change] if change else []))

    first, second = (read_jsonl(p / "clips.jsonl") for p in (old, new))
    n_tok = len(np.load(old / "tokens.npy", mmap_mode="r"))
    n_frames = len(np.load(old / "feats.npy", mmap_mode="r"))
    rows = [{**r, "round": r.get("round", 1), "source": r.get("source", source(r["id"]))} for r in first]
    rows += [{**r, "tok_off": r["tok_off"] + n_tok, "frame_off": r["frame_off"] + n_frames, **about[r["id"]]}
             for r in second]
    for r in rows:
        if r["id"] in back and r["split"] == "rejected":
            r["split"] = "train"
    write_jsonl(tmp / "clips.jsonl", rows)
    if wrong:
        shutil.copy2(wrong, tmp / "wrong_syllables.jsonl")
    else:
        for name in ("first_syllables.jsonl", "wrong_syllables.jsonl"):
            if (old / name).exists():
                shutil.copy2(old / name, tmp / name)
    frames = n_frames + metas[1]["n_frames"]
    meta = {**metas[0], "n_clips": len(rows), "n_frames": frames,
            "hours": round(frames * HOP_80HZ / FS / 3600, 3)}
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    swap_dir(tmp, out)
    return meta


def main(argv: list[str] | None = None) -> int:
    from data.vi.align import load_vocab

    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--old", type=Path, required=True, help="pack of the first round")
    ap.add_argument("--takes", type=Path, required=True, help="directory with picked.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, default=Path("runs/vi/vocab.json"))
    ap.add_argument("--wrong", type=Path, help="wrong_syllables.jsonl for the old clips")
    ap.add_argument("--back", type=Path, help="jsonl with the ids of rejected clips to use again")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    if args.out.resolve() == args.old.resolve():
        ap.error("--out must be another directory than --old")
    if args.back and not args.wrong:
        ap.error("--back needs --wrong: the bad syllables of these clips must not be learned")

    t0 = time.time()
    picked = read_jsonl(args.takes / "picked.jsonl")
    aligned = {r["id"]: r for r in read_jsonl(args.takes / "durations.jsonl")}
    with np.load(args.takes / "f0.npz") as f:
        known = set(f.files)
        contours = {r["id"]: f[r["id"]] for r in picked if r["id"] in known}
    voices = json.loads((args.old / "meta.json").read_text(encoding="utf-8"))["voices"]
    clips = select_clips(picked, aligned, contours, None, 0.0)
    old_ids = {r["id"] for r in read_jsonl(args.old / "clips.jsonl")}
    if twice := old_ids & {c["clip"] for c in clips}:
        raise SystemExit(f"{len(twice)} new clips are in the old pack already: {sorted(twice)[:3]}")
    contours = {c["clip"]: contours[c["id"]] for c in clips}
    about = {c["clip"]: fields(c) for c in clips}
    part = args.out.with_name(args.out.name + ".new")
    build([{**c, "id": c["clip"]} for c in clips], contours, load_vocab(args.vocab), voices, args.takes, part,
          args.workers)
    back = {r["id"] for r in read_jsonl(args.back)} if args.back else frozenset()
    meta = merge(args.old, part, args.out, about, args.wrong, back)
    shutil.rmtree(part, ignore_errors=True)

    rows = [r for r in read_jsonl(args.out / "clips.jsonl") if r["id"] in about]
    seconds, group = Counter(), {r["id"]: f"{r['source']} {r.get('mood', '')}".strip() for r in rows}
    for r in rows:
        seconds[group[r["id"]]] += r["n_frames"] * HOP_80HZ / FS
    print(f"{args.out}: {meta['n_clips']} clips, {meta['hours']} h, of these new: {len(rows)} clips, "
          f"{sum(seconds.values()) / 3600:.2f} h ({time.time() - t0:.0f} s)")
    for name, n in Counter(group.values()).most_common():
        print(f"  {name:18s}{n:6d} clips {seconds[name] / 60:7.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
