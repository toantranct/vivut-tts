"""Coarse F0 of the clips of very many speakers, like data.vi.f0, which takes the voices one by one.

    python -m data.vi.clone_f0 --meta runs/vi/clone/work/takes/metadata.jsonl

The first pass searches everywhere, and its contours give the range of every speaker. The second pass searches in
this range only. A batch holds clips of about the same length, of any speakers. Clips that have a contour keep it, but
a speaker with new clips is done again as a whole.
"""
from __future__ import annotations

import argparse
import os
import time
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from data.vi.f0 import WIDE_RANGE, Tracker, voice_range
from data.vi.synthesize_vieneu import read_jsonl


def contours(track, rows: list[dict], root: Path, ranges: dict[str, tuple[float, float]], batch: int) -> Iterator[tuple[dict, np.ndarray]]:
    """(row, F0) of every clip; ``ranges``: where to search, by speaker."""
    from data.vi.align import read_wav

    rows = sorted(rows, key=lambda r: r["duration_s"])
    parts = [rows[k : k + batch] for k in range(0, len(rows), batch)]
    with ThreadPoolExecutor(8) as pool:
        for k in range(0, len(parts), 16):
            wavs = pool.map(lambda r: read_wav(root / r["audio_path"]), [r for p in parts[k : k + 16] for r in p])
            for part in parts[k : k + 16]:
                limits = np.array([ranges.get(r["voice"], WIDE_RANGE) for r in part])
                yield from zip(part, track([next(wavs) for _ in part], limits[:, 0], limits[:, 1]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="F0 of many speakers")
    ap.add_argument("--meta", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    t0, path = time.time(), args.meta.with_name("f0.npz")
    out: dict[str, np.ndarray] = dict(np.load(path)) if path.exists() else {}
    rows = read_jsonl(args.meta)
    fresh = {r["voice"] for r in rows if r["id"] not in out}
    rows = [r for r in rows if r["voice"] in fresh]
    print(f"{len(out)} contours, {len(fresh)} speakers with {len(rows)} clips to do", flush=True)
    if not rows:
        return 0
    track = Tracker(args.device)
    wide = defaultdict(list)
    for r, f in contours(track, rows, args.meta.parent, {}, args.batch_size):
        wide[r["voice"]].append(f)
    ranges = {v: voice_range(np.concatenate(f)) for v, f in wide.items() if any((x > 0).any() for x in f)}
    print(f"ranges of {len(ranges)} speakers after {time.time() - t0:.0f} s", flush=True)
    out |= {r["id"]: f for r, f in contours(track, rows, args.meta.parent, ranges, args.batch_size)}
    part = path.with_name(path.name + ".part")
    with part.open("wb") as f:
        np.savez(f, **out)
    os.replace(part, path)
    print(f"wrote {path}: {len(out)} clips in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
