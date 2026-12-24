"""The teacher reads lines as invented speakers, each of them nothing but a vector of 192 numbers.

    python -m data.vi.clone_takes --work runs/vi/clone/pilot

VieNeu usually also hears the codes of a clip of the voice. Here it gets the vector alone (see data.vi.speakers), so
that the vector says all there is to know about the voice, and a student can learn to speak from it.

work/speakers.npy [n, 192] and speakers.jsonl name the speakers, work/lines.jsonl says who reads what: "clip",
"voice" (the name of the speaker), "ipa" and the other fields of a row of the corpus, and "takes". One row per take
goes to work/takes/metadata.jsonl, as in synth_takes. A batch mixes the speakers and holds lines of about the same
length. It has its own seed, so a run can be stopped and started again.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from data.vi.mood_takes import CloneTeacher, seed_of
from data.vi.synth_takes import take_id
from data.vi.synthesize_vieneu import open_append, read_jsonl, save_clip

FIELDS = ("clip", "corpus_id", "voice", "text", "ipa", "n_syll", "source", "kind", "split")


def plan_takes(lines: list[dict], again: dict[str, int] | None = None, more: int = 0) -> list[dict]:
    """One dict per take, by length. ``again``: only these clips, which have so many takes already, get ``more``."""
    out = []
    for r in lines:
        if again is None or r["clip"] in again:
            first, n = (again or {}).get(r["clip"], 0), more if again is not None else r["takes"]
            out += [{**r, "id": take_id(r["clip"], k), "take": k} for k in range(first, first + n)]
    return sorted(out, key=lambda t: (len(t["ipa"]), t["id"]))


def make(takes: list[dict], vectors: dict[str, np.ndarray], out: Path, teacher: CloneTeacher, batch_size: int = 64,
         seed: int = 5, codes: dict[str, np.ndarray] | None = None, minutes: float = 0) -> int:
    """Read the takes that are not in metadata.jsonl yet; the number that is still missing at the end."""
    done = {r["id"] for r in read_jsonl(out / "metadata.jsonl")}
    batches = [takes[k : k + batch_size] for k in range(0, len(takes), batch_size)]
    batches = [b for b in batches if any(t["id"] not in done for t in b)]
    total = sum(t["id"] not in done for b in batches for t in b)
    print(f"{len(takes)} takes planned, {total} to make now", flush=True)
    for voice in {t["voice"] for b in batches for t in b}:
        (out / voice).mkdir(parents=True, exist_ok=True)
    made, seconds, t0 = 0, 0.0, time.time()
    pending: deque = deque()
    with open_append(out / "metadata.jsonl") as meta, ThreadPoolExecutor(6) as pool:
        for n, batch in enumerate(batches, 1):
            refs = [(vectors[t["voice"]], (codes or {}).get(t["voice"])) for t in batch]
            wavs = teacher.read([t["ipa"] for t in batch], refs, seed_of(batch[0]["id"], seed))
            pending.append([(t, pool.submit(save_clip, out / t["voice"] / f"{t['id']}.wav", x))
                            for t, x in zip(batch, wavs) if t["id"] not in done])
            last = n == len(batches) or bool(minutes and time.time() - t0 > 60 * minutes)
            while pending and (last or len(pending) > 3 or all(f.done() for _, f in pending[0])):
                for t, duration in pending.popleft():
                    row = {"id": t["id"], **{k: t[k] for k in FIELDS}, "audio_path": f"{t['voice']}/{t['id']}.wav",
                           "duration_s": duration.result(), "temperature": teacher.temperature, "attempt": t["take"]}
                    meta.write(json.dumps(row, ensure_ascii=False) + "\n")
                    made, seconds = made + 1, seconds + row["duration_s"]
                meta.flush()
            if n % 50 == 0 or last:
                dt = max(time.time() - t0, 1e-3)
                print(f"{made}/{total} takes, {seconds / 3600:.2f} h of audio, {made / dt:.1f} takes/s, "
                      f"{(total - made) / max(made, 1) * dt / 60:.1f} min left", flush=True)
            if last:
                break
    return total - made


def read_speakers(work: Path) -> tuple[list[dict], np.ndarray]:
    rows, x = read_jsonl(work / "speakers.jsonl"), np.load(work / "speakers.npy")
    if [r["row"] for r in rows] != list(range(len(x))):
        raise ValueError(f"{work}: speakers.jsonl does not fit speakers.npy")
    return rows, x


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Lines read by invented speakers")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--more", type=int, default=0, metavar="N", help="N further takes of the clips in takes/again.jsonl")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--minutes", type=float, default=0, help="stop after this time, without an error")
    ap.add_argument("--cpu", action="store_true", help="int8 build on the CPU, for tests")
    args = ap.parse_args(argv)
    rows, x = read_speakers(args.work)
    out = args.work / "takes"
    out.mkdir(exist_ok=True)
    again = {r["clip"]: r["takes"] for r in read_jsonl(out / "again.jsonl")} if args.more else None
    takes = plan_takes(read_jsonl(args.work / "lines.jsonl"), again, args.more)
    vectors = {r["name"]: x[r["row"]] for r in rows}
    make(takes, vectors, out, CloneTeacher(args.temperature, args.cpu), args.batch_size, args.seed, minutes=args.minutes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
