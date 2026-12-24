"""Speech of invented speakers, from the cast to the pack.

    python -m data.vi.speakers design --count 1600      # then data/vi/voxcpm_batch.py in its environment, and
    python -m data.vi.speakers enroll                   # the vectors of the clips
    python -m data.vi.clone_run --work runs/vi/clone/work --out runs/vi/clone/pack --cast "--designs 900 --mixes 500"

    cast      who takes part, and who reads what (CPU)
    synth     the teacher reads every line from the vector of the speaker alone (GPU)
    align     durations (CPU), at the same time as
    f0        pitch (GPU)
    listen    words, sounds, speaker (GPU)
    pick      which clips are right, which speakers stay (CPU)
    vectors   what the speaker encoder makes of the picked clips (CPU)
    pack      features and arrays (CPU)

Each step writes logs/<step>.log and, when it succeeds, done/<step>. All of them go on where they were stopped, so
after an interruption start the same command again. ``--gpu`` and ``--cpu`` are commands to put in front of the steps,
for a machine that is shared, e.g. --gpu "python gpu.py" for a lock.
"""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ORDER = (("cast",), ("synth",), ("align", "f0"), ("listen",), ("pick",), ("vectors",), ("pack",))
ON_GPU = {"synth", "f0", "listen"}


def plan(args: argparse.Namespace) -> dict[str, list[str]]:
    work, takes = ["--work", str(args.work)], str(args.work / "takes")
    return {
        "cast": ["data.vi.speakers", "cast", *work, *shlex.split(args.cast)],
        "synth": ["data.vi.clone_takes", *work],
        "align": ["data.vi.clone_align", *work, "--threads", str(args.threads), *(["--aligner", str(args.aligner)] if args.aligner else [])],
        "f0": ["data.vi.clone_f0", "--meta", f"{takes}/metadata.jsonl"],
        "listen": ["data.vi.clone_qc", "listen", *work],
        "pick": ["data.vi.clone_qc", "pick", *work],
        "vectors": ["data.vi.clone_qc", "vectors", *work, "--workers", str(args.threads)],
        "pack": ["data.vi.clone_pack", *work, "--out", str(args.out), "--like", str(args.like), "--workers", str(args.threads)],
    }


def run(name: str, command: list[str], args: argparse.Namespace) -> int:
    mark = args.work / "done" / name
    if mark.exists() and name not in (args.steps or ()):
        return 0
    before = shlex.split(args.gpu if name in ON_GPU else args.cpu)
    if before and Path(before[0]).exists():  # Windows does not start relative paths with forward slashes
        before[0] = str(Path(before[0]).resolve())
    (args.work / "logs").mkdir(parents=True, exist_ok=True)
    start = time.time()
    with (args.work / "logs" / f"{name}.log").open("a", encoding="utf-8") as log:
        log.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(command)}\n")
        log.flush()
        code = subprocess.run([*before, sys.executable, "-u", "-m", *command], stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    print(f"[{time.strftime('%H:%M:%S')}] {name}: {'done' if not code else f'code {code}'} after {time.time() - start:.0f} s", flush=True)
    if not code:
        mark.parent.mkdir(parents=True, exist_ok=True)
        mark.touch()
    return code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Speech of invented speakers as a pack")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="the pack")
    ap.add_argument("--like", type=Path, default=Path("runs/vi/round2/pack"), help="pack whose statistics are used")
    ap.add_argument("--cast", default="", help="options of data.vi.speakers cast")
    ap.add_argument("--aligner", type=Path, help="trained by an earlier run of clone_align")
    ap.add_argument("--steps", nargs="+", help="only these steps, even if they were done")
    ap.add_argument("--gpu", default="", help="command in front of the steps on the GPU")
    ap.add_argument("--cpu", default="", help="command in front of the others")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(argv)
    steps = plan(args)
    if unknown := set(args.steps or ()) - set(steps):
        ap.error(f"unknown steps {sorted(unknown)}; choose from {', '.join(steps)}")
    for together in ORDER:
        names = [n for n in together if not args.steps or n in args.steps]
        with ThreadPoolExecutor() as pool:
            if code := max(pool.map(lambda n: run(n, steps[n], args), names), key=abs, default=0):
                return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
