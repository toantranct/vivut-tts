"""Make the data of the second round: conversation, single words and lists, best of several takes.

    python scripts/run_round2.py                       # everything that is not done yet
    python scripts/run_round2.py --steps pack phones   # only these steps, even if they were done

Needs the first round: runs/vi/pack, audio/aligner.pt and recognizer/loss.pt, and for "marks" also
audio/qc.jsonl and recognizer/judge.pt. None of its files are changed, only recognizer/loss_b.pt is
added. Everything else goes to runs/vi/round2, the new pack to runs/vi/round2/pack.

    marks   the syllables of the first round that were not said as written: loss_b.pt,
            wrong_syllables.jsonl and clips_to_return.jsonl (CPU, 85 minutes; nothing if they exist)
    text    the corpus from talk.txt and words.txt (CPU, a few seconds)
    synth   the teacher reads every line 3 times, a short "?" or "!" 6 times (GPU)
    align   durations with the aligner of the first round (CPU)
    f0      pitch of the takes (GPU)
    takes   loss.pt listens to every take, the best one is picked (GPU). judge.pt stays out of this,
            so that it can evaluate the result; recognizer/loss_b.pt is a second pair of ears if it exists
    qc      PhoWhisper listens to the picked sentences; where it hears other words the next best take
            is picked and transcribed (GPU)
    retry   three more takes of the lines without a clear one, twice (GPU)
    lists   "mả, mã, mạ." from the picked single words (GPU; retry has done most of it)
    pack    the old clips and the new ones as a new pack, val and test unchanged (CPU); takes
            wrong_syllables.jsonl and clips_to_return.jsonl of this directory into account
    phones  the same ears listen to the new clips inside the pack (GPU)
    train   the model of the first round learns on with the new pack and two repairs of its vocoder: a pitch
            that glides through the frames and one continuous noise (GPU, 3.5 hours). Compare the last
            checkpoints with training.vi.compare --ckpts before one of them is exported

Each step writes logs/<step>.log and, when it succeeds, done/<step>. The steps continue where they
stopped, so after an interruption start the same command again. ``--cpu`` runs the whole chain
without a GPU, with the int8 build of the teacher: only for a test with a few lines
(--work DIR with a small corpus/corpus.jsonl, --steps synth align ...).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MORE = 2  # rounds of further takes for the lines without a good one


def plan(first: Path, work: Path, old_pack: Path, cpu: bool = False,
         asr: list[str] | None = None) -> dict[str, list[list[str]]]:
    """Step name -> commands (arguments after ``python -m``). ``first``: directory of the first round."""
    takes, picked, pack = work / "takes", work / "asr", work / "pack"
    meta, vocab = takes / "metadata.jsonl", first / "vocab.json"
    ears = ["--ears", *(first / "recognizer" / name for name in ("loss.pt", "loss_b.pt")
                        if name == "loss.pt" or (first / "recognizer" / name).exists())]
    device = ["--device", "cpu"] if cpu else []
    synth = ["data.vi.synth_takes", "--corpus", work / "corpus/corpus.jsonl", "--out", takes,
             *(["--cpu", "--batch-size", "8"] if cpu else [])]
    align = ["data.vi.align", "--meta", meta, "--vocab", vocab]
    f0 = ["data.vi.f0", "--meta", meta, "--update", *device]
    score = ["data.vi.pick_takes", "score", "--takes", takes, *ears, "--vocab", vocab, *device]
    pick = ["data.vi.pick_takes", "pick", "--takes", takes]
    # One recognizer is enough: where it hears other words, another take is tried, and if it hears them
    # in that one too, it does not know the word.
    listen = ["data.vi.qc_asr", "--audio", picked, "--second", "none", *device, *(asr or [])]
    splice = ["data.vi.splice_lists", "--corpus", work / "corpus/corpus.jsonl", "--takes", takes]
    steps = {
        "marks": [["data.vi.mark_syllables", "marks", "--pack", old_pack, "--out", work,
                   "--recognizers", first / "recognizer", "--transcripts", first / "audio/qc.jsonl"]],
        "text": [["data.vi.build_talk", "--out", work, "--vocab", vocab]],
        "synth": [synth],
        "align": [align],
        "f0": [f0],
        "takes": [score, pick],
        "qc": [listen, pick, listen, pick],
        "retry": [c for _ in range(MORE) for c in (
            splice, [*synth, "--more", "3"], align, f0, score, pick, listen, pick)],
        "lists": [splice, align, f0, score, pick],
        "pack": [["data.vi.extend_pack", "--old", old_pack, "--takes", takes, "--out", pack, "--vocab", vocab,
                  *(a for flag, name in (("--wrong", "wrong_syllables.jsonl"), ("--back", "clips_to_return.jsonl"))
                    if (work / name).exists() for a in (flag, work / name))]],
        "phones": [["data.vi.pick_takes", "check", "--pack", pack, "--takes", takes,
                    *ears, *device]],
        "train": [["training.vi.train", "--phase", "e2e", "--pack", pack, "--out-dir", work / "train/e2e",
                   "--init", first / "train/e2e/checkpoints/e2e_step30000.pt",
                   "--init-disc", first / "train/e2e/resume.pt", "--phonetic", first / "recognizer/loss.pt",
                   *("--steps 70000 --lr 5e-5 --voc-lr-mult 4 --adv-start 0 --adv-ramp 1 --w-pred 3 --w-phon 2 "
                     "--w-fm 30 --w-adv 2 --w-valley 1 --f0-glide --noise-stream --w-world 0.25 "
                     "--new-share 0.15 --resume --keep-alive").split()]],
    }
    return {name: [[str(a) for a in cmd] for cmd in cmds] for name, cmds in steps.items()}


def run_step(name: str, commands: list[list[str]], work: Path) -> int:
    log = work / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with log.open("a", encoding="utf-8") as f:
        for cmd in commands:
            print(f"[{time.strftime('%H:%M:%S')}] {name}: python -m {' '.join(cmd)}", flush=True)
            f.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} python -m {' '.join(cmd)}\n")
            f.flush()
            code = subprocess.run([sys.executable, "-u", "-m", *cmd], check=False, cwd=ROOT, stdout=f,
                                  stderr=subprocess.STDOUT).returncode
            if code:
                print(f"{name} failed with exit code {code}, see {log}", flush=True)
                return code
    done = work / "done" / name
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
    print(f"[{time.strftime('%H:%M:%S')}] {name} done in {(time.time() - start) / 60:.1f} min", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Make the data of the second round")
    ap.add_argument("--first", type=Path, default=Path("runs/vi"), help="directory of the first round")
    ap.add_argument("--work", type=Path, default=Path("runs/vi/round2"))
    ap.add_argument("--old-pack", type=Path, help="default: <first>/pack")
    ap.add_argument("--steps", nargs="+", help="Only these steps, even if they were done before")
    ap.add_argument("--cpu", action="store_true", help="no GPU: for a test with a few lines")
    ap.add_argument("--asr-args", default="", help='for qc_asr, e.g. "--first tiny"')
    args = ap.parse_args(argv)

    old_pack = args.old_pack or args.first / "pack"
    steps = plan(args.first, args.work, old_pack, args.cpu, args.asr_args.split())
    if unknown := set(args.steps or ()) - set(steps):
        ap.error(f"unknown steps {sorted(unknown)}; choose from {', '.join(steps)}")
    aligner = args.first / "audio/aligner.pt"
    needed = [aligner, args.first / "recognizer/loss.pt", args.first / "vocab.json", old_pack / "meta.json"]
    if missing := [str(p) for p in needed if not p.exists()]:
        ap.error(f"the first round is not complete: {', '.join(missing)}")
    # The aligner looks for its model next to the clips. Without this copy it would train a new one.
    (args.work / "takes").mkdir(parents=True, exist_ok=True)
    if not (args.work / "takes/aligner.pt").exists():
        shutil.copy2(aligner, args.work / "takes/aligner.pt")

    todo = [n for n in steps
            if (n in args.steps if args.steps else not (args.work / "done" / n).exists())]
    for name in todo:
        # Planned again before each step: "marks" makes files that later steps use only if they exist.
        steps = plan(args.first, args.work, old_pack, args.cpu, args.asr_args.split())
        if code := run_step(name, steps[name], args.work):
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
