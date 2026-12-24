"""Run the Vietnamese pipeline, from the text corpus to the exported and evaluated model.

    python scripts/run_vi.py                      # everything that is not done yet
    python scripts/run_vi.py --steps align pack   # only these steps, even if they were done
    python scripts/run_vi.py --steps export speed systems evaluate --ckpt FILE   # another model

Each step writes runs/vi/logs/<step>.log and, when it succeeds, runs/vi/done/<step>. The steps
themselves continue where they stopped, so after an interruption start the same command again.
When "speed" or "systems" fails, the rest still runs: the report says what is missing.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RETRIES = 2  # rounds in which the teacher reads the clips again that failed the quality check
OPTIONAL = ("speed", "systems")  # a failure here does not stop the steps after it
# A first run with the defaults of the trainer (64,000 steps, --lr 2e-4, --adv-start 2000) diverged
# after 6,000 steps. This one stayed flat to its end.
E2E = ("--steps 30000 --lr 5e-5 --voc-lr-mult 4 --w-pred 3 --w-phon 2 --w-fm 30 --w-adv 2 "
       "--adv-start 300 --adv-ramp 300").split()


def plan(work: Path, voc_steps: list[str], pred_steps: list[str], ckpt: Path | None = None,
         piper: str | None = None, eval_args: list[str] | None = None) -> dict[str, list[list[str]]]:
    """Step name -> commands (arguments after ``python -m``). ``ckpt``: the model to export
    (default: the last one of the training). ``piper``: python of the environment with piper-tts."""
    audio, pack, runs, export = work / "audio", work / "pack", work / "train", work / "export"
    vocab, meta, qc = work / "vocab.json", audio / "metadata.jsonl", audio / "qc.jsonl"
    corpus, judge = work / "corpus/corpus.jsonl", work / "recognizer/judge.pt"
    systems, first = work / "systems", runs / "predictor/checkpoints/predictor_latest.pt"
    start = runs / "predictor2/checkpoints/predictor_latest.pt"
    latest = runs / "e2e/checkpoints/e2e_latest.pt"
    synth = ["data.vi.synthesize_vieneu", "--corpus", corpus, "--out", audio]
    check = ["data.vi.qc_asr", "--audio", audio]
    others = ["training.vi.benchmark_systems", "--corpus", corpus, "--out", systems,
              *(["--piper-python", piper] if piper else [])]
    score = ["training.vi.evaluate", "--pack", pack, "--corpus", corpus, "--judge", judge,
             "--systems", systems, "--out", work / "report", "--cache", work / "eval_cache.jsonl",
             *(eval_args or [])]
    steps = {
        "corpus": [["data.vi.build_corpus", "--out", work]],
        "synth": [synth],
        "qc": [check],
        "retry": [cmd for _ in range(RETRIES) for cmd in ([*synth, "--retry-failed"], check)],
        "align": [["data.vi.align", "--meta", meta, "--vocab", vocab]],
        "f0": [["data.vi.f0", "--meta", meta]],
        "pack": [["data.vi.build_pack", "--meta", meta, "--qc", qc, "--vocab", vocab, "--out", pack]],
        "recognizers": [
            ["training.vi.recognizer", "--pack", pack, "--role", role, "--out", work / f"recognizer/{role}.pt"]
            for role in ("loss", "judge")
        ],
        "phones": [["data.vi.check_phones", "--pack", pack, "--recognizers", work / "recognizer"]],
        "first": [["data.vi.mark_syllables", "first", "--pack", pack, "--recognizers", work / "recognizer",
                   "--out", pack]],
        "predictor": [["training.vi.train", "--phase", "predictor", "--pack", pack, "--out-dir",
                       runs / "predictor", "--resume", "--keep-alive", *pred_steps]],
        # The teacher begins its sentences less clearly than the parts after a pause. The trainer now
        # also shows such parts as beginnings; the first run converged without them.
        "predictor2": [["training.vi.train", "--phase", "predictor", "--pack", pack, "--out-dir",
                        runs / "predictor2", "--init", first, "--steps", "10000", "--lr", "3e-4",
                        "--warmup-steps", "200", "--resume", "--keep-alive"]],
        "compare": [["training.vi.compare", "--pack", pack, "--corpus", corpus,
                     "--init", start, "--phonetic", work / "recognizer/loss.pt",
                     "--judge", judge, "--out", work / "compare"]],
        "e2e": [["training.vi.train", "--phase", "e2e", "--pack", pack, "--out-dir", runs / "e2e",
                 "--init", start, "--phonetic", work / "recognizer/loss.pt",
                 "--resume", "--keep-alive", *E2E, *voc_steps]],
        "export": [["training.export_onnx", "--ckpt", ckpt or latest, "--vocab", vocab,
                    "--out-dir", export, "--prefix", "vivut"]],
        "speed": [[*others, "--speed", "--onnx-dir", export]],
        "systems": [others, [*score, "--steps", "others"]],
        # The export saves the weights it used as vivut.pt. The evaluation reads them from there,
        # so it cannot judge another checkpoint than the exported one.
        "evaluate": [[*score, "--ckpt", export / "vivut.pt", "--onnx-dir", export]],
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
    ap = argparse.ArgumentParser(description="Run the Vietnamese pipeline")
    ap.add_argument("--work", type=Path, default=Path("runs/vi"))
    ap.add_argument("--steps", nargs="+", help="Only these steps, even if they were done before")
    ap.add_argument("--predictor-args", default="", help='Extra trainer arguments, e.g. "--steps 40000"')
    ap.add_argument("--e2e-args", default="")
    ap.add_argument("--evaluate-args", default="",
                    help='For a quick check without a GPU: "--device cpu --asr tiny --limit 3"')
    ap.add_argument("--ckpt", type=Path, metavar="FILE",
                    help="Checkpoint to export and evaluate (default: the last one of the training)")
    ap.add_argument("--piper-python", default=os.environ.get("PIPER_PYTHON"), metavar="FILE",
                    help="python with piper-tts, which needs its own environment (default: "
                    "$PIPER_PYTHON); without it Piper is left out")
    args = ap.parse_args(argv)

    steps = plan(args.work, args.e2e_args.split(), args.predictor_args.split(), args.ckpt,
                 args.piper_python, args.evaluate_args.split())
    if unknown := set(args.steps or ()) - set(steps):
        ap.error(f"unknown steps {sorted(unknown)}; choose from {', '.join(steps)}")
    todo = [n for n in steps
            if (n in args.steps if args.steps else not (args.work / "done" / n).exists())]
    if args.ckpt and "export" not in todo:
        ap.error("--ckpt chooses the model for the step export, which would not run. Add "
                 "--steps export speed systems evaluate")
    if args.ckpt and not args.ckpt.is_file():
        ap.error(f"{args.ckpt} does not exist")
    failed = 0
    for name in todo:
        code = run_step(name, steps[name], args.work)
        if code and name not in OPTIONAL:
            return code
        if code:
            print(f"Going on without {name}: the report will say what is missing", flush=True)
        failed = failed or code
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
