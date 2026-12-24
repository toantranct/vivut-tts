"""Make the data of the moods: every line in its mood and neutrally, by the four voices.

    python scripts/run_moods.py --voxcpm-python ENV/Scripts/python.exe --voxcpm-model DIR
    python scripts/run_moods.py --steps takes pack   # only these steps, even if they were done
    python scripts/run_moods.py --produce            # synth to pack with the refs.json that is there

Needs the first round (runs/vi: vocab.json, audio/aligner.pt, recognizer/loss.pt and loss_b.pt) and the pack
that is to be extended (default: that of the second round). None of these is changed. Everything goes to
runs/vi/moods, the new pack to runs/vi/moods/pack.

    text      the corpus from moods.txt (CPU, a few seconds)
    acting    VoxCPM2 acts some lines of every mood in our voices, 960 clips in 3 minutes; they are also kept
              in vox/, 48 kHz. VieNeu reads the same lines neutrally (GPU)
    study     what the acting changed: pace, melody, timbre, level, and which clips are clear (GPU)
    tuning    what the moods do to a voice becomes a direction for the speaker vector of VieNeu; how far to go
              without losing the words and the voice is tried out (GPU, the directions on the CPU)
    synth     VieNeu reads every line in its mood, until some GOOD takes can be expected, and once without (GPU)
    align     durations with the aligner of the first round (CPU)
    f0        pitch of the takes, and what their mood changed (GPU)
    takes     which takes are right, and which of them has most of its mood (GPU). judge.pt stays out of this
    qc        PhoWhisper listens to the picked takes; where it hears other words the next take is picked (GPU)
    retry     more takes for the lines without a clear one, and PhoWhisper listens to all that is new (GPU)
    pack      the old clips and the new ones as a new pack (CPU)
    train     a vector for every mood of every voice, on top of --ckpt, whose own weights stay as they are: pitch,
              pace and spectrum first, then with the waveform (GPU, 7 minutes)

Each step writes logs/<step>.log and, when it succeeds, done/<step>. The steps continue where they stopped,
so after an interruption start the same command again. ``--cpu`` runs the chain without a GPU, for tests with
a few lines. ``--moods`` leaves the other moods out, everywhere.

``--produce`` is for a night without attention. It goes from synth to pack for the first group of GROUPS and then
for the next: whenever it is stopped, the pack has the moods that were finished. A step that fails is started once
more. What is finished is noted in done/<step>_<moods>; remove these files to go through it again.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_round2 import run_step

# Clips at once. VoxCPM2 fills 15 of 16 GB with 32. A frame of VieNeu takes 7 ms for one clip and 10 ms for 32
# (docs/streaming.md there), so more at once are faster; if they do not fit, mood_takes halves the batch.
BATCH = {"voxcpm": 32, "vieneu": 64}
GOOD, MORE = 3, 4  # clear takes without a fault to choose from, further takes for a line that has none
GROUPS = ((GOOD, "vui", "an_can", "buon"), (2.5, "ngac_nhien", "gap", "buc"))  # --produce: about half an hour each
# Steps in one bracket run at the same time. Only one of them may use the GPU.
PRODUCTION = (("synth",), ("align", "f0"), ("takes",), ("qc",), ("retry",), ("pack",))


def plan(args: argparse.Namespace) -> dict[str, list[list[str]]]:
    """Step name -> commands (arguments after ``python -m``)."""
    first, work, cpu = args.first, args.work, args.cpu
    vocab, device = first / "vocab.json", ["--device", "cpu"] if cpu else []
    ears = ["--ears", first / "recognizer/loss.pt", first / "recognizer/loss_b.pt"]
    only = ["--moods", *args.moods] if args.moods else []

    def listen(takes: Path) -> list[list]:
        """Everything that has to be known about the takes of a folder, and the choice among them."""
        meta, moods = takes / "metadata.jsonl", ["data.vi.pick_moods"]
        return [["data.vi.align", "--meta", meta, "--vocab", vocab, "--threads", args.threads],
                ["data.vi.f0", "--meta", meta, "--update", *device],
                [*moods, "measure", "--takes", takes, "--workers", args.threads, *device],
                [*moods, "raised", "--takes", takes],
                ["data.vi.pick_takes", "score", "--takes", takes, "--raised", takes / "raised.json", *ears,
                 "--vocab", vocab, *device],
                [*moods, "pick", "--takes", takes]]

    def transcribe(takes: Path) -> list[list]:
        return [["data.vi.qc_asr", "--audio", takes.with_name("asr"), "--second", "none", *device, *args.asr_args.split()],
                ["data.vi.pick_moods", "pick", "--takes", takes]]

    def read(folder: Path, system: str, refs: Path, *more) -> list:
        with_voxcpm = ["--voxcpm-python", args.voxcpm_python, "--voxcpm-model", args.voxcpm_model]
        return ["data.vi.mood_takes", "--system", system, "--corpus", folder / "corpus.jsonl", "--refs", refs,
                "--out", (work if folder.name == "corpus" else folder) / "takes",
                *(with_voxcpm if system == "voxcpm" else []), "--batch-size", 8 if cpu else BATCH[system],
                *(["--cpu"] if cpu else []), *more]

    refs = ["data.vi.mood_refs"]
    acting, calm, tuning, takes = work / "acting", work / "calm", work / "tuning", work / "takes"
    synth = read(work / "corpus", "vieneu", work / "refs/refs.json", *only)
    train = ["training.vi.train", "--pack", work / "pack", "--lr", "0", "--mood-share", "1", "--beginnings", "0",
             "--w-mood-size", "0.01", "--warmup-steps", "100", "--eval-every", "1000", "--save-every", "1000",
             "--resume", "--keep-alive"]
    steps = {
        "text": [["data.vi.build_moods", "--out", work, "--vocab", vocab]],
        "acting": [[*refs, "lines", "--work", work, *only],
                   read(acting, "voxcpm", args.neutral_refs, "--no-partners", "--raw", work / "vox",
                        "--minutes", args.acting_minutes),
                   read(calm, "vieneu", args.neutral_refs)],
        "study": [*listen(acting / "takes")[:3], *listen(calm / "takes")[:3], [*refs, "study", "--work", work]],
        "tuning": [[*refs, "candidates", "--work", work], read(tuning, "vieneu", tuning / "refs.json"),
                   *listen(tuning / "takes"), [*refs, "settle", "--work", work]],
        "synth": [[*synth, "--good", args.good]],
        "align": listen(takes)[:1],
        "f0": listen(takes)[1:3],
        "takes": listen(takes)[3:],
        "qc": transcribe(takes),
        "retry": [[*synth, "--takes", MORE, "--again"], *listen(takes), *transcribe(takes)],
        "pack": [["data.vi.extend_pack", "--old", args.old_pack, "--takes", takes, "--out", work / "pack",
                  "--vocab", vocab]],
        "train": [
            [*train, "--out-dir", work / "train/vectors", "--phase", "predictor", "--init", args.ckpt,
             "--lr-moods", "0.003", "--steps", "4000"],
            [*train, "--out-dir", work / "train/waveform", "--phase", "e2e", "--init",
             work / "train/vectors/checkpoints/predictor_latest.pt", "--lr-moods", "0.001", "--steps", "3000",
             "--w-adv", "0", "--w-fm", "0", "--w-valley", "0", "--w-pred", "3", "--w-world", "0", "--w-mood-stats", "0.3"]],
    }
    return {name: [[str(a) for a in cmd] for cmd in cmds] for name, cmds in steps.items()}


def produce(args: argparse.Namespace) -> int:
    """All of PRODUCTION for one group of moods after the other."""
    wanted, wait = args.moods, 0 if args.cpu else 30
    for args.good, *group in GROUPS:
        if not (moods := [m for m in group if m in (wanted or group)]):
            continue
        args.moods = moods
        steps = plan(args)

        def run(name: str) -> int:
            mark = args.work / "done" / "_".join([name, *moods])
            if mark.exists():
                return 0
            if run_step(name, steps[name], args.work):
                time.sleep(wait)  # the driver of the GPU may need a moment
                if code := run_step(name, steps[name], args.work):
                    return code
            mark.parent.mkdir(parents=True, exist_ok=True)
            mark.touch()
            return 0

        for together in PRODUCTION:
            with ThreadPoolExecutor() as pool:
                if code := max(pool.map(run, together), key=abs):
                    return code
        print(f"[{time.strftime('%H:%M:%S')}] {args.work / 'pack'} is ready with {', '.join(moods)}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Make the data of the moods")
    ap.add_argument("--first", type=Path, default=Path("runs/vi"), help="directory of the first round")
    ap.add_argument("--work", type=Path, default=Path("runs/vi/moods"))
    ap.add_argument("--old-pack", type=Path, default=Path("runs/vi/round2/pack"))
    ap.add_argument("--neutral-refs", type=Path, default=Path("runs/vi/moods/refs/neutral.json"),
                    help="the neutral clips that VoxCPM2 clones and the presets of VieNeu, see mood_takes")
    ap.add_argument("--voxcpm-python", type=Path, help="Python of the environment with the package voxcpm")
    ap.add_argument("--voxcpm-model", type=Path, help="directory of openbmb/VoxCPM2")
    ap.add_argument("--acting-minutes", type=float, default=0, help="stop the acting after this time")
    ap.add_argument("--ckpt", type=Path, default=Path("runs/vi/round2/train/e2e/checkpoints/e2e_latest.pt"),
                    help="for train: the model that gets the moods")
    ap.add_argument("--moods", nargs="+", help="only these moods")
    ap.add_argument("--steps", nargs="+", help="Only these steps, even if they were done before")
    ap.add_argument("--produce", action="store_true", help="synth to pack for one group of moods, then for the next")
    ap.add_argument("--cpu", action="store_true", help="no GPU: for a test with a few lines")
    ap.add_argument("--good", type=float, default=GOOD, help="clear takes without a fault that every line should get")
    ap.add_argument("--threads", type=int, default=12, help="of the steps on the CPU, while the GPU waits")
    ap.add_argument("--asr-args", default="", help='for qc_asr, e.g. "--first tiny"')
    args = ap.parse_args(argv)

    steps = plan(args)
    if args.produce and args.steps:
        ap.error("--produce has its own steps")
    if unknown := set(args.steps or ()) - set(steps):
        ap.error(f"unknown steps {sorted(unknown)}; choose from {', '.join(steps)}")
    todo = [n for n in steps
            if (n in args.steps if args.steps else not (args.work / "done" / n).exists())]
    if args.produce and not (args.work / "refs/refs.json").exists():
        ap.error(f"{args.work / 'refs/refs.json'} is missing: run acting, study and tuning first")
    if not args.produce and "acting" in todo and not (args.voxcpm_python and args.voxcpm_model):
        ap.error("the acting needs --voxcpm-python and --voxcpm-model")
    aligner = args.first / "audio/aligner.pt"
    needed = [aligner, args.first / "vocab.json", *(args.first / "recognizer" / n for n in ("loss.pt", "loss_b.pt"))]
    if missing := [str(p) for p in needed if not p.exists()]:
        ap.error(f"the first round is not complete: {', '.join(missing)}")
    # The aligner looks for its model next to the clips. Without this copy it would train a new one.
    for folder in (args.work / name / "takes" for name in ("acting", "calm", "tuning", ".")):
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / "aligner.pt").exists():
            shutil.copy2(aligner, folder / "aligner.pt")
    if args.produce:
        return produce(args)
    for name in todo:
        if code := run_step(name, steps[name], args.work):
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
