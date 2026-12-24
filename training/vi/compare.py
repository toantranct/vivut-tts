"""Short e2e runs that differ in one option, judged by recognizers the trainer never sees.

    python -m training.vi.compare --pack runs/vi/pack --corpus runs/vi/corpus/corpus.jsonl \
        --init runs/vi/train/predictor/checkpoints/predictor_latest.pt \
        --phonetic runs/vi/recognizer/loss.pt --judge runs/vi/recognizer/judge.pt \
        --out runs/vi/compare

Every variant starts from the same checkpoint and sees the same batches for the same number
of steps. Short clauses, read as utterances of their own, tell how well the first syllable is
spoken. With ``--ckpts`` nothing is trained, and finished checkpoints are compared, for
example those of one long run (the last one is not always the best). The recognizers (``judge.pt`` and PhoWhisper) then listen to what a user would get,
text in and predicted durations, on the validation sentences and on sentences that are in
neither split of the corpus. F0 and mel errors come from the trainer's own validation.

Results: ``COMPARE.md`` and ``compare.json``. Finished parts are kept, so after an
interruption the same command continues.
"""
from __future__ import annotations

import argparse
import bz2
import json
import random
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np
import torch

from training.hub import get_vocab_path
from vivut.text.textnorm_vi import (
    build_vi_vocab,
    normalize_vi,
    phonemize_vi,
    tokenize_ipa,
    tokens_to_ids,
)
from data.vi.check_phones import MERGED
from training.dataset import HOP_80HZ
from training.vi.dataset import Pack
from training.vi.eval_metrics import count_errors, difference, estimate
from training.vi.recognizer import load_recognizer, score_segments
from training.vi.train import load_models

VARIANTS = {
    "base": "",
    "phon03": "--phonetic {phonetic} --w-phon 0.3",
    "phon": "--phonetic {phonetic} --w-phon 1.0",
    "phon3": "--phonetic {phonetic} --w-phon 3.0",
    "fm": "--phonetic {phonetic} --w-phon 1.0 --w-fm 30",
    "fm_adv": "--phonetic {phonetic} --w-phon 1.0 --w-fm 30 --w-adv 2",
    "base_seed1": "--seed 1",  # not a candidate: shows how far apart two equal runs are
}
# Not trained here: the teacher, and the teacher through WORLD. A gap of the student that is no
# larger than the one of WORLD may be the sound of a parametric vocoder and not wrong sounds.
CONTROLS = ("teacher", "teacher_world")
ROLES = ("onset", "nucleus", "coda", "tone")
# Error rates, lower is better. "doubt" is 1 - the judge's mean probability of the right sound.
RATES = (*ROLES, "doubt", "per", "ser", "ter")
PLACES = ("tone_first", "tone_later", "onset_first", "onset_later")  # syllable of the utterance
VOICES = Path(__file__).parents[2] / "data/vi/voices.json"


def train_variant(args: argparse.Namespace, name: str) -> Path:
    """Checkpoint of the finished run; a run that is complete already is not repeated."""
    out = args.out / name
    ckpt = out / f"checkpoints/e2e_step{args.steps}.pt"
    if not ckpt.exists():
        cmd = [
            sys.executable, "-u", "-m", "training.vi.train", "--phase", "e2e", "--pack", args.pack,
            "--init", args.init, "--out-dir", out, "--steps", args.steps, "--resume", "--keep-alive",
            "--warmup-steps", 100, "--adv-start", args.steps // 10, "--adv-ramp", args.steps // 10,
            "--eval-every", args.steps, "--save-every", max(args.steps // 3, 1),
            *VARIANTS[name].format(phonetic=args.phonetic).split(), *args.train_args.split(),
        ]
        print(f"[{name}] training {args.steps} steps", flush=True)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "train.txt").open("a", encoding="utf-8") as log:
            subprocess.run([str(c) for c in cmd], stdout=log, stderr=subprocess.STDOUT, check=True)
    return ckpt


# -- sentences --------------------------------------------------------------------------
def unseen_texts(texts: Path, corpus: Path) -> list[str]:
    """Sentences of Tatoeba that the corpus does not have, but whose words it has; shuffled."""

    def key(text: str) -> str:
        return text.lower().strip(" .,!?…")

    with corpus.open(encoding="utf-8") as f:
        seen = [json.loads(line) for line in f]
    known = {key(r[k]) for r in seen for k in ("text", "norm")}
    words = {w.strip(" .,!?…") for text in known for w in text.split()}
    with bz2.open(texts, "rt", encoding="utf-8") as f:
        pool = {unicodedata.normalize("NFC", line.split("\t")[2].strip()) for line in f if line.count("\t") > 1}
    pool = sorted(
        t for t in pool
        if 6 <= len(t.split()) <= 18 and key(t) not in known
        and all(w.strip(" .,!?…") in words for w in t.lower().split())
    )
    random.Random(0).shuffle(pool)
    return pool


def clauses(texts: list[str]) -> list[str]:
    """The parts of the sentences between commas, with 3 to 10 syllables, as sentences."""
    parts = [p.strip(" .!?…") for t in texts if "," in t for p in t.split(",")]
    return list(dict.fromkeys(p[0].upper() + p[1:] + "." for p in parts if 3 <= len(p.split()) <= 10))


def readable(texts: list[str], n: int, name: str, vocab: dict[str, int]) -> list[dict]:
    """The first ``n`` texts without foreign words, which the judge cannot score."""
    out = []
    for text in texts:
        if len(out) == n:
            break
        ipa = phonemize_vi(normalize_vi(text))
        tokens = tokenize_ipa(ipa)
        ids, unknown = tokens_to_ids(tokens, vocab)
        if not unknown and "ˈ" not in tokens:
            out.append({"sid": f"{name}-{len(out):03d}", "text": text, "ipa": ipa, "ids": ids})
    return out


def plan_readings(pack: Pack, extra: list[dict]) -> list[dict]:
    """One row per clip to synthesize: the validation clips, and every extra sentence by every voice."""
    rows = []
    for i in pack.split("val"):
        c, tok = pack.clips[i], slice(pack.tok_off[i], pack.tok_off[i] + pack.n_tok[i])
        rows.append({
            "sid": c["id"].split("-", 1)[-1], "voice": int(pack.spk_id[i]), "ipa": c["ipa"],
            "ids": pack.tokens[tok].tolist(), "clip": int(i),
        })
    return rows + [{**s, "voice": v} for v in range(len(pack.voices)) for s in extra]


# -- scores -----------------------------------------------------------------------------
@torch.inference_mode()
def speak(ckpt: Path, pack: Pack, rows: list[dict], device: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """(audio, durations) of every row, the way TorchBackend synthesizes."""
    predictor, vocoder, _ = load_models(ckpt, pack, 0)
    predictor.to(device).eval()
    vocoder.to(device).eval()
    out = []
    for r in rows:
        voice = torch.tensor([r["voice"]], device=device)
        durs, *feats = predictor.infer_single(torch.tensor([r["ids"]], device=device), voice)
        wav = vocoder(*feats, predictor.get_dec_spk(voice))[0]
        out.append((wav.float().cpu().numpy(), durs.cpu().numpy()))
    return out


def teacher_audio(pack: Pack, rows: list[dict]) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    for r in rows:
        i = r["clip"]
        frames = slice(pack.frame_off[i], pack.frame_off[i] + pack.n_frames[i])
        durs = pack.durs[pack.tok_off[i] : pack.tok_off[i] + pack.n_tok[i]]
        out.append((pack.audio[frames].reshape(-1).astype(np.float32) / 32768.0, durs))
    return out


def world_audio(pack: Pack, rows: list[dict]) -> list[tuple[np.ndarray, np.ndarray]]:
    """The teacher's audio, taken apart by WORLD with the pitch of the pack and put together again."""
    import pyworld

    out = []
    for r, (wav, durs) in zip(rows, teacher_audio(pack, rows)):
        feats = pack.feats[pack.frame_off[r["clip"]] :][: pack.n_frames[r["clip"]]].astype(np.float64)
        f0 = np.where(feats[:, 54] > 0.5, np.exp(feats[:, 53]), 0.0)
        x, at = wav.astype(np.float64), (np.arange(len(f0)) + 0.5) / 80  # centres of the frames
        envelope = pyworld.cheaptrick(x, f0, at, 24000)
        noise = pyworld.d4c(x, f0, at, 24000)
        y = pyworld.synthesize(f0, envelope, noise, 24000, 1000 / 80)
        # WORLD puts frame k at k * 12.5 ms, half a frame before its centre.
        y = np.concatenate([np.zeros(HOP_80HZ // 2), y])[: len(wav)]
        out.append((np.pad(y, (0, len(wav) - len(y))).astype(np.float32), durs))
    return out


def misheard(h: dict, region: str) -> bool:
    """Heard as another sound, other than one that the accent makes the same: hỏi and ngã, or
    final n and ng, are no errors of a southern voice."""
    pair = {h["pred"], h["target"]}
    return len(pair) > 1 and not any(pair <= same for same in MERGED[region])


def score(rows: list[dict], audio: list, judge, transcriber, regions: list[str]) -> dict[str, list]:
    """{rate: [[errors, total] per row]}. ``regions``: the accent of each voice."""
    out: dict[str, list] = {k: [] for k in (*RATES, *PLACES)}
    for r, (wav, durs) in zip(rows, audio):
        heard = score_segments(judge, wav, r["ids"], durs)
        for role in ROLES:
            wrong = [misheard(h, regions[r["voice"]]) for h in heard if h["role"] == role]
            out[role].append([sum(wrong), len(wrong)])
        for place in PLACES:
            role, when = place.split("_")
            wrong = [
                misheard(h, regions[r["voice"]]) for h in heard
                if h["role"] == role and (h["syllable"] == 0) == (when == "first")
            ]
            out[place].append([sum(wrong), len(wrong)])
        out["doubt"].append([sum(1 - h["p"] for h in heard), len(heard)])
    # Clauses are too short for a transcriber that guesses from the context.
    texts: list[str | None] = [None if is_clause(r["sid"]) else "" for r in rows]
    for voice in {r["voice"] for r in rows}:  # the transcriber wants one voice at a time
        at = [i for i, r in enumerate(rows) if r["voice"] == voice and texts[i] is not None]
        heard = transcriber.packed([audio[i][0] for i in at], [rows[i]["ipa"] for i in at])
        for i, text in zip(at, heard):
            texts[i] = text
    for r, text in zip(rows, texts):
        errors = dict.fromkeys(("per", "ser", "ter"), (0, 0)) if text is None else count_errors(r["ipa"], text)
        for k in ("per", "ser", "ter"):
            out[k].append([int(x) for x in errors[k]])
    return out


def is_clause(sid: str) -> bool:
    return sid.startswith("clause-")


def select(result: dict, keep) -> dict:
    """The rows of a result whose (sentence id, voice) fulfils ``keep``."""
    at = [i for i, (s, v) in enumerate(zip(result["sids"], result["voices"])) if keep(s, v)]
    return {
        "sids": [result["sids"][i] for i in at],
        "scores": {k: [x[i] for i in at] for k, x in result["scores"].items()},
    }


def total(scores: dict[str, list]) -> list[list[float]]:
    """One number to rank by, [errors, total] per row: the mean of the judge's four error rates
    and the PER of PhoWhisper, with equal weight."""
    parts = []
    for keys in (ROLES, ("per",)):
        for k in keys:
            x = np.asarray(scores[k], dtype=float)
            parts.append(x / max(x[:, 1].sum(), 1) / len(keys) / 2)
    return np.sum(parts, axis=0).tolist()


def validation(ckpt: Path) -> dict:
    """What the trainer measured for this checkpoint, from the logs of its run."""
    step, run = torch.load(ckpt, map_location="cpu", weights_only=True)["step"], ckpt.parents[1]

    def last(name: str, key: str) -> dict:
        rows = [json.loads(x) for x in (run / name).read_text(encoding="utf-8").splitlines()]
        return next((r for r in reversed(rows) if r["step"] <= step and key in r), {})

    return {
        "validation": last("eval_log.jsonl", "all").get("all", {}),
        "steps_per_s": last("train_log.jsonl", "steps_per_s").get("steps_per_s", ""),
    }


# -- report -----------------------------------------------------------------------------
def cell(e: dict, bold: bool = False) -> str:
    if e["value"] is None:
        return ""
    text = f"{100 * e['value']:.1f} ({100 * e['lo']:.1f} to {100 * e['hi']:.1f})"
    return f"**{text}**" if bold else text


def voice_rows(results: dict[str, dict], voices: list[str], keys: tuple[str, ...], keep, controls: bool) -> list[list[str]]:
    """Error rates with 95% intervals for every voice and variant, on the sentences ``keep`` takes.

    With ``controls`` also the teacher rows, and bold where the paired difference to the
    teacher excludes 0 (then only sentences that the teacher has read make sense).
    """
    out = []
    for v, voice in enumerate(voices):
        ref = select(results["teacher"], lambda s, w, v=v: w == v and keep(s))
        for name, r in results.items():
            if name in CONTROLS and not controls:
                continue
            x = select(r, lambda s, w, v=v: w == v and keep(s))
            cells = []
            for k in keys:
                clear = False
                if controls and name != "teacher":
                    d = difference(x["scores"][k], x["sids"], ref["scores"][k], ref["sids"])
                    clear = d["value"] is not None and (d["lo"] > 0 or d["hi"] < 0)
                cells.append(cell(estimate(x["scores"][k], x["sids"]), clear))
            out.append([f"{voice}, {name}", *cells])
    return out


def write_report(out: Path, results: dict[str, dict], voices: list[str], n_new: int) -> None:
    """Tables in Markdown; every difference is paired by sentence, with a 95% interval."""
    everything = results
    results = {n: {**r, **select(r, lambda s, v: not is_clause(s))} for n, r in everything.items()}
    for r in results.values():
        r["scores"]["total"] = total(r["scores"])
    names = [n for n in results if n not in CONTROLS]
    base = names[0]

    def pct(e: dict) -> str:
        return "" if e["value"] is None else f"{100 * e['value']:.1f}"

    def table(head: tuple[str, ...], rows: list[list[str]]) -> list[str]:
        return ["| " + " | ".join(r) + " |" for r in (["variant", *head], ["---"] * (len(head) + 1), *rows)]

    head = ("total", *RATES)
    intro = (
        f"Error rates in % on the validation clips and {n_new} unseen sentences read by every voice; "
        "lower is better. onset to tone: judge.pt, sounds that the accent merges are no errors; "
        "doubt: 1 - its mean probability; per, ser, ter: "
        "PhoWhisper (phonemes, syllables, tones); total: the mean of the judge's four rates and PER, "
        "half and half. Among so many columns one is bold by chance now and then: trust what several "
        "columns or voices agree on."
    )
    rates = [[n, *(pct(estimate(r["scores"][k], r["sids"])) for k in head)] for n, r in results.items()]
    diffs = {
        n: {k: difference(r["scores"][k], r["sids"], results[base]["scores"][k], results[base]["sids"]) for k in head}
        for n, r in results.items() if n not in (base, *CONTROLS)
    }
    # The intervals cover the choice of the sentences. The luck of a training run is what base
    # and base_seed1 differ by; a single pair can be close by accident in one column, so the
    # typical difference over all columns is the least that counts as noise.
    seed = {k: abs(d["value"]) for k, d in diffs.get("base_seed1", {}).items()}
    typical = float(np.sqrt(np.mean([v**2 for v in seed.values()]))) if seed else 0.0
    changes = []
    for n, row in diffs.items():
        cells = []
        for k, d in row.items():
            text = f"{100 * d['value']:+.1f} ({100 * d['lo']:+.1f} to {100 * d['hi']:+.1f})"
            clear = (d["lo"] > 0 or d["hi"] < 0) and abs(d["value"]) > max(seed.get(k, 0.0), typical)
            cells.append(f"**{text}**" if clear and n != "base_seed1" else text)
        changes.append([n, *cells])
    rule = f"Difference to `{base}` in percentage points, bold where it is clear: the 95% interval excludes 0"
    if seed:
        rule += (f", and it is larger than between two equal runs (row base_seed1; at least {100 * typical:.1f}, "
                 "their typical difference over all columns)")
    keys = ("f0", "f0_spread", "mel", "mcd", "dur_mae", "tf_f0", "tf_mel")
    close = [
        [n, *(f"{results[n]['validation'].get(k, float('nan')):.3f}" for k in keys), str(results[n]["steps_per_s"])]
        for n in names
    ]
    ranked = sorted((n for n in names if n != "base_seed1"), key=lambda n: estimate(results[n]["scores"]["total"], results[n]["sids"])["value"])
    lines = [
        "# E2E comparison", "", intro, "", *table(head, rates),
        "", rule + ".", "", *table(head, changes),
        "", "Validation clips against the teacher (semitones, ratio, nats, dB, frames):",
        "", *table((*keys, "steps/s"), close),
        "", f"Lowest total: `{ranked[0]}`. Ranking: {', '.join(ranked)}.",
        "The teacher rows cover only the validation clips; the next table compares on equal sentences.",
        "teacher_world is the teacher's audio after WORLD at our 80 frames per second, with our pitch:",
        "a gap of that size can be the sound of a parametric vocoder instead of wrong sounds.",
        "", "## First syllable of an utterance against all later ones",
        "", "Error rates in % with 95% intervals (judge), on all sentences and on short clauses read as",
        "utterances. The teacher rows have only the validation sentences.",
        "", *table(PLACES, [
            [n, *(cell(estimate(r["scores"][k], r["sids"])) for k in PLACES)] for n, r in everything.items()
        ]),
        "", *table(PLACES, voice_rows(everything, voices, PLACES, lambda s: True, controls=False)),
        "", "## Per voice, on the validation sentences (the same for the teacher)",
        "", "Error rates in % with 95% intervals, bold where the difference to the teacher is clear.",
        "", *table((*ROLES, "ser"), voice_rows(
            everything, voices, (*ROLES, "ser"), lambda s: not s.startswith(("new-", "clause-")), controls=True
        )),
        "", f"## Per voice, on all sentences (validation and {n_new} unseen ones)",
        "", *table((*ROLES, "ser"), voice_rows(
            everything, voices, (*ROLES, "ser"), lambda s: not is_clause(s), controls=False
        )),
    ]
    (out / "COMPARE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare options of the e2e phase in short runs")
    ap.add_argument("--pack", required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--init", help="Checkpoint of the predictor phase, start of all variants")
    ap.add_argument("--phonetic", help="loss.pt")
    ap.add_argument("--judge", required=True, help="judge.pt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS),
                    help="The first one is what the others are compared with")
    ap.add_argument("--ckpts", nargs="+", type=Path, help="Compare these e2e checkpoints instead")
    ap.add_argument("--steps", type=int, default=3000, help="Per variant, about 10 minutes")
    ap.add_argument("--train-args", default="", help="Extra trainer arguments for all variants")
    ap.add_argument("--texts", type=Path, default=Path("runs/vi/cache/vie_sentences.tsv.bz2"))
    ap.add_argument("--n-texts", type=int, default=200, help="Unseen sentences, and as many clauses")
    ap.add_argument("--asr", default="runs/vi/asr/phowhisper-medium-ct2")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    if not args.ckpts and not (args.init and args.phonetic):
        ap.error("training the variants needs --init and --phonetic")
    sys.stdout.reconfigure(encoding="utf-8")
    args.out.mkdir(parents=True, exist_ok=True)

    if args.ckpts:
        ckpts = {path.stem: path for path in args.ckpts}
    else:
        ckpts = {name: train_variant(args, name) for name in args.variants}

    pack = Pack(args.pack)
    listed = args.out / "sentences.json"
    if not listed.exists():
        vocab = build_vi_vocab(json.loads(Path(get_vocab_path()).read_text(encoding="utf-8")))
        pool = unseen_texts(args.texts, args.corpus)
        found = readable(pool, args.n_texts, "new", vocab)
        used = {r["text"] for r in found}
        found += readable(clauses([t for t in pool if t not in used]), args.n_texts, "clause", vocab)
        listed.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
    extra = json.loads(listed.read_text(encoding="utf-8"))
    rows = plan_readings(pack, extra)
    clips = [r for r in rows if "clip" in r]
    region = {v["name"]: v["region"] for v in json.loads(VOICES.read_text(encoding="utf-8"))}
    regions = [region[v] for v in pack.voices]

    judge = transcriber = None
    results = {}
    for name in (*CONTROLS, *ckpts):
        kept = args.out / f"scores_{name}.json"
        if not kept.exists():
            if judge is None:
                from data.vi.asr import Transcriber

                judge = load_recognizer(args.judge, args.device)
                kind = "int8" if args.device == "cpu" else "int8_float16"
                transcriber = Transcriber(args.asr, args.device, kind)
            use = clips if name in CONTROLS else rows
            if name == "teacher":
                audio = teacher_audio(pack, use)
            elif name == "teacher_world":
                audio = world_audio(pack, use)
            else:
                audio = speak(ckpts[name], pack, use, args.device)
            seconds = sum(len(w) for w, _ in audio) / (HOP_80HZ * 80)
            print(f"[{name}] scoring {len(use)} clips, {seconds / 60:.1f} min of audio", flush=True)
            result = {
                "sids": [r["sid"] for r in use], "voices": [r["voice"] for r in use],
                "scores": score(use, audio, judge, transcriber, regions),
            }
            if name in ckpts:
                result.update(validation(ckpts[name]))
            kept.write_text(json.dumps(result), encoding="utf-8")
        results[name] = json.loads(kept.read_text(encoding="utf-8"))
    (args.out / "compare.json").write_text(json.dumps(results), encoding="utf-8")
    write_report(args.out, results, pack.voices, sum(not is_clause(r["sid"]) for r in extra))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
