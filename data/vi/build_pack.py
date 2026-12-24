"""Acoustic features and token durations of the Vietnamese corpus as one memory-mapped pack.

Same mcep / bap / energy definitions as the English data (``data.features``), because the vocoder
is warm-started from it; F0 and voicing come from ``data.vi.f0``. The phonemes come from the
aligner, which moved the punctuation to where the audio has a pause.

    pack/meta.json   sample rate, voices, normalization statistics
    pack/clips.jsonl one row per clip with its offsets into the arrays below
    pack/tokens.npy, durs.npy   int16   [sum n_tok]           BOS and EOS included
    pack/feats.npy   float32 [sum n_frames, 56]    mcep 48, bap 5, log_f0, voicing, energy
    pack/audio.npy              int16   [sum n_frames * 300]

Usage (from the repo root, after data.vi.align; data.vi.f0 is run first if its result is missing
or older than the metadata):
    python -m data.vi.build_pack --meta runs/vi/audio/metadata.jsonl --qc runs/vi/audio/qc.jsonl \\
        --out runs/vi/pack
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from vivut.text.textnorm_vi import TONE_IDS, tokens_to_ids
from data.features import (
    FS, HOP_80HZ, N_BAP, N_MCEP, compute_log_energy_80hz, extract_80hz_features, n_frames_80hz,
)
from data.vi.f0 import refine_f0
from data.vi.synthesize_vieneu import read_jsonl

N_FEAT = N_MCEP + N_BAP + 3
LF0, VOICING, ENERGY = N_FEAT - 3, N_FEAT - 2, N_FEAT - 1


def read_pcm16(path: str) -> np.ndarray:
    import soundfile as sf

    pcm, sr = sf.read(path, dtype="int16")
    if sr != FS or pcm.ndim != 1:
        raise ValueError(f"{path}: expected {FS} Hz mono, got {sr} Hz, shape {pcm.shape}")
    return pcm


def clip_features(wav: np.ndarray, n_frames: int, coarse_f0: np.ndarray) -> np.ndarray:
    """[n_frames, 56]; the energy is not z-scored yet."""
    f = extract_80hz_features(wav, n_frames, f0=refine_f0(wav, coarse_f0))
    energy = compute_log_energy_80hz(wav, n_frames)
    out = np.column_stack([f["mcep"], f["bap"], f["log_f0"], f["voicing"], energy])
    if out.shape != (n_frames, N_FEAT) or not np.isfinite(out).all():
        raise ValueError(f"bad features: shape {out.shape}")
    return out.astype(np.float32)


def _extract(task: tuple) -> tuple[np.ndarray, list[str]]:
    """Write a few clips into the shared arrays. Returns [count, sum, sum of squares] per column
    and the clips that failed."""
    out_dir, clips = task
    feats = np.load(out_dir / "feats.npy", mmap_mode="r+")
    audio = np.load(out_dir / "audio.npy", mmap_mode="r+")
    stats = np.zeros((3, N_FEAT))
    failed = []
    for clip_id, path, off, n, coarse_f0 in clips:
        try:
            pcm = read_pcm16(path)
            if n_frames_80hz(len(pcm)) != n:
                raise ValueError(f"{n_frames_80hz(len(pcm))} frames, but the durations sum to {n}")
            x = clip_features(pcm / np.float32(32768.0), n, coarse_f0)
        except (OSError, RuntimeError, ValueError) as e:
            print(f"skipped {clip_id}: {e}", flush=True)
            failed.append(clip_id)
            continue
        audio[off * HOP_80HZ : off * HOP_80HZ + len(pcm)] = pcm
        feats[off : off + n] = x
        weight = np.ones_like(x)
        weight[:, LF0] = x[:, VOICING]
        stats += [weight.sum(0), (weight * x).sum(0, dtype=np.float64),
                  (weight * x * x).sum(0, dtype=np.float64)]
    return stats, failed


def select_clips(rows: list[dict], aligned: dict[str, dict], contours: dict[str, np.ndarray],
                 qc: dict | None, drop_worst: float) -> list[dict]:
    """Clips that passed QC and were aligned well. ``align_score`` is the confidence of the
    aligner, normalized per voice."""
    from data.vi.align import fingerprint

    why: Counter = Counter()
    out = []
    for r in rows:
        a = aligned.get(r["id"])
        if qc is not None and not qc.get(r["id"], {}).get("ok"):
            why["qc"] += 1
        elif a is None or a["source"] != fingerprint(r):
            why["not aligned"] += 1
        elif a["pauses"]["stray"]:
            why["pause inside a word"] += 1
        elif len(contours.get(r["id"], ())) != sum(a["durs"]):
            why["no F0"] += 1
        else:
            out.append({**r, "ipa": a["ipa"], "durs": a["durs"], "confidence": a["confidence"]})
    for voice in {c["voice"] for c in out}:
        own = [c for c in out if c["voice"] == voice]
        x = np.array([c["confidence"] for c in own])
        middle = np.median(x)
        spread = 1.4826 * np.median(np.abs(x - middle)) + 1e-6
        for c, v in zip(own, x):
            c["align_score"] = round(float((v - middle) / spread), 3)
    train = sorted((c["align_score"], c["id"]) for c in out if c["split"] == "train")
    worst = {i for _, i in train[: int(drop_worst * len(train))]}
    why["lowest align_score"] = len(worst)
    print(f"{len(out) - len(worst)} of {len(rows)} clips kept, dropped: {dict(why)}")
    return [c for c in out if c["id"] not in worst]


def clip_ids(row: dict, vocab: dict[str, int]) -> list[int]:
    """Token ids of a clip, checked against its durations."""
    from data.vi.align import model_tokens

    ids, _ = tokens_to_ids(model_tokens(row["ipa"], vocab)[1:-1], vocab)
    durs = np.asarray(row["durs"])
    tones = np.isin(ids, list(TONE_IDS))
    if len(ids) != len(durs) or durs.min() < 1 or (durs[tones] != 1).any():
        raise ValueError(f"{row['id']}: durations do not fit the tokens")
    return ids


def swap_dir(new: Path, old: Path) -> None:
    """Put a finished directory in place of an earlier one."""

    def rename(src: Path, dst: Path) -> None:
        for _ in range(40):  # Windows: a virus scanner may hold a fresh file for a moment
            try:
                src.rename(dst)
                return
            except PermissionError:
                time.sleep(0.5)
        raise SystemExit(f"{src} is in use. The new pack is complete in {new}.")

    trash = old.with_name(old.name + ".old")
    shutil.rmtree(trash, ignore_errors=True)
    if old.exists():
        rename(old, trash)
    rename(new, old)
    shutil.rmtree(trash, ignore_errors=True)


def build(clips: list[dict], contours: dict[str, np.ndarray], vocab: dict[str, int],
          voices: list[str], audio_dir: Path, out: Path, workers: int = 8) -> dict:
    """``contours``: the coarse F0 of data.vi.f0 for every clip id."""
    t0 = time.time()
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    if unknown := {c["voice"] for c in clips} - set(voices):
        raise ValueError(f"Voices {sorted(unknown)} are not in the voices file ({voices}).")
    rows, ids, durs, tok_off, frame_off = [], [], [], 0, 0
    for c in clips:
        tok, n = clip_ids(c, vocab), int(sum(c["durs"]))
        rows.append({
            "id": c["id"], "voice": c["voice"], "spk_id": voices.index(c["voice"]),
            "split": c["split"], "text": c["text"], "ipa": c["ipa"],
            "align_score": c["align_score"],
            "tok_off": tok_off, "n_tok": len(tok), "frame_off": frame_off, "n_frames": n,
        })
        ids += tok
        durs += c["durs"]
        tok_off += len(tok)
        frame_off += n
    np.save(tmp / "tokens.npy", np.asarray(ids, dtype=np.int16))
    np.save(tmp / "durs.npy", np.asarray(durs, dtype=np.int16))
    for name, dtype, shape in (
        ("feats", np.float32, (frame_off, N_FEAT)), ("audio", np.int16, (frame_off * HOP_80HZ,)),
    ):
        np.lib.format.open_memmap(tmp / f"{name}.npy", mode="w+", dtype=dtype, shape=shape).flush()

    stats = np.zeros((3, N_FEAT))
    failed: set[str] = set()
    with ProcessPoolExecutor(workers) as pool:
        jobs = [
            (c["id"], str(audio_dir / c["audio_path"]), r["frame_off"], r["n_frames"],
             contours[c["id"]])
            for c, r in zip(clips, rows)
        ]
        tasks = [(tmp, jobs[k : k + 16]) for k in range(0, len(jobs), 16)]
        for k, (s, bad) in enumerate(pool.map(_extract, tasks)):
            stats += s
            failed.update(bad)
            if k % 200 == 0:
                done = min((k + 1) * 16, len(jobs))
                print(f"{done}/{len(jobs)} clips ({time.time() - t0:.0f}s)", flush=True)

    # A clip that failed leaves unused zeros in the arrays; nothing points to them.
    rows = [r for r in rows if r["id"] not in failed]
    print(f"{len(failed)} clips failed during the feature extraction")
    mean = stats[1] / np.maximum(stats[0], 1)
    std = np.sqrt(np.maximum(stats[2] / np.maximum(stats[0], 1) - mean**2, 1e-8))
    feats = np.load(tmp / "feats.npy", mmap_mode="r+")
    for k in range(0, len(feats), 1 << 20):
        energy = feats[k : k + (1 << 20), ENERGY]
        feats[k : k + (1 << 20), ENERGY] = (energy - mean[ENERGY]) / std[ENERGY]
    feats.flush()
    del feats, energy  # an open memory map would block the renaming on Windows

    meta = {
        "format": 1, "sample_rate": FS, "hop": HOP_80HZ, "voices": voices,
        "energy_norm": {"mean": float(mean[ENERGY]), "std": float(std[ENERGY])},
        "mcep_mean": mean[:N_MCEP].tolist(), "mcep_std": std[:N_MCEP].tolist(),
        "lf0_mean": float(mean[LF0]), "lf0_std": float(std[LF0]),  # voiced frames only
        "n_clips": len(rows), "n_frames": frame_off,
        "hours": round(frame_off * HOP_80HZ / FS / 3600, 3),
    }
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    with (tmp / "clips.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    swap_dir(tmp, out)
    print(f"{out}: {len(rows)} clips, {meta['hours']} h in {time.time() - t0:.0f}s")
    return meta


def main(argv: list[str] | None = None) -> None:
    from data.vi import f0
    from data.vi.align import load_vocab

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--meta", type=Path, required=True, help="metadata.jsonl of the clips")
    ap.add_argument("--durations", type=Path, help="default: durations.jsonl next to the metadata")
    ap.add_argument("--f0", type=Path, help="default: f0.npz next to the metadata")
    ap.add_argument("--qc", type=Path, help="qc.jsonl; keeps only the clips marked ok")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, help="vocab.json (default: the released English one)")
    ap.add_argument("--voices", type=Path, default=Path(__file__).with_name("voices.json"),
                    help="voices file, its order gives the speaker ids")
    # Of 4,000 clips that passed QC, 8 had a syllable that was hardly spoken; 5 of them were in the
    # lowest 1 %. Recognizers do not report these, they fill such words in.
    ap.add_argument("--drop-worst", type=float, default=0.01, metavar="SHARE",
                    help="drop this share of the train clips with the lowest align_score")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    aligned = {
        r["id"]: r for r in read_jsonl(args.durations or args.meta.with_name("durations.jsonl"))
    }
    qc = {r["id"]: r for r in read_jsonl(args.qc)} if args.qc else None
    voices = [v["name"] for v in json.loads(args.voices.read_text(encoding="utf-8"))]
    f0_file = args.f0 or args.meta.with_name("f0.npz")
    if not f0_file.exists() or f0_file.stat().st_mtime < args.meta.stat().st_mtime:
        f0.main(["--meta", str(args.meta), "--out", str(f0_file)])
    contours = dict(np.load(f0_file))
    clips = select_clips(read_jsonl(args.meta), aligned, contours, qc, args.drop_worst)
    build(clips, contours, load_vocab(args.vocab), voices, args.meta.parent, args.out, args.workers)


if __name__ == "__main__":
    main()
