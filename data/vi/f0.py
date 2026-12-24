"""F0 and voicing for Vietnamese: FCPE finds the contour, WORLD StoneMask sharpens it.

Tones are carried by F0, and ngã and nặng are often creaky, so a tracker must neither jump an
octave nor lose low irregular voicing. The neural tracker FCPE (MIT licence) does neither; the
autocorrelation in ``data.features`` jumps in every third nặng, WORLD's DIO loses creaky frames,
and Harvest keeps them but jumps more often and needs hours for this corpus.

1. ``python -m data.vi.f0 --meta runs/vi/audio/metadata.jsonl`` runs FCPE once over all clips
   (GPU, minutes) and stores a coarse contour, limited to the range of each voice.
2. ``refine_f0`` (CPU, called by build_pack) sharpens it and drops the frames that are too quiet.

Voicing is the confidence of FCPE: at the same rate of false alarms in voiceless sounds, the
periodicity of the waveform loses three times as many creaky frames.

FCPE is only needed for step 1: pip install --no-deps torchfcpe local-attention
hyper-connections einops
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from data.features import FS, HOP_80HZ, n_frames_80hz

WIDE_RANGE = (45.0, 600.0)
FRAME_S = HOP_80HZ / FS
MIN_CONFIDENCE = 0.05
MAX_DROP_DB = 30.0  # below the loud part of the clip


# -- coarse contour (FCPE) -------------------------------------------------------------------
class Tracker:
    def __init__(self, device: str):
        from torchfcpe import spawn_bundled_infer_model

        self.device = device
        self.fcpe = spawn_bundled_infer_model(device=device)
        self.cents = self.fcpe.model.cent_table  # 360 pitch classes, 1200 * log2(Hz / 10)

    def __call__(self, wavs: list[np.ndarray], low, high) -> list[np.ndarray]:
        """F0 in Hz at sample 300 * t + 150 of every clip, 0 where FCPE hears no pitch. It is searched from ``low``
        to ``high``, a number or one for every clip."""
        import torch

        x = torch.zeros(len(wavs), max(map(len, wavs)) + FS // 20, 1)
        for i, w in enumerate(wavs):
            x[i, : len(w), 0] = torch.from_numpy(w)
        with torch.no_grad():
            act = self.fcpe.model(self.fcpe.wav2mel(x.to(self.device), FS))  # [B, T, 360], 100 Hz
            hz = 10.0 * 2.0 ** (self.cents / 1200.0)
            low, high = (torch.as_tensor(x, dtype=hz.dtype, device=hz.device).reshape(-1, 1, 1) for x in (low, high))
            act = act * ((hz >= low) & (hz <= high))
            top, at = act.max(-1, keepdim=True)
            near = (at + torch.arange(-4, 5, device=at.device)).clamp(0, len(hz) - 1)
            weight = act.gather(-1, near)
            cents = (weight * self.cents[near]).sum(-1) / weight.sum(-1).clamp_min(1e-9)
            log_hz, conf = (cents / 1200.0).cpu().numpy(), top[..., 0].cpu().numpy()
        out = []
        for w, lf, c in zip(wavs, log_hz, conf):
            t = (np.arange(n_frames_80hz(len(w))) + 0.5) * FRAME_S * 100.0
            grid = np.arange(len(lf))
            heard = np.interp(t, grid, c)
            f0 = 10.0 * 2.0 ** (np.interp(t, grid, lf * c) / np.maximum(heard, 1e-9))
            f0[heard <= MIN_CONFIDENCE] = 0.0
            out.append(f0.astype(np.float32))
        return out


def voice_range(f0: np.ndarray) -> tuple[float, float]:
    """Search range for one voice from the contours of a first, wide pass."""
    low, high = np.percentile(f0[f0 > 0], [25, 75])
    return max(WIDE_RANGE[0], 0.4 * low), min(WIDE_RANGE[1], 2.0 * high)


# -- refinement and voicing ------------------------------------------------------------------
def level_db(wav: np.ndarray, n: int, size: int = 480) -> np.ndarray:
    x = np.pad(np.asarray(wav, dtype=np.float64), ((size - HOP_80HZ) // 2, size + HOP_80HZ))
    frames = np.lib.stride_tricks.sliding_window_view(x, size)[::HOP_80HZ][:n]
    return 10.0 * np.log10((frames * frames).mean(1) + 1e-10)


def refine_f0(wav: np.ndarray, coarse: np.ndarray) -> np.ndarray:
    """F0 in Hz per 80 Hz frame, 0 where unvoiced."""
    import pyworld

    on = np.flatnonzero(coarse > 0)
    if len(on) == 0:
        return np.zeros(len(coarse))
    guess = np.exp(np.interp(np.arange(len(coarse)), on, np.log(coarse[on])))
    x = np.pad(np.asarray(wav, dtype=np.float64), (HOP_80HZ // 2, HOP_80HZ))  # frame t: 300 (t + 1)
    f0 = pyworld.stonemask(x, guess, (np.arange(len(coarse)) + 1) * FRAME_S, FS)
    # StoneMask gives up or runs away where the voice is irregular: keep the guess there.
    ok = (f0 > 0) & (np.abs(np.log2(np.maximum(f0, 1.0) / guess)) < 0.25)
    db = level_db(wav, len(f0))
    voiced = (coarse > 0) & (db > np.percentile(db, 90) - MAX_DROP_DB)
    votes = np.convolve(np.pad(voiced, 1, mode="edge"), np.ones(3), mode="valid")
    return np.where(votes >= 2, np.where(ok, f0, guess), 0.0)  # the vote removes single flips


# -- step 1 as a command ---------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    import soundfile as sf
    import torch

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--meta", type=Path, required=True, help="metadata.jsonl of the clips")
    ap.add_argument("--out", type=Path, help="default: f0.npz next to the metadata")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--update", action="store_true",
                    help="keep the contours that the output already has, for clips that never change")
    args = ap.parse_args(argv)
    t0 = time.time()
    path = args.out or args.meta.with_name("f0.npz")
    out: dict[str, np.ndarray] = dict(np.load(path)) if args.update and path.exists() else {}
    rows = [json.loads(x) for x in args.meta.read_text(encoding="utf-8").splitlines() if x]
    rows = [r for r in rows if r["id"] not in out]
    if args.update and not rows:
        print(f"{path} has all {len(out)} clips")
        return
    rows.sort(key=lambda r: r["duration_s"])
    track = Tracker(args.device)

    def read(part: list[dict]) -> list[tuple[str, np.ndarray]]:
        out = []
        for r in part:
            try:
                wav, _ = sf.read(args.meta.parent / r["audio_path"], dtype="float32")
                out.append((r["id"], wav))
            except (OSError, RuntimeError) as e:
                print(f"skipped {r['id']}: {e}")
        return out

    ranges = {}
    for voice in sorted({r["voice"] for r in rows}):
        own = [r for r in rows if r["voice"] == voice]
        some = [wav for _, wav in read(own[:: max(1, len(own) // 64)][:64])]
        ranges[voice] = voice_range(np.concatenate(track(some, *WIDE_RANGE)))
        print(f"{voice}: {ranges[voice][0]:.0f}-{ranges[voice][1]:.0f} Hz")

    parts = [
        own[k : k + args.batch_size]
        for own in ([r for r in rows if r["voice"] == v] for v in ranges)
        for k in range(0, len(own), args.batch_size)
    ]
    with ThreadPoolExecutor(4) as pool:
        for k in range(0, len(parts), 16):  # a few batches ahead, not the whole corpus
            for part, clips in zip(parts[k : k + 16], pool.map(read, parts[k : k + 16])):
                if clips:
                    ids, wavs = zip(*clips)
                    out.update(zip(ids, track(wavs, *ranges[part[0]["voice"]])))
    part = path.with_name(path.name + ".part")  # a file with the final name is always complete
    with part.open("wb") as f:
        np.savez(f, **out)
    os.replace(part, path)
    print(f"wrote {path}: {len(out)} clips in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
