"""Pack a model for JavaScript: python js/tools/build_model.py CHECKPOINT.pt

From the weights and the folder of the Python package with the voices it makes the files that
src/engine.js reads, next to it:

    model.bin           weights, sizes, and the meaning of some tokens
    voices.bin          the vectors of all voices and their moods
    sounds-<voice>.bin  recordings of laughter, sighs and breaths, 4 bits per sample

Each has "TTSW", the length of a JSON header, the header, and the numbers of its ``tensors`` one after the
other; the sounds are compressed with gzip, for the others that would save only 4%. A tensor is stored as "f32", "f16", as "i12" or "i8"
(a scale in 16 bits for every row, then the rows in 12 or 8 bits), or as "adpcm". Large tables that
vocoder.py computes are left out: the engine computes them too.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from collections.abc import Iterable
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from vivut.engine.style import REFERENCE  # noqa: E402

ASSETS, OUT_DIR = ROOT / "src/vivut/assets", ROOT / "js/src"
CREAK_FRAMES = 32  # of the table that the exported graph keeps
HOP_80HZ = 300  # samples from one frame to the next

Tensor = tuple[str, np.ndarray, str]  # name, numbers, how they are stored


def pack(header: dict, tensors: Iterable[Tensor]) -> bytes:
    """One file: every tensor begins at a multiple of 4 bytes."""
    entries, parts = [], []
    for name, x, kind in tensors:
        entries.append([name, kind.partition(":")[0], list(x.shape)])
        data = _encode(np.asarray(x), kind)
        parts.append(data + bytes(-len(data) % 4))
    head = json.dumps({**header, "tensors": entries}, ensure_ascii=False, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 4)
    return b"TTSW" + np.uint32(len(head)).tobytes() + head + b"".join(parts)


def _encode(x: np.ndarray, kind: str) -> bytes:
    if kind in ("f16", "f32"):
        return x.astype({"f16": "<f2", "f32": "<f4"}[kind]).tobytes()
    if kind == "adpcm":
        return adpcm(x)
    kind, _, parts = kind.partition(":")  # "i8:8": steps of an eighth of what is usual in a row, which can be compressed better
    most, rows = {"i8": 127, "i12": 2047}[kind], x.reshape(len(x), -1)
    scale = np.abs(rows).max(axis=1) / most
    if parts:
        scale = np.maximum(scale, np.sqrt(np.square(rows).mean(axis=1)) / float(parts))
    scale = scale.astype("<f2")
    scale[scale == 0] = 1
    steps = np.clip(np.round(rows / scale.astype(np.float64)[:, None]), -most, most).astype(np.int32)
    if kind == "i8":
        return scale.tobytes() + steps.astype(np.int8).tobytes()
    a, b = np.resize(np.append(steps, 0) & 0xFFF, (steps.size + 1) // 2 * 2).reshape(-1, 2).T
    return scale.tobytes() + np.stack([a & 0xFF, a >> 8 | (b & 0xF) << 4, b >> 4], axis=1).astype(np.uint8).tobytes()


_INDEX_STEP = (-1, -1, -1, -1, 2, 4, 6, 8)
_STEPS = [7]
while _STEPS[-1] < 32767:  # the 89 steps of IMA ADPCM
    _STEPS.append(min(_STEPS[-1] + max(_STEPS[-1] // 10, 1), 32767))


def adpcm(samples: np.ndarray) -> bytes:
    """int16 samples in 4 bits each: differences in steps that follow the loudness (IMA ADPCM)."""
    codes, value, index = [], 0, 0
    for sample in samples.tolist():
        step, rest = _STEPS[index], sample - value
        code = min(abs(rest) * 4 // step, 7)
        change = (2 * code + 1) * step >> 3
        value = max(-32768, min(32767, value - change if rest < 0 else value + change))
        index = max(0, min(len(_STEPS) - 1, index + _INDEX_STEP[code]))
        codes.append(code | (8 if rest < 0 else 0))
    codes += [0] * (len(codes) % 2)
    pairs = np.array(codes, np.uint8).reshape(-1, 2)
    return (pairs[:, 0] | pairs[:, 1] << 4).tobytes()


def noise_stream(table_re: np.ndarray, table_im: np.ndarray, window: np.ndarray) -> np.ndarray:
    """The noise that the spectra of its windowed frames were made of (``_set_noise_stream``)."""
    frames = np.fft.irfft(table_re.astype(np.float64) + 1j * table_im, axis=1) * window
    stream = np.zeros(len(frames) * HOP_80HZ)
    for i, frame in enumerate(frames):  # the squares of overlapping windows add up to 1
        np.add.at(stream, (i * HOP_80HZ + np.arange(len(frame))) % len(stream), frame)
    return stream.astype(np.float32)


def model_tensors(release: dict, weights: str = "mixed") -> list[Tensor]:
    """The weights. The scales of the predictor become part of its last layer.

    Matrices are stored in ``weights``. "mixed" is 12 bits for the predictor and 8 for the vocoder: only
    the vocoder does not care about 8 bits, with them the predictor would change 2.5% of the durations by
    a frame and the pitch by 5 cents.
    """
    from training.models.vocoder import ViVutVocoder

    pred = {k: v.float().numpy() for k, v in release["pred_state_dict"].items()}
    voc = {k: v.float().numpy() for k, v in release["vocoder_state_dict"].items()}
    n = len(pred["mcep_mean"])
    scale, mean = np.ones(len(pred["out_head.bias"])), np.zeros(len(pred["out_head.bias"]))
    scale[0], mean[0] = pred.pop("lf0_std"), pred.pop("lf0_mean")
    scale[2 : 2 + n], mean[2 : 2 + n] = pred.pop("mcep_std"), pred.pop("mcep_mean")
    pred["out_head.weight"] = pred["out_head.weight"] * scale[:, None]
    pred["out_head.bias"] = pred["out_head.bias"] * scale
    pred.pop("voice_table")

    for name, table in ViVutVocoder(release["vocoder_config"]).state_dict().items():
        # The noise bands of the first release are not those of today's code, so they are stored.
        if name in ("w_sqrt", "win_n", "phi_fused") and np.abs(voc[name] - table.numpy()).max() > 1e-4:
            raise ValueError(f"The checkpoint has another {name} than the engine computes.")
    window = voc.pop("w_sqrt").astype(np.float64)
    noise = noise_stream(voc.pop("noise_re"), voc.pop("noise_im"), window)
    creak = noise_stream(voc.pop("creak_re")[:CREAK_FRAMES], voc.pop("creak_im")[:CREAK_FRAMES], window)
    for name in ("win_n", "phi_fused"):
        voc.pop(name)
    voc["bap_mat"] = voc["bap_mat"].T
    voc["stem.0.weight"] = voc["stem.0.weight"].transpose(0, 2, 1)  # the inputs in the order of time
    out = []
    for part, state in (("pred", pred), ("voc", voc)):
        kind = {"mixed": "i12" if part == "pred" else "i8"}.get(weights, weights)
        for name, x in state.items():
            x = x.reshape([d for d in x.shape if d != 1] or [1])
            matrix = x.ndim == 2 and x.shape[1] >= 16 or name == "stem.0.weight"
            out.append((f"{part}.{name}", x, kind if matrix or kind == "f32" else "f16"))
    # The mean of log F0 is not small: a rounding error in it would add up in the phase of the voice.
    return [*out, ("pred.out_mean", mean, "f32"), ("noise", noise[None], kind), ("creak", creak[None], kind)]


def build_model(checkpoint: Path, weights: str = "mixed") -> bytes:
    import torch

    from training.export_onnx import load_release
    from vivut.text.textnorm_vi import TONE_IDS
    from training.models.vocoder import COLOUR_DB, COLOUR_LEVEL, COLOUR_MAX_DB

    release = load_release(checkpoint)
    if not (release["vocoder_config"].get("f0_glide") and release["vocoder_config"].get("noise_stream")):
        raise ValueError(f"{checkpoint}: the engine only knows vocoders with f0_glide and noise_stream.")
    header = {
        "predictor": release["predictor_config"],
        "vocoder": release["vocoder_config"],
        "tones": sorted(TONE_IDS),  # the speed does not change how long they last
        "colour": {"db": COLOUR_DB, "level": COLOUR_LEVEL, "most": COLOUR_MAX_DB},
    }
    with torch.no_grad():
        return pack(header, model_tensors(release, weights))


def _sounds(folder: Path) -> dict[str, dict[str, np.ndarray]]:
    """The recordings of every voice, by their names."""
    path, out = folder / "sounds.npz", {}
    if path.exists():
        with np.load(path) as f:
            for name in f.files:
                voice, take = name.split("/")
                out.setdefault(voice, {})[take] = f[name]
    return out


def build_voices(folder: Path, kind: str = "f16") -> bytes:
    """All voices and moods, and which sounds there are of them."""
    index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    names = sorted(index, key=lambda name: index[name]["id"])
    vectors = np.stack([np.fromfile(folder / f"{name}.bin", np.float32) for name in names])
    colours = np.array([index[name].get("colour", [0.0] * 6) for name in names], np.float32)
    voices: dict[str, dict] = {}
    for row, name in enumerate(names):
        voice, _, mood = name.partition("-")
        entry = voices.setdefault(voice, {"moods": {}})
        if not mood:
            entry["row"] = row
            entry["about"] = {k: index[name][k] for k in ("name", "gender", "region") if k in index[name]}
        elif mood == REFERENCE:
            entry["reference"] = row
        else:
            entry["moods"][mood] = row
    for voice, takes in _sounds(folder).items():
        kinds = [re.sub(r"_\d+$", "", take) for take in takes if takes[take].ndim]
        slight_and_strong = ["cuoi_nhe", "cuoi_to"] * (kinds.count("cuoi") > 3)  # as in style.py
        voices[voice]["sounds"] = [*dict.fromkeys(kinds), *slight_and_strong]
    return pack({"voices": voices}, [("vectors", vectors, kind), ("colours", colours, "f32")])


def build_sounds(folder: Path) -> dict[str, bytes]:
    """The recordings of every voice that has some, by its public name."""
    return {re.sub("^v[fm]_", "", voice).replace("_", "-"): pack({"level": round(float(takes.get("level", 0.0)), 6)},
                        [(name, x, "adpcm") for name, x in takes.items() if x.ndim])
            for voice, takes in _sounds(folder).items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path, help="the weights, as training/export_onnx.py writes them")
    parser.add_argument("--assets", type=Path, default=ASSETS, help="the folder with vocab.json and voices/")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--weights", choices=("mixed", "i8", "i12", "f16", "f32"), default="mixed", help="how matrices are stored")
    args = parser.parse_args()
    files = {"model.bin": build_model(args.checkpoint, args.weights),
             "voices.bin": build_voices(args.assets / "voices", "f32" if args.weights == "f32" else "f16")}
    files |= {f"sounds-{voice}.bin": data for voice, data in build_sounds(args.assets / "voices").items()}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        packed = gzip.compress(data, 9, mtime=0) if name.startswith("sounds") else data
        (args.out / name).write_bytes(packed)
        print(f"{args.out / name}: {len(packed):,} bytes")


if __name__ == "__main__":
    main()
