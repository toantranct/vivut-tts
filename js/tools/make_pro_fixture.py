"""Writes test/fixtures/pro: a small random model of ViVút Pro and what PyTorch makes of it, so that test/pro.test.js can check the
engine without the real one: python js/tools/make_pro_fixture.py LAB

LAB is the folder with the code that the networks are trained with. It has them in a readable form.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT, LAB = Path(__file__).resolve().parents[2], Path(sys.argv[1]).resolve()
sys.path[:0] = [str(Path(__file__).parent), str(ROOT), str(ROOT / "src"), str(LAB / "src")]

from build_model import _encode, pack  # noqa: E402
from build_pro_model import ENGLISH, VOICES, build_pro_model, build_sounds, kind_of, kinds, public  # noqa: E402

from chotu_tts.inference.reader import pitch_features  # noqa: E402
from chotu_tts.models.reader import POINTS, Reader, noise_size  # noqa: E402
from chotu_tts.models.v03 import ChotuV03Predictor, ChotuV03Vocoder  # noqa: E402

OUT = ROOT / "js/test/fixtures/pro"
KNOBS = ["pace", "lively", "height", "rest"]
MOODS = {"vui": {"pace": 0.1, "lively": 0.3, "height": 4.0, "rest": -0.2, "colour": [0.1, -0.2, 0.1, 0.0, 0.1, 0.2]},
         "buon": {"pace": -0.5, "lively": -0.1, "height": -1.0, "rest": 0.3, "colour": [0.0, 0.2, 0.1, 0.0, 0.0, -0.1]}}
DRAW = {"length_temperature": 0.9, "pitch_temperature": 0.7, "top": 0.97, "least": 0.05, "cut": 2.5, "low": -14.0, "high": 14.0}


def packed(x: np.ndarray, kind: str) -> np.ndarray:
    """The numbers that JavaScript finds in the file."""
    kind, data, rows = kind.partition(":")[0], _encode(x, kind), len(x)
    if kind == "f16":
        return np.frombuffer(data, "<f2").reshape(x.shape).astype(np.float32)
    scale, rest = np.frombuffer(data, "<f2", rows).astype(np.float64), np.frombuffer(data, np.uint8, offset=2 * rows).astype(np.int32)
    if kind == "i8":
        steps = rest.astype(np.uint8).view(np.int8)
    else:
        a, b, c = rest.reshape(-1, 3).T
        steps = np.stack([a | (b & 15) << 8, b >> 4 | c << 4], 1).ravel()[: x.size]
        steps = np.where(steps > 2047, steps - 4096, steps)
    return (steps.reshape(rows, -1) * scale[:, None]).astype(np.float32)


def random_reader() -> Reader:
    net = Reader({"d": 48, "h": 3, "enc": 2, "dec": 2, "voices": 5, "mix": 5, "head": 28, "buckets": 61, "wdim": 24, "knobs": len(KNOBS)}).eval()
    with torch.no_grad():
        for name, x in net.named_parameters():
            x.normal_(0, 0.05 if name == "words.weight" else 0.6 / x.shape[-1] ** 0.5 if x.dim() > 1 else 0.1)
        net.hd[2].bias.copy_(-0.25 * torch.arange(128.0))  # short lengths
        net.hd[2].bias[0] = 2.0  # and few pauses
        net.hf[4].bias[2 * net.cfg["mix"] :] = -1.0
    return net


def random_mouth(voices: int) -> tuple[ChotuV03Predictor, ChotuV03Vocoder, torch.Tensor]:
    pred = ChotuV03Predictor({
        "vocab_size": 2 * ENGLISH, "num_speakers": voices, "voice_dim": 68, "film_hidden": 12, "n_latent": 7,
        "enc_dim": 40, "enc_heads": 2, "enc_loops": 2, "enc_window": 13, "enc_lookahead": 2, "enc_sinks": 1,
        "dec_dim": 72, "dec_heads": 3, "dec_loops": 2, "dec_window": 30, "dec_lookahead": 3, "dec_sinks": 3,
    }).eval()
    voc = ChotuV03Vocoder({"dim": 36, "mid_dim": 60, "head_mid": 20, "spk_dim": 28, "film_hidden": 9, "latent_dim": 7, "f0_glide": True, "noise_stream": True}).eval()
    with torch.no_grad():
        pred.mcep_std.fill_(0.25)
        pred.lf0_std.fill_(0.25)
        pred.mcep_mean[0] = -3.0
        pred.lf0_mean.fill_(5.1)
        f0_in = 0.1 * torch.randn(72, 3)
    return pred, voc, f0_in


def speak(pred, voc, f0_in, ids: np.ndarray, lengths: np.ndarray, semitones: np.ndarray, voice: torch.Tensor) -> np.ndarray:
    """The sound of a whole sentence."""
    first, second = pred.split_voice(voice, pred.enc_dim)
    rows, _ = pred.encode_phonemes_voice(torch.from_numpy(ids)[None], first)
    x = pred._decoder_hidden(*pred.build_expansion_single(rows, torch.from_numpy(lengths)), second)
    x = x + F.linear(torch.from_numpy(pitch_features(semitones)), f0_in)
    return voc(*pred._split_outputs(pred.out_head(pred.decoder(x, film=pred._film_from_voice(second)))), second)[0].numpy()


@torch.no_grad()
def main() -> None:
    torch.manual_seed(1)
    OUT.mkdir(parents=True, exist_ok=True)
    names = ["somebody", *VOICES]  # the tools have to find the voices by their names
    reader, (pred, voc, f0_in) = random_reader(), random_mouth(len(names))
    for x in (*pred.parameters(), *voc.parameters(), f0_in):  # so that nothing is lost when they are stored in 16 bits
        x.copy_(x.half().float())
    for name, x in reader.named_parameters():
        x.copy_(torch.from_numpy(packed(x.numpy(), kind_of(name, x.numpy()))))
    effect = [[round(0.05 + 0.01 * (v + k), 4) for k in range(len(KNOBS))] for v in range(len(names))]
    first = {"cfg": reader.cfg, "state": reader.state_dict(), "voices": names, "knobs": KNOBS, "step": 1}
    second = {"pred_state_dict": {**pred.state_dict(), "f0_in.weight": f0_in}, "vocoder_state_dict": voc.state_dict(), "voices": names,
              "predictor_config": pred.config(), "vocoder_config": voc.config()}
    rng = np.random.default_rng(2)
    takes = {f"{kind}_{i}": np.round(6000 * rng.standard_normal(1200 + 300 * i)).clip(-32768, 32767).astype(np.int16)
             for kind, n in (("cuoi", 4), ("tho_dai", 2), ("hang_giong", 1), ("hit_tho", 1)) for i in range(n)}
    takes["level"] = np.float32(0.05)
    files = {OUT / "reader.pt": first, OUT / "mouth.pt": second}
    for path, content in files.items():
        torch.save(content, path)
    for path, content in ((OUT / "reader.json", {"voices": names, "step": 1, "knob_effect": effect}), (OUT / "moods.json", MOODS)):
        path.write_text(json.dumps(content), encoding="utf-8")
    model = build_pro_model(OUT / "reader.pt", OUT / "mouth.pt", OUT, {voice: kinds(takes) for voice in VOICES}, "f16")
    for name in ("reader.pt", "mouth.pt", "reader.json", "moods.json"):
        (OUT / name).unlink()
    (OUT / "model.bin").write_bytes(gzip.compress(model, 9, mtime=0))
    for about, _ in VOICES.values():
        (OUT / f"sounds-{public(about['name'])}.bin").write_bytes(gzip.compress(build_sounds(takes), 9, mtime=0))

    with torch.no_grad():
        reader.words.weight[0] = 0  # that of no word
    # Readings of random units, and the sound of random tokens with random lengths and a random melody.
    cases, tensors = [], []
    for n, (voice, size, knobs) in enumerate((("baotrang", 40, [0, 0, 0, 0]), ("giahuy", 23, [1.5, 0, -2, 0]), ("kimoanh", 1, [0, -1, 0, 3]))):
        kind = rng.integers(0, 3, size)
        units = {"tok": rng.integers(0, 134, size), "tone": rng.integers(0, 9, size), "role": rng.integers(0, 6, size), "start": rng.integers(0, 2, size),
                 "words": np.repeat(rng.integers(0, 61, (size, 1)), 2, 1)}
        noise = np.random.default_rng([n, 2**40]).random((size, noise_size(reader.cfg["mix"])), np.float32)
        asked = torch.tensor([*knobs, *(float(k != 0) for k in knobs)])
        rows = reader.encode({k: torch.from_numpy(v) for k, v in units.items()}, names.index(voice), asked)
        lengths, pitch, points = reader.draw(rows, torch.from_numpy(kind), torch.from_numpy(noise), **DRAW)
        ids, lasts = rng.integers(0, 2 * ENGLISH, 18), rng.integers(1, 9, 18)
        semitones = np.cumsum(rng.normal(0, 1, lasts.sum())).clip(-12, 12)
        sound = speak(pred, voc, f0_in, ids, lasts, semitones, second["pred_state_dict"]["voice_table"][names.index(voice)][None].float())
        cases.append({"voice": public(VOICES[voice][0]["name"]), "seed": [n, 2**40], "knobs": knobs, "kind": kind.tolist(), **{k: v.tolist() for k, v in units.items()},
                      "lengths": lengths.tolist(), "points": points.tolist(), "ids": ids.tolist(), "lasts": lasts.tolist()})
        tensors += [(f"pitch{n}", pitch.numpy(), "f32"), (f"semitones{n}", semitones[None].astype(np.float32), "f32"), (f"sound{n}", sound[None], "f16")]
    luck = {json.dumps(seed): np.random.default_rng(seed).random(7, np.float32).tolist() for seed in ([0, 0], [1, 2], [2**32 - 1, 5], [2**32, 0], [2**53 - 1, 70000], [12345678901, 3])}
    header = {"cases": cases, "luck": [[json.loads(seed), numbers] for seed, numbers in luck.items()], "points": POINTS}
    (OUT / "expected.bin").write_bytes(gzip.compress(pack(header, tensors), 9, mtime=0))
    for file in sorted(OUT.iterdir()):
        print(f"{file.relative_to(ROOT)}: {file.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
