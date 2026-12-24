"""Writes test/fixtures/small: a random model of unusual sizes and what PyTorch makes of it, so that
test/engine.test.js can check the engine without the real one: python js/tools/make_fixture.py"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(ROOT), str(ROOT / "src")]

from build_model import build_model, pack  # noqa: E402

from training.export_onnx import StreamingViVutTTS  # noqa: E402
from training.models import ViVutPredictor, ViVutVocoder  # noqa: E402

OUT = ROOT / "js/test/fixtures/small"


def main() -> None:
    torch.manual_seed(1)
    voices = 3
    pred = ViVutPredictor({
        "num_speakers": voices, "voice_dim": 68, "film_hidden": 12, "n_latent": 7,
        "enc_dim": 40, "enc_heads": 2, "enc_loops": 3, "enc_window": 13, "enc_lookahead": 3, "enc_sinks": 1,
        "dec_dim": 72, "dec_heads": 3, "dec_loops": 5, "dec_window": 30, "dec_lookahead": 6, "dec_sinks": 3,
    }).eval()
    voc = ViVutVocoder({"dim": 36, "mid_dim": 60, "head_mid": 20, "spk_dim": 28, "film_hidden": 9, "latent_dim": 7,
                        "f0_glide": True, "noise_stream": True}).eval()
    with torch.no_grad():
        pred.dur_head[2].bias.fill_(1.5)  # about 4 frames per token
        pred.mcep_std.fill_(0.25)  # powers of 2: they become part of weights in 16 bits
        pred.lf0_std.fill_(0.25)
        pred.mcep_mean[0] = -3.0
        pred.lf0_mean.fill_(5.1)
        for x in (*pred.parameters(), *voc.parameters()):  # so that nothing is lost when they are stored in 16 bits
            x.copy_(x.half().float())
    OUT.mkdir(parents=True, exist_ok=True)
    release = {"pred_state_dict": pred.state_dict(), "vocoder_state_dict": voc.state_dict(), "lang": "vi",
               "predictor_config": pred.config(), "vocoder_config": voc.config(), "voices": ["vf_a", "vm_b", "vf_a-vui"]}
    torch.save(release, OUT / "small.pt")
    (OUT / "model.bin").write_bytes(gzip.compress(build_model(OUT / "small.pt", "f16"), 9, mtime=0))
    (OUT / "small.pt").unlink()

    graph, rng, cases = StreamingViVutTTS(pred, voc).eval(), np.random.default_rng(2), []
    colours = np.zeros((voices, 6), np.float32)
    colours[2] = [0.2, -0.3, 0.1, 0.0, 0.1, 0.3]

    def step(ids: list[int], voice: int, commit: int, states: tuple, speed: float) -> tuple[np.ndarray, tuple]:
        with torch.no_grad():
            audio, *states = graph(torch.tensor([ids]), pred.voice_table_[voice : voice + 1], torch.tensor([commit]), *states,
                                   torch.tensor([speed]), torch.from_numpy(colours[voice : voice + 1]))
        return audio[0].numpy(), states

    pred.voice_table_ = release["pred_state_dict"]["voice_table"].float()  # the graph has none
    for name, voice, speed, n in (("plain", 0, 1.0, 30), ("slow", 1, 0.8, 8), ("fast in a mood", 2, 1.25, 20), ("nothing", 1, 1.0, 0)):
        ids = [0, *rng.integers(1, 178, n).tolist(), 0]
        audio, _ = step(ids, voice, len(ids), graph.init_states(1), speed)
        cases.append({"name": name, "voice": voice, "speed": speed, "parts": [{"ids": ids, "start": 0, "stop": len(ids)}], "audio": audio})
    # A sentence in two parts: the second has context before it, and goes on with the sound of the first.
    ids = [0, *rng.integers(1, 178, 60).tolist(), 0]
    first, states = step(ids[:55], 1, 14, graph.init_states(1), 1.0)
    second = [0, *ids[4:]]
    _, context = step(second, 1, 11, graph.init_states(1), 1.0)
    rest, _ = step(second[11:], 1, 9, (*context[:4], *states[4:]), 1.0)
    cases.append({"name": "in parts", "voice": 1, "speed": 1.0, "audio": np.concatenate([first, rest]),
                  "parts": [{"ids": ids[:55], "start": 0, "stop": 14}, {"ids": second, "start": 11, "stop": 20}]})

    audio = [np.round(32767 * c.pop("audio")).astype(np.int16) for c in cases]
    header = {"cases": cases, "vectors": pred.voice_table_.tolist(), "colours": colours.tolist()}
    tensors = [(c["name"], a.astype(np.float32) / 32767, "f16") for c, a in zip(cases, audio)]
    (OUT / "expected.bin").write_bytes(gzip.compress(pack(header, tensors), 9, mtime=0))
    for file in sorted(OUT.iterdir()):
        print(f"{file.relative_to(ROOT)}: {file.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
