"""Pack ViVút Pro for JavaScript: python js/tools/build_pro_model.py READER.pt MOUTH.pt EXPORT_DIR --sounds sounds.npz

It writes these files to js/src/pro, which look like those of build_model.py, for js/src/pro/engine.js:

    model.bin           reader.*: the network that decides how long every sound lasts and where the pitch goes
                        pred.*, voc.*, noise, creak: the network that makes the sound. It is that of the light edition, which
                        is also told a pitch (pred.f0_in) and has tokens of its own for English words
                        vectors: what the second network needs of every voice; the first has rows for them in its tables
    sounds-<voice>.bin  recordings of laughter, sighs and breaths

They are compressed with gzip, because the server that has them sends them as they are. All sizes come from the checkpoints,
and both have to know the voices in VOICES; others that they know are left out. EXPORT_DIR is what the training writes for
ONNX, as for scripts/pack_pro.py. Two of its files are used: moods.json tells what a mood changes, for all voices alike, in natural
units: pace, lively and rest are logarithms (of the speed, of how far the pitch moves, of the length of the pauses), height is
in semitones, and colour makes the sound brighter or darker. "knob_effect" in reader.json is what one step of every knob of
the reader really changes, in the same units.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(ROOT), str(ROOT / "src")]

from build_model import Tensor, model_tensors, pack  # noqa: E402

from vivut.text.textnorm_vi import TONE_IDS, VI_TOKEN_IDS  # noqa: E402

VOCAB, OUT = ROOT / "src/vivut/assets/vocab.json", ROOT / "js/src/pro"
VOICES = {  # in the checkpoints, and for people; the last is who laughs in the light edition like this one
    "baotrang": ({"name": "Bảo Trang", "gender": "female", "region": "north"}, "vf_mai_anh"),
    "tiendat": ({"name": "Tiến Đạt", "gender": "male", "region": "north"}, "vm_duc_tri"),
    "kimoanh": ({"name": "Kim Oanh", "gender": "female", "region": "south"}, "vf_kim_thanh"),
    "giahuy": ({"name": "Gia Huy", "gender": "male", "region": "south"}, "vm_adam"),
}
ENGLISH = 179  # is added to the tokens of words without a tone if the second network has so many more of them
VOICELESS = ("t̪", "t", "k", "ʧ", "f", "s", "x", "h", "p", "-t", "-k", "-p", "-c", "ʃ", "θ")
# How the reader draws: how far the lengths and the pitch may be from the likeliest ones, and what is too rare to be drawn.
DRAW = {"length": 0.9, "pitch": 0.7, "top": 0.97, "least": 0.05, "cut": 2.5, "low": -14.0, "high": 14.0}
KNOBS = ["pace", "lively"]  # what a reader that does not say it can be asked for
# The matrices of the layers have 8 bits. Their steps are an eighth of what is usual in a row, and those of the table of words a
# half: readings by the teacher are 0.001 nats a sound less likely with that than in 32 bits, of 1.33 for its length, and the file
# is a third smaller than with the finest steps. All others have 12 bits, and are calculated in 32: the heads would mind.
LAYERS, LARGE, WORDS = (".qkv.weight", ".o.weight", ".up.weight", ".down.weight"), "i8:8", "i8:2"


def kind_of(name: str, x: np.ndarray) -> str:
    """How a tensor of the reader is stored."""
    return "f16" if x.ndim < 2 or x.shape[1] < 16 else WORDS if name == "words.weight" else LARGE if name.endswith(LAYERS) else "i12"


def reader_tensors(checkpoint: dict, tokens: int, weights: str) -> list[Tensor]:
    """The weights of the reader. ``tokens``: how many rows of its table of tokens are ever used."""
    state = {k: v.float().numpy() for k, v in checkpoint["state"].items() if not k.startswith("teach.")}  # that was for the training
    rows = [list(checkpoint["voices"]).index(v) for v in VOICES]
    for name in ("voice.weight", "v2.weight"):
        state[name] = state[name][rows]
    state["tok.weight"] = state["tok.weight"][:tokens]
    if "words.weight" in state:
        state["words.weight"][0] = 0  # the row of no word
    return [(f"reader.{name}", x if x.ndim > 1 else x[None], "f32" if weights == "f32" else kind_of(name, x)) for name, x in state.items()]


def build_pro_model(reader: Path, mouth: Path, export: Path, sounds: dict[str, list[str]], weights: str = "mixed") -> bytes:
    """``sounds``: the names of those that every voice has. ``weights`` are those of build_model.py; the reader only knows its usual ones and "f32"."""
    import torch

    from training.models.vocoder import COLOUR_DB, COLOUR_LEVEL, COLOUR_MAX_DB

    first, second = (torch.load(p, map_location="cpu", weights_only=False) for p in (reader, mouth))
    vocab, about, moods = (json.loads(p.read_text(encoding="utf-8")) for p in (VOCAB, export / "reader.json", export / "moods.json"))
    cfg = {k: int(first["cfg"][k]) for k in ("d", "h", "enc", "dec", "mix", "head")}
    cfg |= {k: int(first["cfg"].get(k, 0)) for k in ("buckets", "wdim")}
    if first["cfg"].get("sem"):
        raise ValueError(f"{reader}: this reader wants the features of a language model, which nobody has here.")
    knobs = list(first.get("knobs", KNOBS))
    if 2 * len(knobs) != first["state"]["knob.weight"].shape[1]:
        raise ValueError(f"{reader}: it says that it can be asked for {knobs}, but its weights are for something else.")
    if (about["voices"], about["step"]) != (list(first["voices"]), first["step"]):
        raise ValueError(f"{export} was made from another reader than {reader}.")
    if missing := {(mood, k) for mood, change in moods.items() for k in (*knobs, "height", "colour") if k not in change}:
        raise ValueError(f"{export / 'moods.json'} does not tell {missing}.")
    pred = second["pred_state_dict"]
    if "f0_in.weight" not in pred:
        raise ValueError(f"{mouth}: this network has not learned to follow a pitch.")
    if not (second["vocoder_config"].get("f0_glide") and second["vocoder_config"].get("noise_stream")):
        raise ValueError(f"{mouth}: the engine only knows vocoders with f0_glide and noise_stream.")
    vectors = pred["voice_table"].float().numpy()[[list(second["voices"]).index(v) for v in VOICES]]
    predictor = {**second["predictor_config"], "pad_id": second["predictor_config"]["vocab_size"] - 1}
    numbers = [about["voices"].index(v) for v in VOICES]
    effect = about.get("knob_effect") or [spread for _, spread in about["knob_scale"]]
    header = {
        "edition": "pro",
        "predictor": predictor,
        "vocoder": second["vocoder_config"],
        "tones": sorted(TONE_IDS),
        "colour": {"db": COLOUR_DB, "level": COLOUR_LEVEL, "most": COLOUR_MAX_DB},
        "reader": {
            **cfg, "draw": DRAW, "knobs": knobs,
            "voiceless": sorted(vocab[t] for t in VOICELESS if t in vocab),
            "codas": sorted(i for t, i in VI_TOKEN_IDS.items() if t.startswith("-")),
            "english": ENGLISH if predictor["vocab_size"] >= 2 * ENGLISH else 0,
        },
        "moods": moods,
        "voices": [{"id": public(who["name"]), **who, "effect": effect[n], "sounds": sounds[voice]} for n, (voice, (who, _)) in zip(numbers, VOICES.items())],
    }
    with torch.no_grad():
        tensors = reader_tensors(first, max(vocab.values()) + 1, weights)
        tensors += model_tensors(second, weights)
    return pack(header, [*tensors, ("vectors", vectors, "f32")])


def public(name: str) -> str:
    """"Bảo Trang" -> "bao-trang"."""
    letters = unicodedata.normalize("NFD", name.lower().replace("đ", "d"))
    return "-".join("".join(c for c in letters if not unicodedata.combining(c)).split())


def recordings(path: Path) -> tuple[dict[str, dict[str, np.ndarray]], bool]:
    """The takes of every voice, by its name in the checkpoints, and whether they are its own."""
    found: dict[str, dict[str, np.ndarray]] = {}
    with np.load(path) as f:
        for name in f.files:
            voice, take = name.split("/")
            found.setdefault(voice, {})[take] = f[name]
    is_own = any(voice in found for voice in VOICES)
    return {voice: found[voice if is_own else lender] for voice, (_, lender) in VOICES.items()}, is_own


def kinds(takes: dict[str, np.ndarray]) -> list[str]:
    """The names of the sounds, as in build_voices."""
    names = [re.sub(r"_\d+$", "", take) for take, x in takes.items() if x.ndim]
    return [*dict.fromkeys(names), *["cuoi_nhe", "cuoi_to"] * (names.count("cuoi") > 3)]


def build_sounds(takes: dict[str, np.ndarray]) -> bytes:
    return pack({"level": round(float(takes.get("level", 0.0)), 6)}, [(name, x, "adpcm") for name, x in takes.items() if x.ndim])


def compress(data: bytes) -> bytes:
    """gzip. For weights it is 2% smaller if it does not look for repetitions, which are only chance there."""
    packers = [zlib.compressobj(9, zlib.DEFLATED, 31, 8, how) for how in (zlib.Z_DEFAULT_STRATEGY, zlib.Z_HUFFMAN_ONLY)]
    return min((packer.compress(data) + packer.flush() for packer in packers), key=len)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reader", type=Path)
    parser.add_argument("mouth", type=Path)
    parser.add_argument("export", type=Path)
    parser.add_argument("--sounds", type=Path, required=True, help="sounds.npz; that of the light edition can stand in")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--weights", choices=("mixed", "f32"), default="mixed", help="how matrices are stored; f32 is for comparisons")
    args = parser.parse_args()
    takes, is_own = recordings(args.sounds)
    files = {"model.bin": build_pro_model(args.reader, args.mouth, args.export, {voice: kinds(own) for voice, own in takes.items()}, args.weights)}
    files |= {f"sounds-{public(VOICES[voice][0]['name'])}.bin": build_sounds(own) for voice, own in takes.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        packed = compress(data)
        (args.out / name).write_bytes(packed)
        print(f"{args.out / name}: {len(packed):,} bytes, {len(data):,} unpacked")
    if not is_own:
        print("The laughs, sighs and breaths are those of the light edition. Do not publish them.")


if __name__ == "__main__":
    main()
