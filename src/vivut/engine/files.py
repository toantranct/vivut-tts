"""The files of a model. Its folder holds what training/export_onnx.py writes:

    <name>.onnx               the model; if there are several builds, "_fp32" is the exact one
    vocab.json                token -> id
    voices/<voice>.bin        224 numbers; <voice>-<mood>.bin the same voice in a mood
    voices/index.json         the voices in the order of the model, and what is known about them
    voices/sounds.npz         laughs, sighs and breaths, if there are any
"""
from __future__ import annotations

import json
from pathlib import Path

MODEL = Path(__file__).parents[1] / "assets"  # ViVut-1.0
BUILDS = {"fp32": "_fp32.onnx", "int8_mm": "_int8.onnx", "int8_all": "_int8_min.onnx"}


def local_file(model_dir: str | Path, pattern: str) -> Path:
    """The only file of a folder that fits."""
    found = sorted(Path(model_dir).glob(pattern))
    if len(found) != 1:
        problem = f"several files match: {[f.name for f in found]}" if found else f"no {pattern}"
        raise FileNotFoundError(f"{model_dir} is not a usable model directory: {problem}")
    return found[0]


def get_onnx_model_path(choice: str = "fp32", model_dir: str | Path = MODEL) -> Path:
    """The build "fp32", "int8_mm" or "int8_all"; the only one there is, whatever its name."""
    if choice not in BUILDS:
        raise ValueError(f"Unknown ONNX model choice: {choice}. Options: {sorted(BUILDS)}")
    several = len(list(Path(model_dir).glob("*.onnx"))) > 1
    return local_file(model_dir, f"*{BUILDS[choice]}" if several else "*.onnx")


def get_vocab_path(model_dir: str | Path = MODEL) -> Path:
    return local_file(model_dir, "vocab.json")


def get_voice_path(voice: str, model_dir: str | Path = MODEL) -> Path:
    return local_file(model_dir, f"voices/{voice}.bin")


def read_index(model_dir: str | Path = MODEL) -> dict[str, dict]:
    """voices/index.json: what is known about every voice and every mood of it."""
    return json.loads(local_file(model_dir, "voices/index.json").read_text(encoding="utf-8"))


def list_voices(model_dir: str | Path = MODEL) -> list[str]:
    """Voice names, in the order of the speaker table.

    The rows for the moods of a voice, such as "vf_a-vui", are not voices of their own.
    """
    index = read_index(model_dir)
    return sorted((name for name in index if "-" not in name), key=lambda name: index[name]["id"])
