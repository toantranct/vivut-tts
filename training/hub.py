"""The files of a model: from a local folder, or those of the English release that the training starts from."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from vivut.audio import Audio
from vivut.engine import files
from vivut.engine.files import list_voices
from vivut.engine.onnx import OnnxBackend

__all__ = ["OnnxBackend", "get_onnx_model_path", "get_pt_model_path", "get_vocab_path", "get_voice_path", "list_voices", "save_wav"]

HF_REPO_ID = "KingNish/Chotu-TTS-v0.3"
DEFAULT_PT_FILE = "chotu_tts_v0_3.pt"
ONNX_FILES = {
    "fp32": "chotu_tts_v0_3_fp32.onnx",
    "int8_mm": "chotu_tts_v0_3_int8_mm.onnx",
    "int8_all": "chotu_tts_v0_3_int8_all.onnx",
}


def fetch_file(filename: str, repo_id: str = HF_REPO_ID, revision: str | None = None) -> Path:
    """Download a file of the English release and return its local cached path."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo_id, filename=filename, revision=revision))


def get_onnx_model_path(choice: str = "int8_mm", model_dir: str | Path | None = None) -> Path:
    return files.get_onnx_model_path(choice, model_dir) if model_dir else fetch_file(ONNX_FILES[choice])


def get_pt_model_path(model_dir: str | Path | None = None) -> Path:
    return files.local_file(model_dir, "*.pt") if model_dir else fetch_file(DEFAULT_PT_FILE)


def get_vocab_path(model_dir: str | Path | None = None) -> Path:
    return files.get_vocab_path(model_dir) if model_dir else fetch_file("vocab.json")


def get_voice_path(voice: str, model_dir: str | Path | None = None) -> Path:
    return files.get_voice_path(voice, model_dir) if model_dir else fetch_file(f"voices/{voice}.bin")


def save_wav(path: str | Path, audio: np.ndarray, sample_rate: int) -> Path:
    return Audio(np.asarray(audio, np.float32).reshape(-1), sample_rate).save(path, "wav")
