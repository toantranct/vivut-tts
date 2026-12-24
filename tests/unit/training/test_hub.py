"""Where the training finds a model: in a folder, or the English release that it starts from."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from training import hub


@pytest.fixture()
def release(monkeypatch, tmp_path):
    """What is asked of Hugging Face."""
    asked = []

    def hf_hub_download(repo_id, filename, revision=None):
        asked.append((repo_id, filename, revision))
        return str(tmp_path / filename)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=hf_hub_download))
    return asked


def test_the_english_release(release):
    assert hub.get_pt_model_path().name == "chotu_tts_v0_3.pt"
    assert hub.get_onnx_model_path().name == "chotu_tts_v0_3_int8_mm.onnx"
    assert hub.get_vocab_path().name == "vocab.json" and hub.get_voice_path("af_bella").name == "af_bella.bin"
    assert {repo for repo, _, _ in release} == {hub.HF_REPO_ID} and release[-1][1] == "voices/af_bella.bin"


def test_a_folder(release, tmp_path):
    (tmp_path / "voices").mkdir()
    for name in ("m.pt", "m_fp32.onnx", "m_int8.onnx", "vocab.json", "voices/vf_a.bin"):
        (tmp_path / name).write_bytes(b"")
    assert hub.get_pt_model_path(model_dir=tmp_path) == tmp_path / "m.pt"
    assert hub.get_onnx_model_path("fp32", model_dir=tmp_path) == tmp_path / "m_fp32.onnx"
    assert hub.get_vocab_path(model_dir=tmp_path) == tmp_path / "vocab.json"
    assert hub.get_voice_path("vf_a", model_dir=tmp_path) == tmp_path / "voices/vf_a.bin"
    assert not release
    (tmp_path / "m.pt").unlink()
    with pytest.raises(FileNotFoundError, match=r"no \*\.pt"):
        hub.get_pt_model_path(model_dir=tmp_path)


def test_save_wav_takes_what_the_training_has(tmp_path):
    path = hub.save_wav(tmp_path / "new" / "a.wav", np.array([[0.0, 2.0, -2.0]], np.float64), 24000)
    assert path.read_bytes()[-6:] == np.array([0, 32767, -32767], "<i2").tobytes()
