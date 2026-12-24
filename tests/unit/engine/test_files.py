"""A model folder, as training/export_onnx.py writes it."""
from __future__ import annotations

import json

import pytest

from vivut.engine.files import MODEL, get_onnx_model_path, get_vocab_path, get_voice_path, list_voices


@pytest.fixture()
def model_dir(tmp_path):
    path = tmp_path / "mô hình"
    (path / "voices").mkdir(parents=True)
    for name in ("m_fp32.onnx", "m_int8.onnx", "m_int8_min.onnx", "vocab.json"):
        (path / name).write_text("{}", encoding="utf-8")
    for name in ("vf_a", "vm_b"):
        (path / "voices" / f"{name}.bin").write_bytes(b"")
    index = {"vm_b": {"id": 1}, "vf_a-vui": {"id": 2}, "vf_a": {"id": 0}}
    (path / "voices" / "index.json").write_text(json.dumps(index), encoding="utf-8")
    return path


def test_files_come_from_the_folder(model_dir):
    builds = {"fp32": "m_fp32.onnx", "int8_mm": "m_int8.onnx", "int8_all": "m_int8_min.onnx"}
    for choice, name in builds.items():
        assert get_onnx_model_path(choice, model_dir) == model_dir / name
    assert get_vocab_path(model_dir) == model_dir / "vocab.json"
    assert get_voice_path("vf_a", model_dir) == model_dir / "voices" / "vf_a.bin"
    assert list_voices(model_dir) == ["vf_a", "vm_b"]  # the order of the speaker table, without the moods


def test_missing_and_ambiguous_files(model_dir):
    (model_dir / "other_fp32.onnx").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="several files"):
        get_onnx_model_path("fp32", model_dir)
    with pytest.raises(FileNotFoundError, match="no voices/vf_c.bin"):
        get_voice_path("vf_c", model_dir)
    with pytest.raises(ValueError, match="int8_mm"):
        get_onnx_model_path("fp16", model_dir)


def test_one_model_needs_no_special_name():
    assert get_onnx_model_path().parent == MODEL and list_voices()[0] == "vf_mai_anh"
