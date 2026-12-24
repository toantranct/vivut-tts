# From Chotu-TTS v0.3, Copyright 2026 KingNish, Apache License 2.0; changed for ViVút.
from __future__ import annotations

import json

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
torch = pytest.importorskip("torch")
from onnx import numpy_helper  # noqa: E402

from training.hub import (  # noqa: E402
    get_onnx_model_path,
    get_pt_model_path,
    get_vocab_path,
    get_voice_path,
    list_voices,
)
from vivut.text.textnorm_vi import VI_TOKEN_IDS  # noqa: E402
from training.models import ViVutPredictor, ViVutVocoder  # noqa: E402
from training.models.vocoder import add_colour  # noqa: E402
from training.export_onnx import load_release, main  # noqa: E402
from training.onnx_graph import dedup_inits, find_fft_and_dsp_matmul_nodes  # noqa: E402
from training.onnx_quant import minify_names, pack_inits_int8_and_fp16  # noqa: E402


def _make_model(initializers, nodes, inputs, outputs):
    graph = onnx.helper.make_graph(nodes, "g", inputs, outputs, initializer=initializers)
    return onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])


def _tensor(name: str, arr: np.ndarray):
    return numpy_helper.from_array(arr, name=name)


def test_dedup_inits_remaps_consumers():
    a = _tensor("a", np.arange(6, dtype=np.float32).reshape(2, 3))
    b = _tensor("b", np.arange(6, dtype=np.float32).reshape(2, 3))
    node = onnx.helper.make_node("Add", ["a", "b"], ["y"], name="add")
    model = _make_model(
        [a, b],
        [node],
        [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [2, 3])],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [2, 3])],
    )

    assert dedup_inits(model) == 1
    assert [i.name for i in model.graph.initializer] == ["a"]
    assert list(model.graph.node[0].input) == ["a", "a"]


def test_pack_inits_int8_and_fp16():
    small = _tensor("small", np.linspace(-1.0, 1.0, 12, dtype=np.float32).reshape(3, 4))
    big = _tensor("big", np.linspace(-1.0, 1.0, 64, dtype=np.float32))
    n1 = onnx.helper.make_node("Identity", ["small"], ["y1"], name="id1")
    n2 = onnx.helper.make_node("Identity", ["big"], ["y2"], name="id2")
    model = _make_model(
        [small, big],
        [n1, n2],
        [],
        [
            onnx.helper.make_tensor_value_info("y1", onnx.TensorProto.FLOAT, [3, 4]),
            onnx.helper.make_tensor_value_info("y2", onnx.TensorProto.FLOAT, [64]),
        ],
    )

    n_int8, n_fp16 = pack_inits_int8_and_fp16(
        model, {"small"}, set(), fp16_min_bytes=64
    )

    assert (n_int8, n_fp16) == (1, 1)
    types = {i.name: i.data_type for i in model.graph.initializer}
    assert types["small_i8"] == onnx.TensorProto.INT8
    assert types["big_f16"] == onnx.TensorProto.FLOAT16
    assert [n.op_type for n in model.graph.node[:3]] == ["Cast", "Mul", "Cast"]


def test_minify_names_preserves_io():
    w = _tensor("weight", np.ones((2, 2), dtype=np.float32))
    node = onnx.helper.make_node("MatMul", ["ids", "weight"], ["hidden"], name="mm")
    model = _make_model(
        [w],
        [node],
        [onnx.helper.make_tensor_value_info("ids", onnx.TensorProto.FLOAT, [1, 2])],
        [onnx.helper.make_tensor_value_info("hidden", onnx.TensorProto.FLOAT, [1, 2])],
    )

    minify_names(model)

    assert model.graph.input[0].name == "ids"
    assert model.graph.output[0].name == "hidden"
    assert model.graph.initializer[0].name.startswith("t")
    assert model.graph.node[0].name == "n0"


def test_find_fft_and_dsp_matmul_nodes(tmp_path):
    f = _tensor("f16_re", np.ones((16, 16), dtype=np.float32))
    w = _tensor("plain", np.ones((8, 8), dtype=np.float32))
    n1 = onnx.helper.make_node("MatMul", ["x", "f16_re"], ["a"], name="fft_mm")
    n2 = onnx.helper.make_node("MatMul", ["a", "plain"], ["y"], name="plain_mm")
    model = _make_model(
        [f, w],
        [n1, n2],
        [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 16])],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 8])],
    )
    path = tmp_path / "m.onnx"
    onnx.save(model, str(path))

    assert find_fft_and_dsp_matmul_nodes(path, n_bins=257) == ["fft_mm"]


def _checkpoint(path, pred_key="pred_state_dict", config_key="predictor_config", smooth=False, **extra):
    """A small random model in the format of one of the training scripts."""
    torch.manual_seed(0)
    small = {"enc_dim": 32, "enc_heads": 2, "dec_dim": 48, "dec_heads": 2, "film_hidden": 4}
    pred = ViVutPredictor({"num_speakers": 2, "voice_dim": 160, **small})
    small_voc = {"dim": 16, "mid_dim": 16, "head_mid": 8, "film_hidden": 4}
    voc = ViVutVocoder({**small_voc, "f0_glide": smooth, "noise_stream": smooth})
    with torch.no_grad():
        pred.dur_head[2].bias.fill_(1.5)  # about 4 frames per token
        pred.mcep_std.fill_(0.2)
        pred.mcep_mean[0] = -3.0
    state = {
        pred_key: pred.state_dict(),
        config_key: pred.config(),
        "vocoder_state_dict": voc.state_dict(),
        "vocoder_config": voc.config(),
        "step": 7,
        **extra,
    }
    torch.save(state, path)
    return path


@pytest.mark.parametrize(
    ("pred_key", "config_key"),
    [
        ("pred_state_dict", "predictor_config"),  # releases
        ("predictor_state_dict", "predictor_config"),  # training/train_vocoder.py (stage 3)
        ("model_state_dict", "model_config"),  # training/train.py
    ],
)
def test_checkpoints_of_every_stage_can_be_exported(tmp_path, pred_key, config_key):
    path = _checkpoint(tmp_path / "ck.pt", pred_key, config_key, disc_state_dict={})
    release = load_release(path)
    ViVutPredictor(release["predictor_config"]).load_state_dict(release["pred_state_dict"])
    ViVutVocoder(release["vocoder_config"]).load_state_dict(release["vocoder_state_dict"])
    assert release["voices"] == ["voice_0", "voice_1"]
    assert (release["lang"], release["step"]) == ("en", 7)
    assert "disc_state_dict" not in release


def test_a_model_with_moods_takes_a_colour(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("sea_g2p")
    colour = torch.tensor([[0.0] * 6, [-0.1, 0.05, 0.2, 0.0, 0.0, 0.0]])
    names = ["vf_a", "vf_a-vui"]
    base = {c: i for i, c in enumerate(" ,.!abdefhijklmnopstvxyzŋɑɔəɛɣɲʧ", 101)}
    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps({**base, **VI_TOKEN_IDS}), encoding="utf-8")
    sessions = {}
    for name, extra in (("plain", {}), ("moods", {"colour": colour})):
        ckpt = _checkpoint(tmp_path / f"{name}.pt", voices=names, lang="vi", smooth=True, **extra)
        main(["--ckpt", str(ckpt), "--vocab", str(vocab), "--out-dir", str(tmp_path / name),
              "--prefix", "tiny", "--creak-frames", "0", "--skip-smoke"])
        path = str(tmp_path / name / "tiny_fp32.onnx")
        sessions[name] = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    optional = {n: {i.name for i in s.get_overridable_initializers()} for n, s in sessions.items()}
    assert "colour" not in optional["plain"] and optional["moods"] >= {"speed", "colour"}
    index = json.loads((tmp_path / "moods/voices/index.json").read_text(encoding="utf-8"))
    assert index["vf_a-vui"]["colour"] == pytest.approx(colour[1].tolist()) and not any(index["vf_a"]["colour"])
    index = json.loads((tmp_path / "plain/voices/index.json").read_text(encoding="utf-8"))
    assert "colour" not in index["vf_a"]

    release = load_release(tmp_path / "moods/tiny.pt")
    pred = ViVutPredictor(release["predictor_config"]).eval()
    voc = ViVutVocoder(release["vocoder_config"]).eval()
    pred.load_state_dict(release["pred_state_dict"])
    voc.load_state_dict(release["vocoder_state_dict"])
    ids = torch.randint(1, 170, (1, 24), generator=torch.Generator().manual_seed(1))
    voice = pred.voice_table[1:].detach()
    with torch.inference_mode():
        _, lf0, voi, mcep, *rest = pred.infer_from_voice(ids, voice)
        want = [
            voc(lf0, voi, add_colour(mcep, voi, c[None]), *rest, voice[:, pred.enc_dim :])[0].numpy() for c in colour
        ]
    assert np.abs(want[1] - want[0]).max() > 0.01

    def speak(session, chunk, **more):  # phonemes in chunks, with all later ones to look at
        steady = ("phoneme_chunk", "voice_vec", "commit_len")
        state = {
            i.name: np.zeros(i.shape, np.int64 if "int64" in i.type else np.float32)
            for i in session.get_inputs() if i.name not in steady
        }
        out = []
        for a in range(0, ids.shape[1], chunk):
            step = {"phoneme_chunk": ids[:, a:].numpy(), "voice_vec": voice.numpy(),
                    "commit_len": np.array([min(chunk, ids.shape[1] - a)])}
            audio, *new = session.run(None, {**step, **state, **more})
            state = dict(zip(state, new))
            out.append(audio[0])
        return np.concatenate(out)

    fed = {"colour": colour[1:].numpy()}
    for chunk in (24, 5):
        np.testing.assert_allclose(speak(sessions["moods"], chunk, **fed), want[1], atol=0.01)
        np.testing.assert_allclose(speak(sessions["moods"], chunk), want[0], atol=0.01)  # 0 if it is not fed
    np.testing.assert_array_equal(speak(sessions["moods"], 24), speak(sessions["plain"], 24))


def test_checkpoints_that_would_speak_wrongly_are_rejected(tmp_path):
    path = tmp_path / "ck.pt"
    with pytest.raises(ValueError, match="1 voice names for a table of 2"):
        load_release(_checkpoint(path, voices=["a"]))
    with pytest.raises(ValueError, match="must be named vf_"):  # else they would read English
        load_release(_checkpoint(path, voices=["vf_a", "minh"], lang="vi"))
    torch.save({"model_state_dict": {}}, path)
    with pytest.raises(KeyError, match="state dicts"):
        load_release(path)


@pytest.mark.parametrize("smooth", [False, True])
def test_exported_directory_speaks_like_the_checkpoint(tmp_path, smooth):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("sea_g2p")
    from vivut.engine.onnx import OnnxBackend
    from training.torch_backend import TorchBackend

    base = {c: i for i, c in enumerate(" ,.!abdefhijklmnopstvxyzŋɑɔəɛɣɲʧ", 101)}
    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps({**base, **VI_TOKEN_IDS}), encoding="utf-8")
    names = ["vf_a", "vm_b"]
    ckpt = _checkpoint(tmp_path / "s3.pt", "predictor_state_dict", smooth=smooth, voices=names, lang="vi")
    out = tmp_path / "model"
    # A random model is full of creak, so it needs the whole bank to sound like the checkpoint.
    main(
        ["--ckpt", str(ckpt), "--vocab", str(vocab), "--out-dir", str(out), "--prefix", "tiny"]
        + ["--creak-frames", "0", "--skip-smoke"]
    )

    summary = json.loads((out / "stream_export_summary.json").read_text(encoding="utf-8"))
    assert summary["lang"] == "vi" and summary["pt_stream_vs_full"]["corr"] > 0.999
    assert list_voices(out) == names

    text, voice = "Hôm nay trời đẹp quá trời. Chúng ta đi chơi nhé, các bạn ơi!", "vm_b"
    kwargs = {"voice_path": get_voice_path(voice, model_dir=out)}
    vocab_path = get_vocab_path(model_dir=out)
    reference = TorchBackend(str(get_pt_model_path(model_dir=out)), vocab_path=vocab_path)
    lengths = {}
    for build in ("fp32", "int8_mm", "int8_all"):
        backend = OnnxBackend(get_onnx_model_path(build, model_dir=out), vocab_path)
        for speed in (1.0, 0.8):  # the first uses the default of the graph
            audio = backend.synthesize(text, voice, speed=speed, **kwargs)
            assert np.isfinite(audio).all()
            lengths[build, speed] = len(audio)
            if build == "fp32":
                np.testing.assert_allclose(
                    audio, reference.synthesize(text, voice, speed=speed, **kwargs), atol=0.02
                )
    assert lengths["int8_mm", 1.0] == lengths["fp32", 1.0]  # the encoder is not quantized
    assert lengths["fp32", 0.8] > 1.1 * lengths["fp32", 1.0]
