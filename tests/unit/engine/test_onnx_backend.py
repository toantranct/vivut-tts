"""The backend without a model: what it asks of ONNX Runtime."""
from __future__ import annotations

import logging
import os
import threading
from types import SimpleNamespace as Thing

import numpy as np
import pytest

from vivut.engine.onnx import PACKED, OnnxBackend
from vivut.engine.style import Style, VoiceFiles
from vivut.text.split import LOOKAHEAD_TOKENS, Part


class FakeInput:
    def __init__(self, name: str, shape: list, dtype: str = "tensor(float)"):
        self.name = name
        self.shape = shape
        self.type = dtype


class FakeSession:
    """Records commit_len and the length of the window, and gives 240 samples for every step."""

    def __init__(self, controls=("speed",)):
        self.commits: list[int] = []
        self.windows: list[int] = []
        self.controls = controls

    def get_inputs(self):
        return [
            FakeInput("phoneme_chunk", [1, "C"], "tensor(int64)"),
            FakeInput("voice_vec", [1, 224]),
            FakeInput("commit_len", [1], "tensor(int64)"),
            FakeInput("enc_kv", [4, 2, 1, 4, 60, 24]),
            FakeInput("enc_pos", [1], "tensor(int64)"),
        ]

    def get_outputs(self):
        return [FakeInput(name, []) for name in ("audio_chunk", "new_enc_kv", "new_enc_pos")]

    def get_overridable_initializers(self):
        return [FakeInput(name, [1]) for name in self.controls]

    def run(self, _outputs, feed):
        self.commits.append(int(feed["commit_len"][0]))
        self.windows.append(feed["phoneme_chunk"].shape[1])
        return [np.full((1, 240), 0.1, dtype=np.float32), feed["enc_kv"], feed["enc_pos"] + 1]


class FakeOptions:
    graph_optimization_level = "all"

    def __init__(self):
        self.config: dict[str, str] = {}

    def add_session_config_entry(self, key: str, value: str) -> None:
        self.config[key] = value


@pytest.fixture()
def make(monkeypatch, tmp_path):
    """A backend with this session, which knows the options that it was opened with."""
    def make_backend(session=None, model=b"", **kwargs) -> OnnxBackend:
        session = session or FakeSession()
        (tmp_path / "fake.onnx").write_bytes(model)

        class FakeOrt:
            SessionOptions = FakeOptions
            GraphOptimizationLevel = Thing(ORT_DISABLE_ALL="none")

            @staticmethod
            def InferenceSession(data, options, providers):
                assert data == model
                session.options = options
                session.opened = getattr(session, "opened", 0) + 1
                return session

        monkeypatch.setattr("vivut.engine.onnx._require_ort", lambda: FakeOrt)
        return OnnxBackend(tmp_path / "fake.onnx", "vocab.json", **kwargs)

    return make_backend


@pytest.fixture()
def voice(tmp_path):
    np.zeros(224, dtype=np.float32).tofile(tmp_path / "vf_a.bin")
    return tmp_path / "vf_a.bin"


def test_states_begin_with_zeros_that_nobody_can_change(make):
    states = make()._init_states()
    assert states["enc_kv"].shape == (4, 2, 1, 4, 60, 24) and states["enc_kv"].dtype == np.float32
    assert states["enc_pos"].shape == (1,) and states["enc_pos"].dtype == np.int64
    with pytest.raises(ValueError, match="read-only"):
        states["enc_pos"][0] = 1


def test_one_thread_unless_more_are_wanted_and_none_spins(make, monkeypatch):
    monkeypatch.setattr("vivut.engine.onnx.usable_cores", lambda: 8)
    session = FakeSession()
    make(session)
    assert session.options.intra_op_num_threads == 1
    assert session.options.config["session.force_spinning_stop"] == "1"
    make(session, num_threads=7)
    assert session.options.intra_op_num_threads == 7
    make(session, num_threads=99)
    assert session.options.intra_op_num_threads == 8
    with pytest.raises(ValueError, match="at least 1"):
        make(session, num_threads=0)


def test_a_graph_is_optimized_only_once(make):
    session = FakeSession()
    make(session)
    assert session.options.graph_optimization_level == "all"
    make(session, model=b"..." + PACKED.encode() + b"...")
    assert session.options.graph_optimization_level == "none"


def test_a_forked_process_opens_its_own_session(make, monkeypatch):
    session = FakeSession()
    backend = make(session)
    assert backend.session is session and session.opened == 1
    monkeypatch.setattr(os, "getpid", lambda: -1)
    assert backend.session is session and backend.session is session and session.opened == 2
    assert backend._inherited == [session]


def _speak(make, monkeypatch, voice, parts, method):
    """Commits and windows of a request whose text gives ``parts``."""
    monkeypatch.setattr("vivut.engine.base.split_vi_text", lambda *_: iter(parts))
    session = FakeSession()
    audio = getattr(make(session), method)("x", "vf_a", voice_path=voice)
    return session, audio if method == "synthesize" else list(audio)


def test_the_schedules_have_the_exact_look_ahead(make, monkeypatch, voice):
    part = Part(list(range(120)), 0, 120)
    session, _ = _speak(make, monkeypatch, voice, [part], "stream")
    assert session.commits == [8, 24, 40, 48]
    assert session.windows == [*(n + LOOKAHEAD_TOKENS for n in (8, 24, 40)), 48]
    session, _ = _speak(make, monkeypatch, voice, [part], "synthesize")
    assert session.commits == [96, 24]


def test_context_is_not_heard_and_pauses_are(make, monkeypatch, voice):
    parts = [Part(list(range(40)), 0, 30), Part(list(range(40)), 20, 40, pause=0.5)]
    session, chunks = _speak(make, monkeypatch, voice, parts, "stream")
    assert session.commits == [8, 22, 20, 8, 12]
    assert [len(c) for c in chunks] == [240, 240, 12000, 240, 240]  # none for the 20 tokens


def test_nothing_to_read_gives_a_short_silence(make, monkeypatch, voice, caplog, recwarn):
    with caplog.at_level(logging.INFO, "vivut"):
        session, audio = _speak(make, monkeypatch, voice, [], "synthesize")
    assert session.commits == [] and len(audio) == 2400 and not audio.any()
    assert "nothing to read" in caplog.text and not recwarn.list  # a warning would be printed


def test_controls_are_inputs_of_newer_models(make, voice):
    vector = np.zeros((1, 224), dtype=np.float32)
    backend = make(FakeSession(controls=()))
    assert list(backend._voice_input(vector, 1.0)) == ["voice_vec"]  # nothing new for an old model
    with pytest.raises(ValueError, match="no speed control"):
        backend.synthesize("Chào", "vf_a", voice_path=voice, speed=0.8)
    backend = make()
    assert backend._voice_input(vector, 0.8)["speed"].tolist() == [np.float32(0.8)]
    with pytest.raises(ValueError, match="no pitch control"):
        backend._voice_input(vector, 1.0, pitch=2)
    inputs = make(FakeSession(controls=("speed", "pitch", "colour")))._voice_input(vector, 1.0, np.ones((1, 6), np.float32), 2)
    assert set(inputs) == {"voice_vec", "pitch", "colour"} and inputs["pitch"].tolist() == [2] and inputs["pitch"].dtype == np.float32


def test_only_a_style_or_a_tag_changes_the_way(make, monkeypatch, voice):
    asked = []

    def in_style(self, text, voice, voice_path, speed, style, *_):
        asked.append((text, voice, voice_path, speed, style))
        yield np.ones(240, dtype=np.float32)

    monkeypatch.setattr(OnnxBackend, "_in_style", in_style)
    monkeypatch.setattr("vivut.engine.base.split_vi_text", lambda *_: iter([Part([0, 1, 0], 0, 3)]))
    backend = make()
    for text in ("Chào", "[GẤP] Cần bán"):
        assert backend.synthesize(text, "vf_a", voice_path=voice).max() < 1 and not asked
    for text, style in (("[vui] Chào", None), ("Chào", Style(breaths=True))):
        assert backend.synthesize(text, "vf_a", voice_path=voice, style=style, speed=1.5).tolist() == [1] * 240
        assert len(list(backend.stream(text, "vf_a", voice_path=voice, style=style))) == 1
        assert asked == [(text, "vf_a", voice, 1.5, style), (text, "vf_a", voice, 1.0, style)]
        asked.clear()


def test_what_it_cannot_speak(make, voice):
    backend = make()
    with pytest.raises(ValueError, match="Only Vietnamese voices"):
        backend.synthesize("hello", "af_bella", voice_path=voice)
    with pytest.raises(ValueError, match="between 0.5 and 2.0"):
        backend.synthesize("Chào", "vf_a", voice_path=voice, speed=3)
    np.zeros(10, dtype=np.float32).tofile(voice)
    with pytest.raises(ValueError, match="10 float32 values, expected 224"):
        backend.synthesize("Chào", "vf_a", voice_path=voice)


def test_a_voice_that_has_been_read_needs_no_file_any_more(make, monkeypatch, voice):
    monkeypatch.setattr("vivut.engine.base.split_vi_text", lambda *_: iter([Part([0, 1, 0], 0, 3)]))
    files = VoiceFiles.read(voice)
    voice.unlink()
    assert len(make().synthesize("Chào", "vf_a", voice_path=files)) == 240


def test_ctrl_c_while_onnx_runtime_is_loading(monkeypatch):
    """It comes out of the library as an ImportError, which would be told as a broken installation."""
    import builtins

    from vivut.engine import onnx

    load = builtins.__import__

    def interrupted(name, *more, **others):
        if name == "onnxruntime":
            try:
                raise KeyboardInterrupt
            except KeyboardInterrupt as e:
                raise ImportError("initialization failed") from e
        return load(name, *more, **others)

    monkeypatch.setattr(builtins, "__import__", interrupted)
    with pytest.raises(KeyboardInterrupt):
        onnx._require_ort()


def test_only_the_warning_about_graphics_cards_is_left_out():
    import subprocess
    import sys

    code = r"""
import os, sys
from vivut.engine.onnx import without_chatter
with without_chatter():
    os.write(2, b"before\\n\\x1b[0;93m2026-12-24 05:06:27 [W:onnxruntime:Default, device_discovery.cc:95 GetPciBusId] Skipping\\x1b[m\\nmine\\n")
os.write(2, b"after\\n")
""".replace("\\\\", "\\")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=60)
    assert done.stderr.split() == [b"before", b"mine", b"after"], done.stderr


def test_the_console_is_left_alone_while_other_threads_run(monkeypatch, tmp_path):
    """One of them could start a process, and that would lose its messages for ever."""
    from vivut.engine import onnx

    touched = []
    monkeypatch.setattr(onnx, "without_chatter", lambda: touched.append(True) or onnx.nullcontext())
    monkeypatch.setattr(onnx.sys, "platform", "linux")
    monkeypatch.delitem(onnx.sys.modules, "onnxruntime", raising=False)
    monkeypatch.setattr(onnx.OnnxBackend, "_open", lambda self: (_ for _ in ()).throw(LookupError))
    ready, end = threading.Event(), threading.Event()

    def load():
        with pytest.raises(LookupError):
            onnx.OnnxBackend("model", "vocab")

    own = [t for t in threading.enumerate() if t is not threading.current_thread()]
    monkeypatch.setattr(onnx.threading, "enumerate", lambda e=threading.enumerate: [t for t in e() if t not in own])  # pytest may have some
    load()
    assert touched == [True]
    helper = threading.Thread(target=end.wait, name="vivut-start")
    other = threading.Thread(target=lambda: (ready.set(), end.wait()))
    helper.start()
    load()
    assert touched == [True, True]  # the helper of ViVut does not count
    other.start()
    ready.wait(5)
    load()
    end.set()
    assert touched == [True, True]


def test_vivut_pro_loads_it_quietly_too(monkeypatch):
    """It asks for the version first, and that already writes the warning."""
    from vivut.engine import onnx, reader

    done = []
    monkeypatch.setattr(onnx, "without_chatter", lambda: done.append("quiet") or onnx.nullcontext())
    monkeypatch.setattr(onnx.sys, "platform", "linux")
    monkeypatch.setattr(onnx, "_alone", lambda: True)
    monkeypatch.delitem(onnx.sys.modules, "onnxruntime", raising=False)
    monkeypatch.setattr(reader, "_require_ort", lambda: done.append("loaded") or (_ for _ in ()).throw(LookupError))
    with pytest.raises(LookupError):
        reader.ReaderBackend("folder")
    assert done == ["quiet", "loaded"]
