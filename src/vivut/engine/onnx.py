"""The model in ONNX Runtime."""
from __future__ import annotations

import os
import re
import sys
import threading
from collections.abc import Generator, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import numpy as np

from ..text.split import is_vietnamese_voice
from .base import EXACT_STREAM, EXACT_WHOLE, SAMPLE_RATE, ChunkedBackend, Schedule, check_speed, wants_style
from .cores import usable_cores
from .style import VoiceFiles, load_voice

_FIXED_INPUTS = {"phoneme_chunk", "voice_vec", "commit_len"}
PACKED = "vivut.packed"  # the mark of a graph that scripts/pack_model.py has optimized: once is enough


def _alone() -> bool:
    """Whether no other thread of the program is running, but for the one of ours that loads the dictionary."""
    others = (t.name for t in threading.enumerate() if t is not threading.current_thread())
    return all(name == "vivut-start" for name in others)


@contextmanager
def without_chatter() -> Iterator[None]:
    """ONNX Runtime looks for graphics cards when it is loaded, and on many Linux computers it writes a yellow warning
    about them to the console before anybody can tell it not to. Only that is left out: what else is written in the
    meantime follows a moment later. A process that another thread starts now would keep our store for its messages, and
    nobody would ever see them, so this is only for a program without other threads."""
    try:
        console = os.dup(2)
    except OSError:  # there is none
        yield
        return
    if in_memory := getattr(os, "memfd_create", None):  # not every Python for Linux has it
        store = open(in_memory("vivut"), "w+b")
    else:
        import tempfile

        store = tempfile.TemporaryFile()
    with store:
        os.dup2(store.fileno(), 2)
        try:
            yield
        finally:
            os.dup2(console, 2)
            os.close(console)
            store.seek(0)
            if rest := re.sub(rb"[^\n]*\bdevice_discovery\.cc\b[^\n]*\n?", b"", store.read()):
                os.write(2, rest)


def quietly() -> Any:
    """Around whatever loads ONNX Runtime first."""
    return without_chatter() if sys.platform == "linux" and "onnxruntime" not in sys.modules and _alone() else nullcontext()


def _require_ort() -> Any:
    try:
        import onnxruntime
    except ImportError as e:  # it is a dependency, so this is a broken installation
        cause: BaseException | None = e
        while cause:
            if isinstance(cause, KeyboardInterrupt):  # or somebody has pressed Ctrl+C while it was loading
                raise cause from None
            cause = cause.__cause__ or cause.__context__
        raise ImportError(
            f"ONNX Runtime cannot be loaded ({e}). Install it again: pip install --force-reinstall onnxruntime. "
            "On Windows it needs the Microsoft Visual C++ Redistributable."
        ) from e
    return onnxruntime


class Graph:
    """A graph in ONNX Runtime.

    One object is enough for all threads of a program. A process that was forked from this one makes
    a session of its own when it first needs it.
    """

    def __init__(
        self, model_path: str | Path, num_threads: int | None = None, providers: list[str] | None = None, arena: bool = True
    ):
        """``num_threads``: 1 by default. There are never more than cores that may be used. ``arena``: whether memory is
        kept from one run to the next, which is not worth it for the smallest graphs."""
        if num_threads is not None and (not isinstance(num_threads, int) or num_threads < 1):
            raise ValueError(f"The number of threads must be a whole number, at least 1, not {num_threads!r}.")
        self.model_path, self._arena = str(model_path), arena
        threads = min(num_threads, usable_cores()) if num_threads and num_threads > 1 else 1
        self._options = providers or ["CPUExecutionProvider"], threads
        self._lock, self._inherited = threading.Lock(), []
        with quietly():
            self._open()

    def _open(self) -> None:
        ort, (providers, threads) = _require_ort(), self._options
        model, options = Path(self.model_path).read_bytes(), ort.SessionOptions()
        if PACKED.encode() in model:
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
        if not self._arena:
            options.enable_cpu_mem_arena = False
        # Otherwise all threads keep spinning for half a second after every call.
        options.add_session_config_entry("session.force_spinning_stop", "1")
        options.log_severity_level = 3  # there is a warning about the optional input at every load
        self._session, self._process = ort.InferenceSession(model, options, providers), os.getpid()

    @property
    def session(self) -> Any:
        """The session of this process. A fork has no threads for the one of its parent, and maybe a lock too many."""
        if self._process != os.getpid():
            with self._lock:
                if self._process != os.getpid():
                    self._inherited.append(self._session)  # to close it would mean to wait for these threads
                    self._open()
        return self._session


class OnnxBackend(Graph, ChunkedBackend):
    """Speaks with a model that training/export_onnx.py has written."""

    def __init__(
        self,
        model_path: str | Path,
        vocab_path: str | Path,
        sample_rate: int = SAMPLE_RATE,
        providers: list[str] | None = None,
        num_threads: int | None = None,
    ):
        """``num_threads``: 1 by default. More of them read a long text up to a third faster, for three times
        the work, and the first sound does not come sooner."""
        self.vocab_path = Path(vocab_path)
        self.sample_rate = sample_rate
        super().__init__(model_path, num_threads, providers)
        inputs = {i.name: i for i in self._session.get_inputs()}
        self._zeros = {
            name: np.zeros([d if isinstance(d, int) else 1 for d in i.shape], np.int64 if "int64" in i.type else np.float32)
            for name, i in inputs.items() if name not in _FIXED_INPUTS}
        for zeros in self._zeros.values():
            zeros.flags.writeable = False
        self._output_names = [o.name for o in self._session.get_outputs()]
        size = inputs["voice_vec"].shape[-1]
        self.voice_dim = size if isinstance(size, int) else 224
        self.controls = frozenset(i.name for i in self._session.get_overridable_initializers())

    def _init_states(self) -> dict[str, np.ndarray]:
        return dict(self._zeros)

    def _step(
        self, window: list[int], commit: int, voice: dict[str, np.ndarray], states: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        # The length of the window is free, so there is no padding: 0 is BOS and EOS.
        audio, *out = self.session.run(
            None,
            {
                "phoneme_chunk": np.array([window], dtype=np.int64),
                "commit_len": np.array([commit], dtype=np.int64),
                **voice,
                **{name: states[name] for name in self._zeros},
            },
        )
        named = dict(zip(self._output_names[1:], out))
        new = {name: named[f"new_{name}"] for name in self._zeros}
        if "frames" in named:  # how long the tokens are; scripts/pack_model.py adds it
            new["frames"] = named["frames"][:commit]
        return audio.reshape(-1), new

    def _voice_input(
        self, vector: np.ndarray, speed: float, colour: np.ndarray | None = None, pitch: float = 0.0
    ) -> dict[str, np.ndarray]:
        inputs = {"voice_vec": vector}
        # Without them the graph takes its defaults, and those are all that older files can do.
        if speed != 1.0:
            inputs["speed"] = np.array([speed], dtype=np.float32)
        if colour is not None:
            inputs["colour"] = colour
        if pitch:
            inputs["pitch"] = np.array([pitch], dtype=np.float32)
        for name in inputs:
            if name != "voice_vec" and name not in self.controls:
                raise ValueError(
                    f"{self.model_path} has no {name} control. Export it with training/export_onnx.py."
                )
        return inputs

    def _speak(
        self, text: str, voice: str, voice_path: str | Path | VoiceFiles, speed: float, style: Any,
        phrasing: float | None, pitch: float, schedule: Schedule,
    ) -> Generator[np.ndarray, None, None]:
        if not is_vietnamese_voice(voice):
            raise ValueError(f"Only Vietnamese voices (vf_* and vm_*) can speak here, not {voice!r}.")
        speed = check_speed(speed)
        if wants_style(text, voice, style):
            yield from self._in_style(text, voice, voice_path, speed, style, phrasing, pitch)
        else:
            vector = voice_path.vector if isinstance(voice_path, VoiceFiles) else load_voice(voice_path, self.voice_dim)
            yield from self._run_vi_text(text, vector, speed, schedule, voice, phrasing, pitch)

    def synthesize(
        self, text: str, voice: str, *, voice_path: str | Path | VoiceFiles, speed: float = 1.0, style: Any = None,
        phrasing: float | None = 0.0, pitch: float = 0.0,
    ) -> np.ndarray:
        """The whole text. ``style`` is a Style; ``phrasing`` the strength of the pauses that the text does not show."""
        return np.concatenate(list(self._speak(text, voice, voice_path, speed, style, phrasing, pitch, EXACT_WHOLE)))

    def stream(
        self, text: str, voice: str, *, voice_path: str | Path | VoiceFiles, speed: float = 1.0, style: Any = None,
        phrasing: float | None = 0.0, pitch: float = 0.0,
    ) -> Generator[np.ndarray, None, None]:
        """The same in chunks, the first of them as soon as possible."""
        return self._speak(text, voice, voice_path, speed, style, phrasing, pitch, EXACT_STREAM)
