"""The sound output of Windows itself, for those who have installed nothing else. It plays while more is being made."""
from __future__ import annotations

import ctypes
import sys
import time
from collections import deque
from ctypes import wintypes
from types import TracebackType

assert sys.platform == "win32"

DEFAULT_DEVICE = 0xFFFFFFFF  # the one that is chosen in the settings of Windows
DONE = 1  # the flag of a buffer that has been played
AHEAD = 0.5  # seconds that wait for their turn at most


class _Format(ctypes.Structure):  # WAVEFORMATEX
    _pack_ = 1
    _fields_ = [("tag", wintypes.WORD), ("channels", wintypes.WORD), ("rate", wintypes.DWORD), ("bytes_per_second", wintypes.DWORD),
                ("bytes_per_sample", wintypes.WORD), ("bits", wintypes.WORD), ("size", wintypes.WORD)]


class _Buffer(ctypes.Structure):  # WAVEHDR
    _fields_ = [("data", ctypes.c_char_p), ("length", wintypes.DWORD), ("recorded", wintypes.DWORD), ("user", ctypes.c_size_t),
                ("flags", wintypes.DWORD), ("loops", wintypes.DWORD), ("next", ctypes.c_void_p), ("reserved", ctypes.c_size_t)]


class WaveOut:
    """16-bit samples of one channel. ``with`` waits at its end until all has been heard, but an exception, such as
    Ctrl+C, stops the sound at once."""

    def __init__(self, rate: int):
        self._library, self._handle, self._rate = ctypes.WinDLL("winmm"), wintypes.HANDLE(), rate
        self._waiting: deque[_Buffer] = deque()
        self._library.waveOutOpen.argtypes = [
            ctypes.POINTER(wintypes.HANDLE), wintypes.UINT, ctypes.POINTER(_Format), ctypes.c_size_t, ctypes.c_size_t, wintypes.DWORD]
        sound = _Format(1, 1, rate, 2 * rate, 2, 16, 0)
        self._check(self._library.waveOutOpen(ctypes.byref(self._handle), DEFAULT_DEVICE, ctypes.byref(sound), 0, 0, 0))

    def _check(self, error: int) -> None:
        if error:
            text = ctypes.create_unicode_buffer(256)
            self._library.waveOutGetErrorTextW(error, text, len(text))
            raise RuntimeError(f"Windows cannot play sound here: {text.value or error}")

    def _call(self, name: str, buffer: _Buffer) -> None:
        self._check(getattr(self._library, name)(self._handle, ctypes.byref(buffer), ctypes.sizeof(buffer)))

    def _left(self) -> float:
        """Seconds that have not been played yet."""
        while self._waiting and self._waiting[0].flags & DONE:
            self._call("waveOutUnprepareHeader", self._waiting.popleft())
        return sum(b.length for b in self._waiting) / (2 * self._rate)

    def write(self, data: bytes) -> None:
        """Play this after all that came before, and come back when there is room for more."""
        if data:
            buffer = _Buffer(data, len(data))  # it keeps the data alive
            self._call("waveOutPrepareHeader", buffer)
            self._call("waveOutWrite", buffer)
            self._waiting.append(buffer)
        while self._left() > AHEAD:
            time.sleep(0.01)  # in short steps, so that Ctrl+C gets through

    def __enter__(self) -> WaveOut:
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None) -> None:
        try:
            while kind is None and self._left():
                time.sleep(0.01)
        finally:
            self._library.waveOutReset(self._handle)  # what is still waiting is given back
            self._left()
            self._library.waveOutClose(self._handle)
