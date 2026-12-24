"""What the tests want to know about the process around them."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time

import pytest


def our_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("vivut")]


def soon(condition, seconds: float = 5.0) -> bool:
    """Whether something becomes true in time."""
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        time.sleep(0.01)
    return bool(condition())


def memory_and_handles() -> tuple[float, int]:
    """The memory of this process in MB, and how many files, sockets, threads and the like it has open."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        *((name, ctypes.c_size_t) for name in (
                            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                            "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage"))]

        kernel, counters, handles = ctypes.WinDLL("kernel32"), Counters(), wintypes.DWORD()
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        me = wintypes.HANDLE(kernel.GetCurrentProcess())
        kernel.K32GetProcessMemoryInfo(me, ctypes.byref(counters), ctypes.sizeof(counters))
        kernel.GetProcessHandleCount(me, ctypes.byref(handles))
        return counters.PagefileUsage / 1e6, handles.value  # private memory: the working set comes and goes
    if sys.platform == "linux":
        with open("/proc/self/status", encoding="ascii") as f:
            data = next(line for line in f if line.startswith("RssAnon"))
        return int(data.split()[1]) / 1e3, len(os.listdir("/proc/self/fd"))
    pytest.skip("this system does not tell")


def run_python(code: str, *options: str, **env: str) -> subprocess.CompletedProcess:
    """A program of its own."""
    return subprocess.run([sys.executable, *options, "-c", code], capture_output=True, text=True, encoding="utf-8", timeout=120,
                          env={**os.environ, "PYTHONIOENCODING": "utf-8", **env})
