"""How many cores a program may really use, which can be fewer than the computer has."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def usable_cores() -> int:
    """What the system (taskset, the task manager of Windows) and the limits of a container leave to this program. More
    threads than that do not help each other, they wait for each other."""
    return max(1, int(min(_allowed(), _share())))


def _allowed() -> int:
    if sys.platform == "win32":
        import ctypes

        kernel, own, system = ctypes.WinDLL("kernel32"), ctypes.c_size_t(), ctypes.c_size_t()
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, *[ctypes.POINTER(ctypes.c_size_t)] * 2]
        if kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(), ctypes.byref(own), ctypes.byref(system)) and own.value:
            return own.value.bit_count()
    elif sys.platform == "linux":
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _share(limits: Path = Path("/sys/fs/cgroup"), mine: Path = Path("/proc/self/cgroup")) -> float:
    """The cores that a container on Linux may use, such as 1.5; without end if there is no limit."""
    def numbers(path: Path) -> list[float]:
        try:
            return [float(word.replace("max", "inf")) for word in path.read_text().split()]
        except (OSError, ValueError):
            return []

    try:
        group = next((line[3:].strip("/\n") for line in mine.read_text().splitlines() if line.startswith("0::")), "")
    except OSError:
        group = ""
    folder, found = limits / group, [float("inf")]
    for place in (folder, *folder.parents):
        if len(limit := numbers(place / "cpu.max")) == 2:
            found.append(limit[0] / limit[1])
        if place == limits:
            break
    quota, period = numbers(limits / "cpu/cpu.cfs_quota_us"), numbers(limits / "cpu/cpu.cfs_period_us")  # older systems
    if quota and period and quota[0] > 0:
        found.append(quota[0] / period[0])
    return min(found)
