"""How many cores a program may use."""
from __future__ import annotations

import subprocess
import sys

import pytest

from vivut.engine.cores import _share, usable_cores

ONE_CORE = """
import os, sys
if sys.platform == "win32":
    import ctypes
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    assert kernel.SetProcessAffinityMask(ctypes.c_void_p(kernel.GetCurrentProcess()), ctypes.c_size_t(1))
else:
    os.sched_setaffinity(0, [min(os.sched_getaffinity(0))])
from vivut import ViVut
from vivut.engine.cores import usable_cores
print(usable_cores(), ViVut(threads=4)._engine._options[1], ViVut()._engine._options[1])
"""


@pytest.mark.skipif(sys.platform not in ("win32", "linux"), reason="this system does not bind programs to cores")
def test_a_program_that_may_use_one_core():
    """Four threads on one core are three to five times slower than one."""
    done = subprocess.run([sys.executable, "-c", ONE_CORE], capture_output=True, text=True, timeout=60)
    assert done.stdout.split() == ["1", "1", "1"], done.stderr
    assert usable_cores() >= 1


@pytest.mark.parametrize(("files", "group", "cores"), [
    ({}, "", float("inf")),
    ({"cpu.max": "max 100000\n"}, "0::/\n", float("inf")),
    ({"cpu.max": "150000 100000\n"}, "0::/\n", 1.5),
    ({"a/cpu.max": "200000 100000\n", "a/b/cpu.max": "max 100000\n"}, "0::/a/b\n", 2.0),  # the limit of a folder above counts, too
    ({"cpu/cpu.cfs_quota_us": "50000\n", "cpu/cpu.cfs_period_us": "100000\n"}, "4:cpu:/x\n", 0.5),
    ({"cpu/cpu.cfs_quota_us": "-1\n", "cpu/cpu.cfs_period_us": "100000\n"}, "4:cpu:/x\n", float("inf")),
    ({"cpu.max": "broken"}, "0::/\n", float("inf")),
])
def test_the_share_of_a_container(tmp_path, files, group, cores):
    limits, mine = tmp_path / "limits", tmp_path / "mine"
    mine.write_text(group)
    for name, content in files.items():
        (limits / name).parent.mkdir(parents=True, exist_ok=True)
        (limits / name).write_text(content)
    assert _share(limits, mine) == cores
