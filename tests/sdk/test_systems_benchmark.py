"""The comparison with other systems still runs. Here with ViVút alone, so nothing is installed or downloaded."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PROGRAM = Path(__file__).parents[2] / "benchmarks/speed/systems.py"


def compare(folder: Path, *names: str) -> tuple[subprocess.CompletedProcess[str], dict]:
    use = [part for name in names for part in ("--use", f"{name}={sys.executable}")]
    command = [sys.executable, str(PROGRAM), "--only", *names, "--rounds", "1", "--environments", str(folder), *use]
    done = subprocess.run(
        [*command, "--json", str(folder / "numbers.json")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
    )
    return done, json.loads((folder / "numbers.json").read_text(encoding="utf-8"))


def test_it_measures(tmp_path: Path) -> None:
    done, numbers = compare(tmp_path, "vivut")
    assert done.returncode == 0, done.stderr
    (one,) = numbers["systems"]
    assert one["times_real_time"] > 1 and 0 < one["first_sound_ms"] < 5000 and one["memory_mb"] > 20 and one["streams"]
    assert "| ViVút, Python |" in done.stdout and not numbers["missing"]


def test_who_is_missing_is_named(tmp_path: Path) -> None:
    done, numbers = compare(tmp_path, "sanotts")  # this Python does not have it
    assert done.returncode == 0 and not numbers["systems"]
    assert "sanotts" in numbers["missing"][0]["reason"] and "Not measured: sanoTTS vi" in done.stdout
