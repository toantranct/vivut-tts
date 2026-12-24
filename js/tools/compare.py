"""Compare the JavaScript package with the Python package: python js/tools/compare.py CHECKPOINT.pt

Both read the texts of cases.json, and compare.mjs tells how much their sound differs (Node is needed). The
weights of the checkpoint are stored in 32 bits for this, so that only the text part and the arithmetic
differ. How 12 and 8 bits change the voice is another question.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT, TOOLS = Path(__file__).resolve().parents[2], Path(__file__).parent
sys.path[:0] = [str(TOOLS), str(ROOT), str(ROOT / "src")]

from build_model import ASSETS, build_model, build_voices  # noqa: E402

from vivut import ViVut  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    cases = json.loads((TOOLS / "cases.json").read_text(encoding="utf-8"))
    tts = ViVut()
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder)
        (out / "model.bin").write_bytes(build_model(args.checkpoint, "f32"))
        (out / "voices.bin").write_bytes(build_voices(ASSETS / "voices", "f32"))
        for n, case in enumerate(cases):
            audio = tts.speak(**case)
            audio.samples.tofile(out / f"{n}.f32")
            words = [[w.text, w.start, w.end] for w in audio.words]
            (out / f"{n}.json").write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
        return subprocess.run(["node", str(TOOLS / "compare.mjs"), str(out)], check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
