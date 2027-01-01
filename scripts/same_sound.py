"""Does the light edition still sound as in another version? python scripts/same_sound.py GIT_REF [--texts FILE] [--every N]

Both versions read the same texts on this computer: whole, as a stream, and piece by piece as from a language model, with
all voices, speeds, pitches, pauses, moods, laughs and breaths. For a text that both read with the same tokens, every sample has to
be the same. Where the tokens differ, the rules for reading have changed: these texts are counted, and listed with --show.

GIT_REF is a tag, a branch or a commit, such as v1.0.1. A folder that has the package of another version will do, too. The texts are the
development part of the text benchmark and some with tags; FILE has one text in each line.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
import tempfile
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAGGED = [
    "[vui] Chào bạn! [cười] Lâu quá rồi mới gặp.", "Hít vào thật sâu [nghỉ 2s] rồi thở ra. [thở dài] Thôi, về nhé.",
    "**Lưu ý:** uống _nước_ [đủ](https://a.vn).\n\n- Phở\n- Bún chả\n\n[buồn] Hết rồi.", "Vâng", "...", "😊", "Ở TP. HCM, TS. Lan (45 tuổi) mua 2,95 tỷ đồng.",
    "Khi trời vừa hửng sáng, những người dân trong làng đã thức dậy, chuẩn bị đồ ăn cho gia đình rồi cùng nhau ra đồng gặt lúa vì năm nay "
    "thời tiết thuận lợi nên ai cũng mong có một vụ mùa bội thu, đủ để trả hết nợ, sửa lại mái nhà đã cũ, và cho các con được đi học.",
]
READ = """
import hashlib, json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from vivut import ViVut, __version__
from vivut.engine.files import get_vocab_path
from vivut.text.split import split_vi_text
texts, tts, out = json.load(sys.stdin), ViVut(), []
moods = tts.voice.moods
def digest(chunks):
    h = hashlib.sha256()
    for c in chunks: h.update(np.asarray(c, "<f4").tobytes())
    return h.hexdigest()[:16]
for n, text in enumerate(texts):
    voice = tts.voices[n % len(tts.voices)]
    how = [{}, {"speed": 1.3}, {"pitch": 2}, {"phrasing": 0}, {"breaths": True}, {"mood": moods[n % len(moods)], "strength": 1.2} if moods else {}, {"speed": 0.8, "phrasing": 1.0}][n % 7]
    pieces = [text[i : i + 5] for i in range(0, len(text), 5)]
    audio, live = tts.speak(text, voice=voice, **how), tts.live(voice=voice, **how)
    parts = [c for p in pieces for c in live.feed(p)] + list(live.finish())
    tokens = [[p.start, p.stop, *p.ids] for p in split_vi_text(text, get_vocab_path(), "vf_mai_anh", None)]
    out.append([hashlib.sha256(json.dumps(tokens).encode()).hexdigest()[:16], digest([audio.samples]), digest(tts.stream(text, voice=voice, **how)), digest(parts),
                json.dumps([(w.text, round(w.start, 4), round(w.end, 4)) for w in audio.words]), live.heard(live.made // 2)])
print(json.dumps([__version__, out]))
"""


def read(source: Path, texts: list[str]) -> tuple[str, list[list]]:
    done = subprocess.run([sys.executable, "-B", "-c", READ, str(source)], input=json.dumps(texts), capture_output=True, text=True, encoding="utf-8", check=False)
    if done.returncode:
        raise SystemExit(done.stderr)
    version, rows = json.loads(done.stdout.splitlines()[-1])
    return version, rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("other", help="tag, branch, commit or folder")
    parser.add_argument("--texts", type=Path)
    parser.add_argument("--every", type=int, default=1, metavar="N", help="only every Nth text")
    parser.add_argument("--show", action="store_true", help="list the texts that are read with other tokens")
    args = parser.parse_args(argv)
    if args.texts:
        texts = args.texts.read_text(encoding="utf-8").splitlines()
    else:
        rows = (ROOT / "benchmarks/text/dev.jsonl").read_text(encoding="utf-8").splitlines()
        texts = [json.loads(row)["text"] for row in rows] + TAGGED * 7
    texts = [t for t in texts if t.strip()][:: args.every]
    with tempfile.TemporaryDirectory() as folder:
        source = Path(args.other)
        if not (source / "vivut").is_dir():
            data = subprocess.run(["git", "-C", str(ROOT), "archive", args.other, "src/vivut"], capture_output=True, check=True).stdout
            with tarfile.open(fileobj=BytesIO(data)) as archive:
                archive.extractall(folder, filter="data")
            source = Path(folder) / "src"
        (old, before), (new, after) = read(source, texts), read(ROOT / "src", texts)
    others = [t for t, a, b in zip(texts, before, after) if a[0] != b[0]]
    wrong = [(t, [name for name, x, y in zip(("whole", "stream", "live", "words", "heard"), a[1:], b[1:]) if x != y])
             for t, a, b in zip(texts, before, after) if a[0] == b[0] and a != b]
    print(f"{len(texts)} texts, version {old} against {new} here: {len(others)} are read with other tokens, "
          f"{len(texts) - len(others) - len(wrong)} have the same sound bit for bit, {len(wrong)} have another one")
    for text in others if args.show else ():
        print("  other tokens:", text[:120])
    for text, ways in wrong[:20]:
        print(f"  ANOTHER SOUND ({', '.join(ways)}):", text[:120])
    return bool(wrong)


if __name__ == "__main__":
    raise SystemExit(main())
