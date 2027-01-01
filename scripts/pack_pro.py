"""Make the files of ViVút Pro ready to be published: python scripts/pack_pro.py EXPORT_DIR OUT_DIR --sounds FILE [--address URL]

EXPORT_DIR is what the training writes: the reader in 8 bits, the mouth in 32, what else the program has to know
of them, and moods.json. FILE is sounds.npz with the laughs, sighs and breaths of the four voices, in the form that style.py
describes. As long as there is none, that of the light edition can stand in: then every voice laughs like the one of its sex and
region there. OUT_DIR gets what belongs into the repository on Hugging Face. src/vivut/pro.json gets the address, the sizes and the
SHA-256 of these files, and from then on the package takes no others.

The graphs are stored as ONNX Runtime optimizes them ("extended", which does not depend on the processor), so that this
work is not done again at every start. Only the voices of this edition are kept. That everything is still read and
spoken as before is checked here with a few texts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vivut.engine.files import MODEL  # noqa: E402
from vivut.engine.live_reader import LiveReader  # noqa: E402
from vivut.engine.onnx import PACKED  # noqa: E402
from vivut.engine.reader import ReaderBackend, find_graph  # noqa: E402
from vivut.voices import PRO  # noqa: E402

PLACES = ROOT / "src/vivut/pro.json"
TEXTS = ["Xin chào!", "Chiều nay team mình có meeting về deadline của project mới, see you there nhé.",
         "Khi trời vừa hửng sáng, những người dân trong làng đã thức dậy. Giá vé là 25.000 đồng, mở cửa từ 7h30 ngày 25/12.",
         "Could I have the bill, please? [vui] Chị ơi, tính tiền giúp em với ạ. [cười] Cảm ơn chị."]
STAND_IN = {"vf_mai_anh": "baotrang", "vm_duc_tri": "tiendat", "vf_kim_thanh": "kimoanh", "vm_adam": "giahuy"}


def pack_graph(source: Path, target: Path) -> None:
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    options.optimized_model_filepath = str(target)
    ort.InferenceSession(str(source), options, ["CPUExecutionProvider"])
    model = onnx.load(target)
    used = {node.domain for node in model.graph.node}
    for i in reversed(range(len(model.opset_import))):  # ONNX Runtime lists all that it knows
        if model.opset_import[i].domain not in used:
            del model.opset_import[i]
    # It also writes down the usual value of every attribute, and an older version refuses those of its own operators that
    # came later ("causal" of GroupQueryAttention). What the training did not write is not needed.
    nodes = onnx.load(source).graph.node
    kinds, written = {n.op_type for n in nodes}, {(n.op_type, a.name) for n in nodes for a in n.attribute}
    for node in model.graph.node:
        for i in reversed(range(len(node.attribute))):
            if node.domain and node.op_type in kinds and (node.op_type, node.attribute[i].name) not in written:
                del node.attribute[i]
    onnx.helper.set_model_props(model, {PACKED: f"by ONNX Runtime {ort.__version__}"})
    onnx.save(model, target)


def pack_sounds(source: Path, target: Path, voices: list[str]) -> bool:
    """The recordings of these voices, or those of the light edition under their names. Whether they are their own."""
    with np.load(source) as f:
        found = {name: f[name] for name in f.files}
    own = {name: x for name, x in found.items() if name.split("/")[0] in voices}
    lent = {f"{STAND_IN[voice]}/{sound}": x for name, x in found.items() for voice, _, sound in [name.partition("/")] if voice in STAND_IN}
    if missing := [v for v in voices if f"{v}/level" not in (own or lent)]:
        raise SystemExit(f"{source} has no recordings for {', '.join(missing)}")
    if len(own) == len(found):  # as it is: a new file would have another date in it, and so another SHA-256
        shutil.copyfile(source, target)
    else:
        np.savez_compressed(target, **{name: x for name, x in sorted((own or lent).items()) if name.split("/")[0] in voices})
    return bool(own)


def write_json(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, ensure_ascii=False, separators=(",", ":")) + "\n", "utf-8", newline="\n")


def difference(before: Path, after: Path) -> tuple[int, int, float]:
    """How many texts are read with other lengths, of how many, and the largest difference of a sample in the others."""
    a, b, other, count, worst = ReaderBackend(before), ReaderBackend(after), 0, 0, 0.0
    for voice in b.voices:  # the export has no recordings
        b.voices[voice] = b.voices[voice]._replace(recordings={})
    for voice in b.voices:
        for seed, text in enumerate(TEXTS):
            x, y = (np.concatenate(list(LiveReader(m, voice, seed=seed, markdown=False, whole=True).finish(text))) for m in (a, b))
            count += 1
            if len(x) != len(y):
                other += 1
            else:
                worst = max(worst, float(np.abs(x - y).max()))
    return other, count, worst


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--sounds", type=Path, default=MODEL / "voices/sounds.npz", help="sounds.npz (default: that of the light edition stands in)")
    parser.add_argument("--address", help="where the files will be, with a slash at the end (default: as it is in pro.json)")
    args = parser.parse_args(argv)
    if args.out.exists():
        shutil.rmtree(args.out)
    (args.out / "voices").mkdir(parents=True)
    for name in ("reader_encoder", "reader_step", "mouth"):
        pack_graph(find_graph(args.export, name), args.out / f"{name}.onnx")
    reader, mouth, vocab = (json.loads((args.export / f"{n}.json").read_text(encoding="utf-8")) for n in ("reader", "mouth", "vocab"))
    kept = [v for v in reader["voices"] if v in PRO and v in mouth["voices"]]
    # The place of a voice in the list is its number, so the others leave a hole.
    about = {k: reader[k] for k in ("voiceless", "noise", "draw", "cfg", "step", "knobs", "knob_scale", "knob_effect") if k in reader}
    write_json(args.out / "reader.json", {**about,
                                          "voices": [v if v in kept else None for v in reader["voices"]]})
    write_json(args.out / "mouth.json", {**{k: mouth[k] for k in ("english", "halo", "look", "step")},
                                         "voices": {v: {"file": f"{v}.bin", "dim": mouth["voices"][v]["dim"]} for v in kept}})
    write_json(args.out / "vocab.json", vocab)
    for voice in kept:
        shutil.copyfile(args.export / "voices" / mouth["voices"][voice]["file"], args.out / "voices" / f"{voice}.bin")
    write_json(args.out / "moods.json", json.loads((args.export / "moods.json").read_text(encoding="utf-8")))
    own = pack_sounds(args.sounds, args.out / "voices/sounds.npz", kept)
    other, count, worst = difference(args.export, args.out)
    if worst > 0.02 or other > count // 4:
        raise SystemExit(f"It does not sound the same any more: {other} of {count} texts have other lengths, the rest differs by up to {worst:.4f}")

    files = sorted(f for f in args.out.rglob("*") if f.is_file())
    known = {f.relative_to(args.out).as_posix(): {"bytes": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()} for f in files}
    address = args.address or json.loads(PLACES.read_text(encoding="utf-8"))["address"]
    lines = ",\n".join(f"  {json.dumps(name)}: {json.dumps(about)}" for name, about in known.items())
    PLACES.write_text(f'{{\n "address": {json.dumps(address)},\n "files": {{\n{lines}\n }}\n}}\n', "utf-8", newline="\n")
    print(f"{args.out}: {len(kept)} voices, {sum(a['bytes'] for a in known.values()) / 1e6:.1f} MB; {count - other} of {count} texts are read "
          f"with the same lengths, their sound differs by up to {worst:.6f}\n{PLACES} has the hashes for {address}")
    if not own:
        print("The laughs, sighs and breaths are those of the light edition. Do not publish this.")


if __name__ == "__main__":
    main()
