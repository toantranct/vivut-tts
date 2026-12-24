"""Put an exported model into the Python package: python scripts/pack_model.py EXPORT_DIR [--name vivut-1.0]

EXPORT_DIR is what training/export_onnx.py writes. The graph is stored in the form that ONNX Runtime makes of it
when it loads a model ("extended", which does not depend on the processor), so that this work is not done again
at every start. That the sound stays the same is checked here with a few sentences.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vivut.engine.files import MODEL, get_onnx_model_path, list_voices, read_index  # noqa: E402
from vivut.engine.onnx import PACKED, OnnxBackend  # noqa: E402

# What people want to know about a voice, and no training tells.
PEOPLE = {
    "vf_mai_anh": {"name": "Mai Anh", "gender": "female", "region": "north"},
    "vm_duc_tri": {"name": "Đức Trí", "gender": "male", "region": "north"},
    "vf_kim_thanh": {"name": "Kim Thanh", "gender": "female", "region": "south"},
    "vm_adam": {"name": "Adam", "gender": "male", "region": "south"},
}
TEXTS = ["Xin chào!", "Giá vé là 25.000 đồng, mở cửa từ 7h30 ngày 25/12. Mả mã mạ, bạn có hiểu không? " * 3]


def _are_durations(model: onnx.ModelProto, name: str) -> bool:
    """Whether a number inside the graph is what the tokens of a chunk last, in frames of 300 samples."""
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    probe.graph.output.append(onnx.helper.make_empty_tensor_value_info(name))
    session = ort.InferenceSession(probe.SerializeToString(), _quiet(), ["CPUExecutionProvider"])
    ids, feed = [0, 16, 43, 16, 43, 4, 0], {}
    for i in session.get_inputs():
        shape = [d if isinstance(d, int) else len(ids) for d in i.shape]
        feed[i.name] = np.zeros(shape, np.int64 if "int64" in i.type else np.float32)
    feed |= {"phoneme_chunk": np.array([ids]), "commit_len": np.array([len(ids)])}
    audio, *_, found = session.run(None, feed)
    return found.shape == (len(ids),) and np.issubdtype(found.dtype, np.integer) and audio.size == 300 * found.sum()


def _quiet() -> ort.SessionOptions:
    options = ort.SessionOptions()
    options.log_severity_level = 3
    return options


def pack_graph(source: Path, target: Path) -> None:
    options = _quiet()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    options.optimized_model_filepath = str(target)
    ort.InferenceSession(str(source), options, ["CPUExecutionProvider"])
    model = onnx.load(target)
    if not any(o.name == "frames" for o in model.graph.output):
        # How many frames every token lasts is known inside: one of the sums is over them. It tells where the words are.
        sums = [n.input[0] for n in model.graph.node if n.op_type == "CumSum"]
        durations = next((name for name in sums if _are_durations(model, name)), None)
        assert durations, "the durations of the tokens were not found: let the export give them as an output, frames"
        model.graph.node.append(onnx.helper.make_node("Identity", [durations], ["frames"]))
        model.graph.output.append(onnx.helper.make_tensor_value_info("frames", onnx.TensorProto.INT64, ["chunk_len"]))
        onnx.checker.check_model(model)
    onnx.helper.set_model_props(model, {PACKED: f"by ONNX Runtime {ort.__version__}"})
    onnx.save(model, target)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export", type=Path)
    parser.add_argument("--name", default="vivut-1.0")
    parser.add_argument("--out", type=Path, default=MODEL)
    args = parser.parse_args(argv)
    source, index = get_onnx_model_path("fp32", args.export), read_index(args.export)

    with tempfile.TemporaryDirectory() as folder:
        new = Path(folder) / "new"
        (new / "voices").mkdir(parents=True)
        pack_graph(source, new / f"{args.name}.onnx")
        vocab = json.loads((args.export / "vocab.json").read_text(encoding="utf-8"))
        (new / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, separators=(",", ":")) + "\n", "utf-8", newline="\n")
        lines = []
        for key, entry in index.items():
            about = {"id": entry["id"], **PEOPLE.get(key, {k: entry[k] for k in ("name", "gender", "region") if k in entry})}
            if any(entry.get("colour", ())):
                about["colour"] = entry["colour"]
            lines.append(f"  {json.dumps(key)}: {json.dumps(about, ensure_ascii=False)}")
            shutil.copyfile(args.export / "voices" / f"{key}.bin", new / "voices" / f"{key}.bin")
        (new / "voices" / "index.json").write_text("{\n" + ",\n".join(lines) + "\n}\n", "utf-8", newline="\n")
        if (args.export / "voices" / "sounds.npz").exists():
            shutil.copyfile(args.export / "voices" / "sounds.npz", new / "voices" / "sounds.npz")

        before, after = OnnxBackend(source, args.export / "vocab.json"), OnnxBackend(new / f"{args.name}.onnx", new / "vocab.json")
        assert before.controls == after.controls, "an optional input got lost"
        zeros = np.zeros((1, after.voice_dim), np.float32)
        audio, states = after._step([0, 16, 43, 16, 43, 0], 4, after._voice_input(zeros, 1.0), after._init_states())
        assert len(states["frames"]) == 4 and len(audio) == 300 * sum(states["frames"]), "these are no durations"
        worst = 0.0
        for voice in list_voices(new):
            for text in TEXTS:
                a, b = (x.synthesize(text, voice, voice_path=new / "voices" / f"{voice}.bin") for x in (before, after))
                worst = max(worst, float(np.abs(a - b).max()) if len(a) == len(b) else 1.0)
        assert worst < 0.01, "it does not sound the same any more"
        del before, after
        if args.out.exists():
            shutil.rmtree(args.out)
        shutil.copytree(new, args.out)
    size = sum(f.stat().st_size for f in args.out.rglob("*") if f.is_file())
    same = f"up to {worst:.6f}" if worst else "bit for bit"
    print(f"{args.out}: {len(list_voices(args.out))} voices, {size / 1e6:.1f} MB, the same sound {same}")


if __name__ == "__main__":
    main()
