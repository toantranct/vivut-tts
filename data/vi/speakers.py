"""Invented speakers: people who do not exist, each a speaker vector of 192 numbers from which VieNeu speaks.

A student that is to speak with any voice needs very many voices to learn from. Nobody has to be recorded for that:

    design    VoxCPM2 invents a voice that fits a description ("a man about 70 years old, hoarse and gravelly voice,
              southern Vietnamese accent") and reads one sentence with it. The speaker encoder of VieNeu turns the clip
              into the vector. Age, sex, region, timbre and pace are drawn so that rare voices are not rare here.
    mix       a point between two or three known vectors: presets of VieNeu, whose owners agreed, or designs
    preset    the presets themselves

    python -m data.vi.speakers design --count 480     # designs/jobs.jsonl, then data/vi/voxcpm_batch.py makes the clips
    python -m data.vi.speakers enroll                 # designs/vectors.npz
    python -m data.vi.speakers cast --work runs/vi/clone/work --designs 900 --mixes 500    # who reads what
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np

from data.vi.synthesize_vieneu import read_jsonl, write_jsonl

DIM = 192

# --- descriptions ------------------------------------------------------------------------------
# (weight, sex, age, what VoxCPM2 is told). Children, very old and very deep voices are rare in life, but a
# student that never heard them cannot follow a vector into these corners.
PEOPLE = (
    (3, "male", "child", "a little boy about 6 years old, childlike voice"),
    (3, "female", "child", "a little girl about 6 years old, childlike voice"),
    (3, "male", "child", "a boy about 11 years old, child voice"),
    (3, "female", "child", "a girl about 11 years old, child voice"),
    (5, "male", "teen", "a teenage boy about 16 years old"),
    (5, "female", "teen", "a teenage girl about 16 years old"),
    (14, "male", "young", "a young man in his twenties"),
    (14, "female", "young", "a young woman in her twenties"),
    (9, "male", "adult", "a man about 40 years old"),
    (9, "female", "adult", "a woman about 40 years old"),
    (6, "male", "middle-aged", "a middle-aged man about 55 years old"),
    (6, "female", "middle-aged", "a middle-aged woman about 55 years old"),
    (7, "male", "old", "an old man about 75 years old, elderly voice"),
    (7, "female", "old", "an old woman about 75 years old, elderly voice"),
)
TIMBRES = {
    "child": ("high and thin", "bright and clear", "soft and small", "slightly hoarse", "nasal", "sweet", "loud and lively"),
    "male": ("deep and low", "very deep, booming bass", "warm and full", "bright and clear", "high and thin",
             "hoarse and raspy", "rough and gravelly", "soft and breathy", "nasal", "smooth and resonant",
             "husky", "dry and flat", "strong and loud", "gentle and light", "creaky"),
    "female": ("low and deep", "warm and full", "bright and clear", "very high and thin", "hoarse and raspy",
               "husky", "soft and breathy", "nasal", "sweet and light", "smooth and mellow", "dry and flat",
               "strong and loud", "sharp and piercing", "creaky", "rich and mature"),
}
REGIONS = {"Bắc": "northern Vietnamese accent from Hanoi", "Nam": "southern Vietnamese accent from Saigon"}
MANNERS = ("", "", "", "speaking slowly", "speaking fast", "calm", "energetic", "relaxed, natural conversation",
           "reading the news", "telling a story")
SYLLABLES = (16, 19)  # of the sentence: 4 to 7 seconds, enough for the speaker encoder


def describe(rng: np.random.Generator) -> dict:
    """One invented person, and the words for VoxCPM2."""
    weight = np.array([p[0] for p in PEOPLE], float)
    _, gender, age, person = PEOPLE[rng.choice(len(PEOPLE), p=weight / weight.sum())]
    kinds = TIMBRES["child" if age == "child" else gender]
    timbre = kinds[rng.integers(len(kinds))]
    region = list(REGIONS)[rng.integers(len(REGIONS))]
    manner = MANNERS[rng.integers(len(MANNERS))]
    words = ", ".join(x for x in (person, f"{timbre} voice", REGIONS[region], manner) if x)
    return {"gender": gender, "age": age, "timbre": timbre, "region": region, "manner": manner, "description": words}


def enrolment_lines(corpus: list[dict], count: int = 64) -> list[dict]:
    """Statements of everyday words, all about as long. The voice should not depend on the words, so there are many."""
    from data.vi.qc_asr import is_vietnamese, words

    fit = [r for r in corpus if r["split"] == "train" and SYLLABLES[0] <= r["n_syll"] <= SYLLABLES[1]
           and r["ipa"].endswith(".") and r["source"] in ("tatoeba", "wikipedia") and all(map(is_vietnamese, words(r["ipa"])))]
    return sorted(fit, key=lambda r: zlib.crc32(r["id"].encode()))[:count]


def design_jobs(lines: list[dict], count: int, seed: int = 0, first: int = 0) -> list[dict]:
    """Jobs for voxcpm_batch without a clip to clone. Number i is always the same person."""
    out = []
    for i in range(first, first + count):
        rng = np.random.default_rng([seed, i])
        person, line = describe(rng), lines[rng.integers(len(lines))]
        out.append({"id": f"d{i:04d}", "text": f"({person['description']}){line['norm']}", "wav": "",
                    "seed": int(rng.integers(1 << 31)), "path": f"d{i:04d}.wav", "line": line["id"], **person})
    return out


def design(args: argparse.Namespace) -> None:
    folder = args.work_designs
    folder.mkdir(parents=True, exist_ok=True)
    jobs = design_jobs(enrolment_lines(read_jsonl(args.corpora[0])), args.count)
    # Clips of the same length in a batch end together.
    write_jsonl(folder / "jobs.jsonl", sorted(jobs, key=lambda j: ("slowly" in j["manner"], len(j["text"]))))
    print(f"{len(jobs)} invented voices in {folder / 'jobs.jsonl'}")


# --- vectors -----------------------------------------------------------------------------------


def encoder(threads: int = 1):
    """The speaker encoder of VieNeu, 28 MB, the one that a cloned clip goes through as well."""
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from vieneu._v3_turbo_engine.speaker.onnx_extractor import OnnxSpeakerEncoder

    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return OnnxSpeakerEncoder(hf_hub_download("pnnbao-ump/VieNeu-TTS-v3-Turbo", "speaker_encoder.onnx"),
                              sess_options=options)


def enroll_files(paths: list[Path], workers: int = 8) -> np.ndarray:
    """[files, 192]"""
    from concurrent.futures import ThreadPoolExecutor

    import soundfile as sf

    model = encoder()

    def one(path: Path) -> np.ndarray:
        x, sr = sf.read(str(path), dtype="float32")
        return model.embed(x if x.ndim == 1 else x.mean(1), sr)

    with ThreadPoolExecutor(workers) as pool:
        return np.array(list(pool.map(one, paths)), np.float32)


def enroll(args: argparse.Namespace) -> None:
    folder = args.work_designs
    known = dict(np.load(folder / "vectors.npz")) if (folder / "vectors.npz").exists() else {}
    made = {r["id"] for r in read_jsonl(folder / "made.jsonl")}
    new = [j for j in read_jsonl(folder / "jobs.jsonl") if j["id"] in made and j["id"] not in known]
    if new:
        known |= dict(zip([j["id"] for j in new], enroll_files([folder / j["path"] for j in new], args.workers)))
        np.savez(folder / "vectors.npz", **known)
    print(f"{len(known)} vectors, {len(new)} of them new")


def presets() -> dict[str, dict]:
    """{name: {"vector", "codes", "gender", "region"}} of the voices that VieNeu comes with."""
    import vieneu

    path = Path(vieneu.__file__).with_name("assets") / "voices_v3_turbo.json"
    rows = json.loads(path.read_text(encoding="utf-8"))["presets"]
    return {n: {"vector": np.array(r["speaker_emb"], np.float32), "codes": r["codes"], "gender": r["gender"],
                "region": r["region"]} for n, r in rows.items()}


# --- between voices ----------------------------------------------------------------------------
LENGTH = 13.0  # of the vectors that the teacher gets, that of a usual clip. From 10 on it hardly matters, because the
# first layer of the teacher normalizes what it makes of the vector (cosine 0.999 between the lengths 10 and 13).


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def mixed(parts: np.ndarray, shares: np.ndarray, middle: np.ndarray) -> np.ndarray:
    """A voice between others. The mean of two vectors is closer to the middle of all voices than a real voice ever
    is: more average, and so would be everything a student learns from it. So the parts away from the middle are
    added with shares whose squares add up to 1, which keeps their usual size."""
    shares = np.asarray(shares, float) / np.linalg.norm(shares)
    return unit(middle + shares @ (unit(parts) - middle)) * LENGTH


def mixtures(known: dict[str, np.ndarray], count: int, middle: np.ndarray, sex: dict[str, str] | None = None,
             seed: int = 0) -> list[dict]:
    """``count`` voices between two known ones, every fourth between three. With ``sex`` three quarters of them are
    between voices of the same sex."""
    names = sorted(known)
    out = []
    for i in range(count):
        rng = np.random.default_rng([seed, i])
        who = [names[rng.integers(len(names))]]
        same = sex is not None and rng.random() < 0.75
        others = [n for n in names if n != who[0] and (not same or sex[n] == sex[who[0]])]
        who += [others[k] for k in rng.choice(len(others), 2 if i % 4 == 3 else 1, replace=False)]
        # Between a fifth and four fifths of the way: nobody gets a near copy of one of them.
        shares = np.sqrt(rng.dirichlet([4.0] * len(who)))
        out.append({"id": f"m{i:04d}", "parts": who, "shares": [round(float(x), 3) for x in shares],
                    "vector": mixed(np.array([known[w] for w in who]), shares, middle).astype(np.float32)})
    return out


def farthest_first(x: np.ndarray, count: int, start: list[int] = (), allowed: np.ndarray | None = None) -> list[int]:
    """Rows of unit vectors, each time the one that is least like all chosen ones."""
    chosen = list(start)
    near = (x @ x[chosen].T).max(1) if chosen else np.full(len(x), -1.0)
    out: list[int] = []
    open_ = np.ones(len(x), bool) if allowed is None else np.array(allowed, bool)
    open_[chosen] = False
    while len(out) < count and open_.any():
        k = int(np.argmin(np.where(open_, near, np.inf)))
        out.append(k)
        open_[k] = False
        near = np.maximum(near, x @ x[k])
    return out


# --- who takes part ----------------------------------------------------------------------------
# Nobody is trained on them, and no mixture for the training has a part of them. Both sexes, all regions.
HELD_PRESETS = {"Adam bựa": "test", "Trúc Ly": "test", "Thùy Dung": "test", "Minh Triết": "test", "Quang Sơn": "test",
                "Ngọc Trân": "test", "Thanh Bình": "val", "Thục Đoan": "val"}
HELD_SHARE = {"design": (0.055, 0.02), "mix": (0.09, 0.03)}  # for the test, and to look at during the training


def held_out(origin: str, name: str) -> str:
    """"test", "val" or "" (to be trained on). It depends on nothing but the name, so that a speaker that is held
    out stays so when others are added."""
    if origin == "preset":
        return HELD_PRESETS.get(name, "")
    test, val = HELD_SHARE[origin]
    at = zlib.crc32(f"held out/{name}".encode()) / 2**32
    return "test" if at < test else "val" if at < test + val else ""


def candidates(args: argparse.Namespace) -> list[dict]:
    """Presets, designs and mixtures as rows with "vector". Of the designs those are taken that differ most from the
    presets and from each other; the held-out ones are chosen first, so that they stay when more join."""
    rows = []
    for name, p in presets().items():
        rows.append({"id": name, "origin": "preset", "gender": p["gender"], "region": p["region"], "description": name,
                     "vector": unit(p["vector"]) * LENGTH})
    folder = args.work_designs
    vectors = dict(np.load(folder / "vectors.npz")) if (folder / "vectors.npz").exists() else {}
    jobs = [j for j in read_jsonl(folder / "jobs.jsonl") if j["id"] in vectors]
    x = unit(np.array([r["vector"] for r in rows] + [vectors[j["id"]] for j in jobs]))
    middle, n = x.mean(0), len(rows)
    held = np.array([False] * n + [bool(held_out("design", j["id"])) for j in jobs])
    first = farthest_first(x, args.held_designs, list(range(n)), held)
    chosen = first + farthest_first(x, args.designs, [*range(n), *first], ~held)
    for k in sorted(chosen):
        j = jobs[k - n]
        rows.append({"id": j["id"], "origin": "design", **{f: j[f] for f in ("gender", "region", "age", "timbre", "manner", "description")},
                     "vector": x[k] * LENGTH})
    for r in rows:
        r["held_out"] = held_out(r["origin"], r["id"])
    known, kind = {r["id"]: r["vector"] for r in rows if not r["held_out"]}, {r["id"]: r for r in rows}
    wanted = {True: args.held_mixes, False: args.mixes}
    for m in mixtures(known, 20 * sum(wanted.values()), middle, {k: r["gender"] for k, r in kind.items()}):
        part = held_out("mix", m["id"])
        if wanted[bool(part)] == 0:
            continue
        wanted[bool(part)] -= 1
        sex = {kind[w]["gender"] for w in m["parts"]}
        rows.append({"id": m["id"], "origin": "mix", "gender": sex.pop() if len(sex) == 1 else "between", "region": "",
                     "parts": m["parts"], "shares": m["shares"], "vector": m["vector"], "held_out": part,
                     "description": " + ".join(f"{a:.2f} {w}" for a, w in zip(m["shares"], m["parts"]))})
    return rows


# Everybody reads these: ngã against hỏi, -n against -ng, r against d and gi.
COMMON = ("Những người bạn cũ vẫn kể lại chuyện đã xảy ra năm đó.", "Rõ ràng cả nhà rất muốn ăn cơm ngoài sân mỗi buổi tối.")


def corpus_rows(texts: list[str], prefix: str, source: str) -> list[dict]:
    from vivut.text.textnorm_vi import normalize_vi, phonemize_vi
    from data.vi.qc_asr import text_size

    out = []
    for i, text in enumerate(texts):
        norm = normalize_vi(text)
        ipa = phonemize_vi(norm)
        out.append({"id": f"{prefix}_{i}", "text": text, "norm": norm, "ipa": ipa, "n_syll": text_size(ipa)[0], "source": source})
    return out


def cast(args: argparse.Namespace) -> None:
    """work/speakers.npy, speakers.jsonl and lines.jsonl for data.vi.clone_takes."""
    from data.vi.clone_text import Lines, lines_of

    rows = candidates(args)
    corpus = [r for p in args.corpora for r in read_jsonl(p)]
    kinds = ("wikipedia", "tatoeba", "practical", "coverage", "conversation", "talk", "ending")
    seen = Lines([r for r in corpus if r["split"] == "train" and r["source"] in kinds])
    talk = [json.loads(x)["text"] for x in args.heldout_talk.read_text(encoding="utf-8").splitlines() if x.strip()]
    unseen = Lines([r for r in corpus if r["split"] in ("val", "test")] + corpus_rows(talk, "heldtalk", "talk"))
    common = corpus_rows(list(COMMON), "common", "common")
    lines = []
    for k, r in enumerate(rows):
        name, split = f"s{k + 1:04d}", r["held_out"] or "train"
        own = (unseen if r["held_out"] else seen).draw(name, args.scale)
        lines += lines_of(name, common, split, 1, "common") + lines_of(name, own, split, 1)
        r["name"] = name
    args.work.mkdir(parents=True, exist_ok=True)
    np.save(args.work / "speakers.npy", np.array([r["vector"] for r in rows], np.float32))
    write_jsonl(args.work / "speakers.jsonl", [
        {"name": r["name"], "row": k, "origin": r["origin"], "gender": r["gender"], "description": r["description"],
         "held_out": bool(r["held_out"]), "part": r["held_out"] or "train", "from": r["id"],
         **{f: r[f] for f in ("region", "age", "timbre", "manner", "parts", "shares") if r.get(f)}} for k, r in enumerate(rows)])
    write_jsonl(args.work / "lines.jsonl", lines)
    count = {(r["origin"], r["held_out"] or "train"): 0 for r in rows}
    for r in rows:
        count[r["origin"], r["held_out"] or "train"] += 1
    print(f"{len(rows)} speakers {count}, {len(lines)} lines, {sum(r['n_syll'] for r in lines) / 4.5 / 3600:.1f} h or so")


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Speaker vectors of people who do not exist")
    ap.add_argument("step", choices=["design", "enroll", "cast"])
    ap.add_argument("--work-designs", type=Path, default=Path("runs/vi/clone/designs"), help="the clips of VoxCPM2")
    ap.add_argument("--work", type=Path, default=Path("runs/vi/clone/work"), help="cast: where the takes will be made")
    ap.add_argument("--corpora", type=Path, nargs="+",
                    default=[Path("runs/vi/corpus/corpus.jsonl"), Path("runs/vi/round2/corpus/corpus.jsonl")])
    ap.add_argument("--heldout-talk", type=Path, default=Path("data/vi/heldout_talk.jsonl"))
    ap.add_argument("--count", type=int, default=480, help="design: this many voices, d0000 and on")
    ap.add_argument("--designs", type=int, default=60, help="cast: so many of them take part")
    ap.add_argument("--mixes", type=int, default=40, help="cast: and so many voices between others")
    ap.add_argument("--held-designs", type=int, default=12, help="cast: designs that nobody is trained on, besides")
    ap.add_argument("--held-mixes", type=int, default=8)
    ap.add_argument("--scale", type=float, default=1.0, help="cast: more or fewer lines than clone_text.LENGTHS")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    {"design": design, "enroll": enroll, "cast": cast}[args.step](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
