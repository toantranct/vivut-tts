"""Are the moods of a voice audible, is it still the same person, and are the words still clear?

    python -m training.vi.evaluate_moods report --teacher runs/vi/moods/takes \\
        --out runs/vi/moods/report
    python -m training.vi.evaluate_moods render --export runs/vi/moods/export \\
        --texts runs/vi/moods/corpus/heldout.jsonl --out runs/vi/moods/ours
    python -m training.vi.evaluate_moods report --teacher runs/vi/moods/takes \\
        --ours runs/vi/moods/ours --out runs/vi/moods/report
    python -m training.vi.evaluate_moods page --clips runs/vi/moods/takes --out runs/vi/moods/listen

report  MOODS.md and moods.json. Everything runs on the CPU; ``--device cuda`` adds PhoWhisper.
        What the models heard is kept in ``--cache`` under the hash of the audio.
render  our model reads every text neutrally and in its mood, and texts with neutral words in every
        mood that has a voice file: there the words give nothing away.
page    a blind test for a person, one file that works by double click: name the mood of a
        sentence, then choose the more natural one of two readings. It has a version of about
        5 minutes, says how many right answers are needed to beat luck, and merges the results
        that several people send back.

A folder of clips has a manifest, clips.jsonl, metadata.jsonl or rows.json, with "voice", "text",
"mood" (missing = neutral; "vf_mai_anh-vui" as the voice works too) and the audio file in
"audio_path", "file" or <id>.wav. Several clips with the same voice, mood and text are takes.
Where a picked.jsonl lies beside the manifest, only the picked takes are judged, and all of them
are used to see how much two readings differ.

A mood is always compared with neutral speech of the same voice and the same text, so the folders
of ``--teacher`` together need neutral readings of the mood texts. judge.pt takes a higher voice
for wrong tones: before it counts them, every clip is brought to the pitch of its neutral reading
(``calm_pitch``). An increase below ``mood_report.DOUBT`` points may still be the measure itself.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
import zlib
from pathlib import Path

import numpy as np

from vivut.text.textnorm_vi import phonemize_vi, text_to_vi_ids
from training.vi import eval_metrics as metrics
from training.vi import mood_metrics as moods
from training.vi.benchmark_systems import ROOT, load_voices, read_jsonl, write_jsonl
from training.vi.eval_metrics import FS, difference, estimate
from training.vi.evaluate import Cache, asr_key, asr_tag, audio_key, load_audio, save_wav
from training.vi.mood_metrics import FEATURES, HEARD, MOODS, NEUTRAL

MANIFESTS = ("clips.jsonl", "metadata.jsonl", "rows.json")
ZIPFORMER = ROOT / "runs" / "vi" / "asr" / "zipformer-30m"  # CC BY-NC-ND: for tests only
PHOWHISPER = ROOT / "runs" / "vi" / "asr" / "phowhisper-medium-ct2"
ROLES = ("onset", "nucleus", "coda", "tone")
TONES = ("ngang", "huyen", "sac", "hoi", "nga", "nang")
VERSION = 1  # of the acoustic numbers in the cache


# -- clips --------------------------------------------------------------------------------
def mood_name(name: str | None) -> str:
    """"Ân cần", "3_an_can", None -> the file name of the mood."""
    plain = unicodedata.normalize("NFD", (name or "").replace("đ", "d").lower())
    plain = "".join(c for c in plain if not unicodedata.combining(c))
    plain = re.sub(r"[\s-]+", "_", re.sub(r"^\d+_", "", plain.strip()))
    if plain in ("", NEUTRAL, "binh_thuong"):
        return NEUTRAL
    for mood in MOODS:
        if plain == mood or plain.startswith(f"{mood}_"):  # "buc_minh"
            return mood
    raise ValueError(f"unknown mood {name!r}; known: {', '.join(MOODS)}")


def load_clips(folder: Path) -> list[dict]:
    """[{"id", "voice", "mood", "text", "sid", "path", "picked"}] of a folder. Clips with the same
    words have the same ``sid``."""
    manifest = next((folder / m for m in MANIFESTS if (folder / m).exists()), None)
    if manifest is None:
        raise SystemExit(f"{folder} has none of {', '.join(MANIFESTS)}")
    rows = (json.loads(manifest.read_text(encoding="utf-8")) if manifest.suffix == ".json"
            else read_jsonl(manifest))
    chosen = folder / "picked.jsonl"
    picked = {r["id"] for r in read_jsonl(chosen)} if chosen.exists() else None
    out = []
    for r in rows:
        voice, _, mood = r["voice"].partition("-")
        text = " ".join(re.sub(r"\[[^\]]*\]", " ", r["text"]).split())  # without tags
        name = r.get("audio_path") or r.get("file") or f"{r['id']}.wav"
        clip = {"id": r.get("id") or Path(name).stem, "voice": voice, "text": text,
                "mood": mood_name(mood or r.get("mood", r.get("style"))),
                "sid": f"{zlib.crc32(text.lower().encode()):08x}", "path": folder / name}
        clip["picked"] = picked is None or clip["id"] in picked
        out.append(clip)
    return out


def number_takes(rows: list[dict]) -> list[dict]:
    """The rows with "take": 0, 1, ... among those with the same voice, mood and words."""
    count: dict[tuple, int] = {}
    out = []
    for r in rows:
        key = (r["voice"], r["mood"], r["sid"])
        count[key] = count.get(key, -1) + 1
        out.append({**r, "take": count[key]})
    return out


def choose(rows: list[dict], limit: int) -> list[dict]:
    """Up to ``limit`` sentences per voice and mood, first those read in most moods, and all
    neutral readings of them, at most three takes each.

    Other neutral sentences only as long as the mood sentences: in a single word nobody sounds
    like himself, and every recognizer is worse at it.
    """
    def words(r: dict) -> int:
        return len(r["text"].split())

    lengths = [words(r) for r in rows if r["mood"] != NEUTRAL]
    felt = {(r["voice"], r["sid"]) for r in rows if r["mood"] != NEUTRAL}
    if lengths:
        rows = [r for r in rows if min(lengths) <= words(r) <= max(lengths)
                or (r["voice"], r["sid"]) in felt]
    read: dict[tuple, set] = {}
    for r in rows:
        read.setdefault((r["voice"], r["sid"]), set()).add(r["mood"])
    order = sorted(read, key=lambda k: (-len(read[k]), zlib.crc32("/".join(k).encode())))
    keep: dict[tuple, set] = {}
    for voice, sid in order:
        for mood in read[voice, sid]:
            own = keep.setdefault((voice, mood), set())
            partner = mood == NEUTRAL and len(read[voice, sid]) > 1
            if len(own) < limit or partner:
                own.add(sid)
    mine = [r for r in rows if r["sid"] in keep[r["voice"], r["mood"]] and r["path"].exists()]
    mine = number_takes(sorted(mine, key=lambda r: not r["picked"]))  # picked takes first
    return [r for r in mine if r["take"] < 3]


# -- what the models hear -------------------------------------------------------------------
def pitch_contours(rows: list[dict], cache: Cache, device: str) -> None:
    """Coarse F0 of every clip, with the search range of the whole voice, moods included."""
    from data.vi.f0 import WIDE_RANGE, Tracker, voice_range

    todo = [r for r in rows if f"f0:{r['key']}" not in cache.rows]
    if not todo:
        return
    track = Tracker(device)
    for voice in dict.fromkeys(r["voice"] for r in todo):
        some = [r for r in rows if r["voice"] == voice][:: max(1, len(rows) // 200)]
        limits = voice_range(np.concatenate([track([load_audio(r)], *WIDE_RANGE)[0] for r in some]))
        for r in (r for r in todo if r["voice"] == voice):
            f0 = track([load_audio(r)], *limits)[0]
            cache.add(f"f0:{r['key']}", [round(float(v), 1) for v in f0])


def acoustics(rows: list[dict], cache: Cache) -> None:
    from data.vi.f0 import refine_f0

    for r in rows:
        name = f"mood{VERSION}:{r['key']}"
        if name in cache.rows:
            continue
        x = load_audio(r)
        f0 = refine_f0(x, np.array(cache.rows[f"f0:{r['key']}"]))
        out = moods.profile(x, f0, len(metrics._syllables(r["ipa"])))
        cache.add(name, out and {k: round(v, 3) for k, v in out.items()})


def transcripts(rows: list[dict], models: list[str], cache: Cache, device: str) -> None:
    import soxr

    for model in models:
        todo = [r for r in rows if asr_key(model, r["key"], None) not in cache.rows]
        if not todo:
            continue
        if (Path(model) / "encoder.int8.onnx").exists():
            from data.vi.zipformer import Zipformer

            hear = Zipformer(Path(model))
            for r in todo:
                text = hear(soxr.resample(load_audio(r), FS, 16000).astype(np.float32))
                cache.add(asr_key(model, r["key"], None), text)
            continue
        from data.vi.asr import Transcriber

        hear = Transcriber(model, device, "int8_float16" if device == "cuda" else "int8")
        for i in range(0, len(todo), 64):
            part = todo[i : i + 64]
            for r, text in zip(part, hear([load_audio(r) for r in part])):
                cache.add(asr_key(model, r["key"], None), text)


def judge_sounds(rows: list[dict], path: Path, vocab: dict, cache: Cache, device: str) -> None:
    from training.vi.recognizer import load_recognizer

    model = load_recognizer(path, device)
    if model.role != "judge":
        raise SystemExit(f"{path} is a recognizer that chose or trained with this speech.")
    for r in rows:
        if f"judge:{r['key']}" not in cache.rows:
            ids = np.array(text_to_vi_ids(r["text"], vocab)[0], dtype=np.int64)
            cache.add(f"judge:{r['key']}", metrics.judge_clip(model, load_audio(r), ids))


def calm_pitch(rows: list[dict]) -> dict[int, tuple[float, float]]:
    """{row number: (semitones, factor of the range)} that bring a mood clip to the pitch of the
    neutral reading of the same words by the same voice; (0, 1) for neutral clips.

    A wider range is narrowed, but a narrower one is left alone: tones that a mood has squashed
    are hard to hear, and that must show.
    """
    rows = [r | {"at": i} for i, r in enumerate(rows) if r["profile"]]
    calm = moods.partner(rows)
    out = {r["at"]: (0.0, 1.0) for r in rows if r["mood"] == NEUTRAL}
    for r in rows:
        ref = calm.get((r["voice"], r["sid"]))
        if r["mood"] != NEUTRAL and ref:
            own, them = r["profile"], [rows[i]["profile"] for i in ref]
            height = np.mean([p["pitch"] for p in them]) - own["pitch"]
            width = np.mean([p["range"] for p in them]) / max(own["range"], 0.5)
            out[r["at"]] = round(float(height), 1), round(float(np.clip(width, 0.5, 1.0)), 2)
    return out


def judge_calm(rows: list[dict], path: Path, vocab: dict, cache: Cache, device: str) -> None:
    """The judge again, with every clip at the usual pitch of its voice: it knows only that one
    and takes another height or a wider range for wrong tones."""
    from data.vi.f0 import refine_f0
    from training.vi.recognizer import load_recognizer

    model = load_recognizer(path, device)
    for i, (height, width) in calm_pitch(rows).items():
        r = rows[i]
        r["calm"] = f"calm:{height}:{width}:{r['key']}"
        if r["calm"] not in cache.rows:
            x = load_audio(r)
            f0 = refine_f0(x, np.array(cache.rows[f"f0:{r['key']}"]))
            ids = np.array(text_to_vi_ids(r["text"], vocab)[0], dtype=np.int64)
            y = moods.move_pitch(x, f0, height, width)
            cache.add(r["calm"], metrics.judge_clip(model, y, ids))


def speakers(rows: list[dict], cache: Cache, device: str) -> None:
    import torch

    from training.perceptual import SpeakerEmbedding

    model = None
    for r in rows:
        if f"speaker:{r['key']}" in cache.rows:
            continue
        model = model or SpeakerEmbedding().to(device).eval()
        with torch.no_grad():
            y = model(torch.from_numpy(load_audio(r)).to(device)[None], FS)
        cache.add(f"speaker:{r['key']}", [round(float(v), 4) for v in y.flatten()])


def step(name: str, f, *args) -> None:
    t0 = time.time()
    f(*args)
    print(f"[{name}] {time.time() - t0:.0f} s", flush=True)


# -- the numbers --------------------------------------------------------------------------
def rate_of(x, sids: list[str], f=lambda r: r) -> dict:
    """``estimate`` plus the number of different sentences: below three an interval says nothing."""
    return estimate(x, sids, f) | {"sentences": len(set(sids))}


def mean(values, sids: list[str]) -> dict:
    return rate_of([[float(v), 1.0] for v in values], sids)


def groups(rows: list[dict]) -> dict[str, list[int]]:
    """{mood: rows, "voice/mood": rows}, in the order of ``MOODS``."""
    out: dict[str, list[int]] = {}
    for mood in MOODS:
        at = [i for i, r in enumerate(rows) if r["mood"] == mood]
        if at:
            out[mood] = at
            for voice in dict.fromkeys(rows[i]["voice"] for i in at):
                out[f"{voice}/{mood}"] = [i for i in at if rows[i]["voice"] == voice]
    return out


def table_of(rows: list[dict]) -> np.ndarray:
    return np.array([[r["profile"][f] for f in FEATURES] for r in rows])


def report_profile(rows: list[dict]) -> dict:
    """{mood or voice/mood: {feature: difference to neutral speech of the same words}}."""
    rows = [r for r in rows if r["profile"]]
    at, diff = moods.against_neutral(rows, table_of(rows)) if rows else ([], np.zeros((0, 1)))
    mine = [rows[i] for i in at]
    return {
        name: {f: mean(diff[k, j], [mine[i]["sid"] for i in k]) for j, f in enumerate(FEATURES)}
        for name, k in groups(mine).items()
    }


def report_telling(teacher: list[dict], judged: list[dict]) -> dict:
    """How often a model of the acoustic numbers names the mood, trained on the teacher."""
    columns = [list(FEATURES).index(f) for f in HEARD]

    def numbers(rows: list[dict]) -> np.ndarray:
        return moods.by_voice(rows, table_of(rows))[:, columns]

    train = [r for r in teacher if r["profile"]]
    test = [r for r in judged if r["profile"]]
    out: dict = {}
    if not test:
        return out
    x, y = numbers(train), numbers(test)
    for name, new_voice in (("new_voice", True), ("known_voice", False)):
        # A mood takes part when enough clips of it are left to learn from.
        cells = {m: {(r["voice"], r["sid"]) for r in train if r["mood"] == m} for m in MOODS}
        known = [m for m, c in cells.items() if len({s for _, s in c}) >= 5
                 and (not new_voice or len({v for v, _ in c}) >= 2)]
        a, b = ([i for i, r in enumerate(rows) if r["mood"] in known] for rows in (train, test))
        if len(known) < 2 or not b:
            continue
        said: list = [None] * len(test)
        told = moods.tell_moods([train[i] for i in a], x[a], [test[i] for i in b], y[b], new_voice)
        for i, mood in zip(b, told):
            said[i] = mood
        at = [i for i, s in enumerate(said) if s]
        if not at:
            continue
        share = {m: sum(test[i]["mood"] == m for i in at) for m in known}
        hits = [[(said[i] == test[i]["mood"]) / share[test[i]["mood"]],
                 1 / share[test[i]["mood"]]] for i in at]  # every mood counts the same
        out[name] = {"right": rate_of(hits, [test[i]["sid"] for i in at]), "moods": known,
                     "chance": 1 / len(known), "confusion": moods.confusion(test, said)}
    return out


def report_identity(rows: list[dict], ref: list[dict]) -> dict:
    """Closeness to the neutral speech (``ref``) of the own voice and of the others.

    "source": the neutral clips that come with the moods, if ``ref`` is from somewhere else. What
    they lack already is not the fault of a mood.
    """
    like = moods.voice_likeness(rows, np.array([r["speaker"] for r in rows]), ref,
                                np.array([r["speaker"] for r in ref]))
    known, by_mood = {r["key"] for r in ref}, groups(rows)
    foreign = {k: [i for i in at if rows[i]["key"] not in known]
               for k, at in by_mood.items() if k.endswith(NEUTRAL)}
    if len(foreign.get(NEUTRAL, ())) < len(by_mood.get(NEUTRAL, ())):
        by_mood |= {k: [i for i in at if i not in foreign[k]]
                    for k, at in by_mood.items() if k in foreign}
        by_mood |= {k.replace(NEUTRAL, "source"): at for k, at in foreign.items()}
    out = {}
    for name, at in by_mood.items():
        at = [i for i in at if like[i]]
        if at:
            sids = [rows[i]["sid"] for i in at]
            keys = ("own", "others", "right")
            out[name] = {k: mean([like[i][k] for i in at], sids) for k in keys}
    return out


def report_clarity(rows: list[dict], models: list[str], region: dict[str, str]) -> dict:
    """Errors per mood, and how many more than in neutral readings of the same words."""

    def count(r: dict) -> dict[str, list]:
        out = {}
        for m in models:
            errors = metrics.count_errors(r["ipa"], r["heard"][asr_tag(m)])
            out |= {f"{asr_tag(m)}/{k}": errors[k] for k in ("ser", "ter")}
        def right(h: list) -> bool:
            return metrics.alike(h[1], h[2], region.get(r["voice"]))

        said = [(h[0], h[1], h[3], right(h)) for h in r["judge"] or ()]
        tones = [right(h) for h in r.get("judge_calm") or () if h[0] == "tone"]
        if tones:
            out["calm/tone"] = [len(tones) - sum(tones), len(tones)]
        if said:
            wrong = {at for _, _, at, ok in said if not ok}
            out["judge/syllable"] = [len(wrong), len({at for _, _, at, _ in said})]
            for role in ROLES:
                mine = [ok for part, _, _, ok in said if part == role]
                out[f"judge/{role}"] = [len(mine) - sum(mine), len(mine)]
            for tone in TONES:
                mine = [ok for part, want, _, ok in said if part == "tone" and want == tone]
                out[f"tone/{tone}"] = [len(mine) - sum(mine), len(mine)]
        return out

    counts = [count(r) for r in rows]
    names = list(dict.fromkeys(k for c in counts for k in c))
    calm = moods.partner(rows)
    out: dict = {}
    for name, at in groups(rows).items():
        with_partner = [i for i in at if (rows[i]["voice"], rows[i]["sid"]) in calm]
        cells = {(rows[i]["voice"], rows[i]["sid"]) for i in with_partner}
        ref = [i for cell in cells for i in calm[cell]]
        out[name] = {}
        for k in names:
            x = {i: counts[i].get(k, (0, 0)) for i in {*at, *ref}}
            out[name][k] = {"rate": rate_of([x[i] for i in at], [rows[i]["sid"] for i in at])}
            if not name.endswith(NEUTRAL):
                out[name][k]["more"] = difference(
                    [x[i] for i in with_partner], [rows[i]["sid"] for i in with_partner],
                    [x[i] for i in ref], [rows[i]["sid"] for i in ref])
                out[name][k]["more"]["sentences"] = out[name][k]["more"]["n"]
    return out


def report_variety(rows: list[dict], cache: Cache) -> dict:
    """How far two readings of one sentence in one mood are apart: pitch, length, timbre."""
    pairs = moods.repeats(rows)
    found: dict[int, tuple] = {}

    def features(i: int) -> tuple:
        if i not in found:
            f0 = np.array(cache.rows[f"f0:{rows[i]['key']}"])
            found[i] = metrics.clip_features(load_audio(rows[i]), f0)
        return found[i]

    out: dict = {}
    for mood in MOODS:
        mine = [(a, b) for a, b in pairs if rows[a]["mood"] == mood][:120]
        far = [metrics.compare_features(features(a), features(b)) for a, b in mine]
        sids = [rows[a]["sid"] for a, _ in mine]
        if mine:
            length = [abs(np.log(f["length"][0] / f["length"][1])) for f in far]
            out[mood] = {
                "n": len(mine), "length": mean(length, sids),
                "pitch": rate_of([f["f0_rmse"] for f in far], sids, np.sqrt),
                "timbre": rate_of([f["mcd"] for f in far], sids),
            }
    return out


def balanced(rows: list[dict]) -> float:
    """Share of the mood clips whose sentence the voice read in every mood. When every mood has
    its own sentences, a machine can learn the sentences instead of the mood."""
    moods_of: dict[tuple, set] = {}
    for r in rows:
        moods_of.setdefault((r["voice"], r["sid"]), set()).add(r["mood"])
    every = {r["mood"] for r in rows}
    return float(np.mean([moods_of[r["voice"], r["sid"]] == every for r in rows])) if rows else 0.0


# -- commands -----------------------------------------------------------------------------
def report(args) -> None:
    from training.vi.mood_report import write_report

    vocab = json.loads(args.vocab.read_text(encoding="utf-8"))
    cache = Cache(args.cache)
    sources = {"teacher": [{**c, "folder": i} for i, d in enumerate(args.teacher)
                           for c in load_clips(d)]}
    if args.ours:
        sources["ours"] = load_clips(args.ours)
    voices = load_voices()
    region = {v["name"]: v["region"] for v in voices}
    for name, rows in sources.items():
        sources[name] = rows = choose(rows, args.limit)
        for r in rows:
            r["key"], r["ipa"] = audio_key(r), phonemize_vi(r["text"])
        count = {m: sum(r["mood"] == m for r in rows) for m in MOODS}
        print(f"{name}: {count}, {balanced(rows):.0%} of the clips have words read in every mood")
    clips = [r for rows in sources.values() for r in rows]
    first = [r for r in clips if r["take"] == 0]
    step("pitch", pitch_contours, clips, cache, args.device)
    step("acoustics", acoustics, clips, cache)
    step("transcripts", transcripts, first, args.asr, cache, args.device)
    for r in clips:
        r["profile"] = cache.rows[f"mood{VERSION}:{r['key']}"]
    if args.judge:
        step("judge", judge_sounds, first, args.judge, vocab, cache, args.device)
        for rows in sources.values():
            mine = [r for r in rows if r["take"] == 0]
            step("judge, calm pitch", judge_calm, mine, args.judge, vocab, cache, args.device)
    step("speaker", speakers, first, cache, args.device)
    for r in first:
        r["heard"] = {asr_tag(m): cache.rows[asr_key(m, r["key"], None)] for m in args.asr}
        r["judge"] = cache.rows.get(f"judge:{r['key']}") if args.judge else None
        r["judge_calm"] = cache.rows.get(r.get("calm"))
        r["speaker"] = cache.rows[f"speaker:{r['key']}"]

    one = {n: [r for r in rows if r["take"] == 0] for n, rows in sources.items()}
    calm = [r for r in one["teacher"] if r["mood"] == NEUTRAL]
    calm = [r for r in calm if r["folder"]] or calm  # the official voices, if they were given
    out: dict = {
        "meta": {
            "date": time.strftime("%Y-%m-%d %H:%M"), "asr": [asr_tag(m) for m in args.asr],
            "voices": [v for v in voices if any(r["voice"] == v["name"] for r in first)],
            "moods": [m for m in MOODS if any(r["mood"] == m for r in first)],
            "clips": {n: {m: sum(r["mood"] == m for r in rows) for m in MOODS}
                      for n, rows in one.items()},
            "sentences": {n: len({r["sid"] for r in rows}) for n, rows in one.items()},
            "balanced": {n: balanced(rows) for n, rows in one.items()},
        },
        "profile": {n: report_profile(rows) for n, rows in one.items()},
        "telling": {n: report_telling(one["teacher"], rows) for n, rows in one.items()},
        "identity": {n: report_identity(rows, calm) for n, rows in one.items()},
        "clarity": {n: report_clarity(rows, args.asr, region) for n, rows in one.items()},
        "variety": {n: report_variety(rows, cache) for n, rows in sources.items()},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(out, ensure_ascii=False, indent=1)
    (args.out / "moods.json").write_text(text, encoding="utf-8")
    write_report(json.loads(text), args.out)
    print(f"[report] {args.out / 'MOODS.md'}")


def render(args) -> None:
    """Our model reads the texts: each in its own mood and neutrally, neutral words in all moods. With ``--takes`` it reads
    every text several times, with other breaths and laughs."""
    from training.hub import OnnxBackend
    from vivut.engine.style import Style, abilities

    build = next(iter(sorted(args.export.glob("*fp32.onnx"))), None)
    if build is None:
        raise SystemExit(f"{args.export} has no fp32 build")
    backend = OnnxBackend(build, args.export / "vocab.json", num_threads=4)
    texts, rows = read_jsonl(args.texts), []
    paths = [p for p in sorted((args.export / "voices").glob("*.bin")) if "-" not in p.stem]
    for path in paths:
        for mood in (NEUTRAL, *abilities(path).moods):
            for t in texts:
                if path.stem not in t.get("voices", [path.stem]):  # words of another region
                    continue
                if mood_name(t.get("mood")) not in (NEUTRAL, mood) and mood != NEUTRAL:
                    continue
                for take in range(args.takes):
                    style = Style(mood="" if mood == NEUTRAL else mood, strength=args.strength, seed=take)
                    wav = backend.synthesize(t["text"], path.stem, voice_path=path, style=style)
                    row = {"id": f"{path.stem}-{mood}-{t['id']}.{take}", "voice": path.stem,
                           "mood": mood, "text": t["text"]}
                    save_wav(args.out / f"{row['id']}.wav", wav)
                    rows.append(row)
    write_jsonl(args.out / "clips.jsonl", rows)
    print(f"{len(rows)} clips of {len(paths)} voices in {args.out}")


def page(args) -> None:
    from training.vi.mood_report import write_page

    def ready(folder: Path) -> list[dict]:
        rows = [r for r in load_clips(folder) if r["mood"] in (NEUTRAL, *args.moods)]
        return number_takes([r for r in rows if r["picked"] and r["path"].exists()])

    write_page(ready(args.clips), ready(args.against) if args.against else None, args)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("report")
    p.set_defaults(run=report)
    p.add_argument("--teacher", type=Path, nargs="+", required=True, metavar="DIR",
                   help="first the clips of the teacher in all moods and neutral; then, if these "
                   "come from another system than the voices, neutral clips of the voices")
    p.add_argument("--ours", type=Path, metavar="DIR", help="clips of our model")
    p.add_argument("--limit", type=int, default=40, help="sentences per voice and mood")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--asr", nargs="+", help="zipformer folder or faster-whisper models (default: "
                   "zipformer-30m, with CUDA also PhoWhisper)")
    p.add_argument("--judge", type=Path, default=ROOT / "runs/vi/recognizer/judge.pt")
    p.add_argument("--vocab", type=Path, default=ROOT / "runs/vi/vocab.json")
    p.add_argument("--cache", type=Path, default=ROOT / "runs/vi/moods/eval_cache.jsonl")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("render")
    p.set_defaults(run=render)
    p.add_argument("--export", type=Path, required=True,
                   help="ONNX build with voices/<voice>-<mood>.bin")
    p.add_argument("--texts", type=Path, required=True, help='jsonl with "id", "text", "mood"')
    p.add_argument("--strength", type=float, default=1.0, help="of the moods, 0 to 1.5")
    p.add_argument("--takes", type=int, default=1, help="readings of every text")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("page")
    p.set_defaults(run=page)
    p.add_argument("--clips", type=Path, required=True, metavar="DIR")
    p.add_argument("--against", type=Path, metavar="DIR",
                   help="for the pairs: the same moods and texts from another version")
    p.add_argument("--moods", nargs="+", choices=[m for m in MOODS if m != NEUTRAL],
                   default=["vui", "an_can", "buon", "ngac_nhien"],
                   help="to choose from besides neutral (default: %(default)s)")
    p.add_argument("--picks", type=int, default=30, help="sentences whose mood is to be named")
    p.add_argument("--pairs", type=int, default=40, help="sizes of the full version; the short "
                   "one of about 5 minutes is the beginning of it")
    p.add_argument("--title", default="Nghe cảm xúc")
    p.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.command == "report":
        args.asr = args.asr or [str(ZIPFORMER), *([str(PHOWHISPER)] * (args.device == "cuda"))]
    args.run(args)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
