"""The takes of the moods: planning, both teachers (replaced by fakes), and the choice among the takes."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from data.vi import mood_refs as R
from data.vi import mood_takes as M
from data.vi import pick_moods as P
from data.vi.psola import shift_pitch
from data.vi.synthesize_vieneu import SR, TEACHER_SR, read_jsonl, write_jsonl

VOICES = [{"name": "va", "teacher": "A"}, {"name": "vb", "teacher": "B"}]


def line(name: str, mood: str, text: str, voices=("va", "vb"), kind: str = "life", takes: int = 3) -> dict:
    return {"id": f"{mood}_{name}", "text": text, "norm": text.lower(), "ipa": "mˈaː." + " " * len(text),
            "n_syll": 1, "source": "talk", "kind": kind, "round": 3, "split": "train", "voices": list(voices),
            "takes": takes, "mood": mood}


CORPUS = [line("1", "neutral", "Ghế gỗ.", kind="shared"), line("1", "vui", "Ghế gỗ.", kind="shared"),
          line("2", "vui", "Vui quá!"), line("3", "buon", "Buồn ghê.", voices=("vb",)),
          line("2", "buon", "Vui quá!", voices=("vb",))]


# -- plan


def test_every_line_of_a_mood_is_also_read_neutrally_once():
    rows = M.with_partners(CORPUS)
    partners = [r for r in rows if r["kind"] == "partner"]
    # "Ghế gỗ." has neutral takes already; "Vui quá!" occurs in two moods and needs only one partner per voice.
    assert [(r["id"], r["voices"], r["mood"], r["takes"]) for r in partners] == [
        ("vui_2_n", ["va", "vb"], "neutral", 1), ("buon_3_n", ["vb"], "neutral", 1)]
    assert rows[: len(CORPUS)] == CORPUS


def test_moods_are_made_one_after_the_other():
    takes = M.plan_takes(CORPUS, VOICES)
    assert len({t["id"] for t in takes}) == len(takes) == (1 + 2) * 2 * 3 + 2 * 3 + 2 + 1
    order = [t.get("with", t["mood"]) for t in takes]
    assert order == sorted(order, key=M.MOODS.index)
    assert {t["mood"] for t in M.plan_takes(CORPUS, VOICES, ["vui"])} == {"vui", "neutral"}  # its partners
    fewer = M.plan_takes(CORPUS, VOICES, takes=1)
    assert len(fewer) == (1 + 2) * 2 + 2 + 2 + 1
    more = M.plan_takes(CORPUS, VOICES, takes=2, again={"va-vui_2": 3})
    assert [t["id"] for t in more] == ["va-vui_2.3", "va-vui_2.4"]
    with pytest.raises(ValueError, match="unknown moods"):
        M.plan_takes([line("9", "wild", "A.")], VOICES)


def test_a_mood_that_often_fails_is_read_more_often():
    refs = [{"voice": "va", "mood": m, "how": {"clear": p}} for m, p in (("neutral", 0.9), ("vui", 0.5), ("buon", 0.1))]
    number = M.enough_takes([*refs, {"voice": "vb", "mood": "vui", "how": {}}], 3)
    assert number == {("va", "vui"): 6, ("va", "buon"): 12}
    takes = M.plan_takes(CORPUS, VOICES, takes=number)
    count = {v: sum(t["clip"] == f"{v}-vui_2" for t in takes) for v in ("va", "vb")}
    assert count == {"va": 6, "vb": 3}  # vb: as in the corpus


def test_instructions_and_clips_take_turns(tmp_path):
    refs = [{"voice": v, "mood": "neutral", "for": "voxcpm", "wav": f"{v}.wav"} for v in ("va", "vb")]
    refs += [{"voice": "va", "mood": "vui", "for": "voxcpm", "wav": f"glad{n}.wav", "instructions": ["glad"]}
             for n in (1, 2)]
    refs += [{"voice": "va", "mood": "buon", "for": "vieneu", "wav": "other.wav"}]
    takes = M.plan_takes(CORPUS, VOICES)
    jobs = {j["id"]: j for j in M.vox_jobs(takes, refs, tmp_path, seed=3)}
    glad = [jobs[f"va-vui_2.{k}"] for k in range(3)]
    assert "".join(j["ref"][4] for j in glad) in ("121", "212")
    assert {j["text"] for j in glad} == {"(glad)Vui quá!"} and len({j["seed"] for j in glad}) == 3
    other = [j for j in jobs.values() if j["id"].startswith("vb-vui_") and "_n" not in j["id"]]
    assert {j["ref"] for j in other} == {"vb.wav"}  # there is no clip in this mood
    words = M.INSTRUCTIONS["vui"]
    assert [j["instruction"] for j in other] == [words[n % len(words)] for n in range(6)]
    assert jobs["va-neutral_1.0"]["text"] == "Ghế gỗ." and jobs["vb-vui_2_n.0"]["instruction"] == ""


def test_the_instructions_have_no_brackets():
    for mood in M.MOODS:
        assert M.INSTRUCTIONS[mood] and not any(c in s for s in M.INSTRUCTIONS[mood] for c in "()[]")


# -- the two teachers


@pytest.fixture
def setup(tmp_path):
    pytest.importorskip("soxr")
    pytest.importorskip("soundfile")
    write_jsonl(tmp_path / "corpus.jsonl", CORPUS)
    (tmp_path / "voices.json").write_text(json.dumps(VOICES), encoding="utf-8")
    refs = [{"voice": v, "mood": m, "for": s, "wav": f"{v}.wav"} for v in ("va", "vb") for s, m in
            (("voxcpm", "neutral"), ("vieneu", "neutral"), ("vieneu", "vui"), ("vieneu", "buon"))]
    (tmp_path / "refs.json").write_text(json.dumps(refs), encoding="utf-8")
    return ["--corpus", str(tmp_path / "corpus.jsonl"), "--voices", str(tmp_path / "voices.json"), "--refs",
            str(tmp_path / "refs.json"), "--out", str(tmp_path / "takes"), "--batch-size", "4"]


def tone(seed: int, seconds: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * TEACHER_SR)) / TEACHER_SR
    return (0.05 * np.sin(2 * np.pi * (100 + seed % 100) * t)).astype(np.float32)


class FakeClone:
    read_lines = 0

    def __init__(self, temperature, cpu, threads):
        pass

    def enroll(self, ref, root, preset):
        return ref["mood"], preset

    def read(self, ipas, refs, seed):
        FakeClone.read_lines += len(ipas)
        return [tone(seed + i) for i in range(len(ipas))]


def test_vieneu_reads_with_a_clip_of_the_mood_and_can_be_resumed(setup, tmp_path, monkeypatch):
    monkeypatch.setattr(M.run_vieneu, "__defaults__", (FakeClone,))
    assert M.main([*setup, "--system", "vieneu"]) == 0
    rows = read_jsonl(tmp_path / "takes/metadata.jsonl")
    assert len(rows) == len(M.plan_takes(CORPUS, VOICES)) == FakeClone.read_lines
    row = next(r for r in rows if r["id"] == "va-vui_2.1")
    assert row["mood"] == "vui" and row["system"] == "vieneu" and row["ref"] == "va-vui_0"
    assert (tmp_path / "takes" / row["audio_path"]).exists() and row["level_db"] == pytest.approx(-29, abs=1)
    write_jsonl(tmp_path / "takes/metadata.jsonl", rows[:10])
    assert M.main([*setup, "--system", "vieneu"]) == 0
    again = read_jsonl(tmp_path / "takes/metadata.jsonl")
    assert sorted(r["id"] for r in again) == sorted(r["id"] for r in rows) and len(again) == len(rows)


def test_voxcpm_works_in_its_own_environment(setup, tmp_path, monkeypatch):
    calls = []

    def worker(jobs, out, args):
        done = {r["id"] for r in read_jsonl(out / "made.jsonl")}
        new = [j for j in jobs if j["id"] not in done][: 7 if not calls else None]
        calls.append(len(new))
        with (out / "made.jsonl").open("a", encoding="utf-8") as f:
            f.writelines(json.dumps({"id": j["id"], "duration_s": 1.5, "level_db": -23.0}) + "\n" for j in new)
        return int(len(calls) == 1)  # the first run is stopped

    monkeypatch.setattr(M.run_voxcpm, "__defaults__", (worker,))
    extra = ["--voxcpm-python", "python", "--voxcpm-model", "model"]
    with pytest.raises(SystemExit, match="again"):
        M.main([*setup, *extra])
    assert len(read_jsonl(tmp_path / "takes/metadata.jsonl")) == 7
    assert M.main([*setup, *extra]) == 0
    rows = read_jsonl(tmp_path / "takes/metadata.jsonl")
    assert len(rows) == len({r["id"] for r in rows}) == sum(calls) == len(M.plan_takes(CORPUS, VOICES))
    glad = next(r for r in rows if r["id"] == "va-vui_2.1")
    assert glad["instruction"] in M.INSTRUCTIONS["vui"] and glad["level_db"] == -23.0
    with pytest.raises(SystemExit):
        M.main(setup)  # without the environment of voxcpm


def test_a_batch_that_does_not_fit_into_the_gpu_is_halved(monkeypatch):
    pytest.importorskip("vieneu_utils")

    class Full(Exception):
        pass

    sizes, emptied = [], []

    class Engine:
        def _generate_codes_batch(self, requests, **settings):
            sizes.append(len(requests))
            self.frame_hook()
            if len(requests) > 2:
                raise Full
            assert len(settings["frame_caps"]) == len(requests)
            return [(r["phonemes"], int(r["speaker_emb"][0])) for r in requests]

    class Cuda:
        OutOfMemoryError = Full
        manual_seed = staticmethod(lambda seed: None)
        empty_cache = staticmethod(lambda: emptied.append(1))

    teacher = object.__new__(M.CloneTeacher)
    teacher.cpu, teacher.temperature, teacher.engine = False, 0.6, Engine()
    decoded = []
    teacher.torch = type("Torch", (), {"cuda": Cuda})
    teacher.decode = lambda codes: decoded.append(len(codes)) or list(codes)
    refs = [(np.full(2, n), np.zeros((1, 16))) for n in range(5)]
    assert teacher.read(list("abcde"), refs, 7) == [(c, n) for n, c in enumerate("abcde")]  # none lost, in order
    assert sizes == [5, 3, 2, 1, 2] and len(emptied) == 2 and decoded == [2, 1, 2]
    monkeypatch.setattr(M, "DECODED", 1)
    assert teacher.read(["a", "b"], refs[:2], 7) == [("a", 0), ("b", 1)] and decoded[3:] == [1, 1]
    teacher.engine._generate_codes_batch = lambda requests, **settings: (_ for _ in ()).throw(Full())
    with pytest.raises(Full):
        teacher.read(["a"], refs[:1], 7)


# -- the choice


FEATURES = ("pitch", "range", "final", "motion", "pace", "pause", "dynamics", "tilt", "breath")
VOICE = {"va": np.eye(4)[0], "vb": np.eye(4)[1]}


def take(clip: str, k: int, voice: str, mood: str, text: str, kind: str = "life", level: float = -23.0) -> dict:
    return {"id": f"{clip}.{k}", "clip": clip, "voice": voice, "mood": mood, "text": text, "kind": kind,
            "level_db": level}


def heard(clip: str, k: int, margin: float = -3.0) -> dict:
    return {"id": f"{clip}.{k}", "clip": clip, "level_db": -18.0, "pause": 0.0, "speech": 1.0, "clipped": 0.0,
            "noise_db": -70.0, "edges": [4, 8], "stray": False, "said": "mˈaː mˈaː.",
            "segments": [[0, 1, "aː", "a", margin, 0.9], [1, 1, "aː", "a", -3.0, 0.9]]}


def scene(seed: int = 0) -> tuple[list, dict, dict]:
    """20 lines, read three times neutrally and three times gladly by two voices. Glad is 3 units higher
    in pitch and range."""
    rng = np.random.default_rng(seed)
    rows, scores, measures = [], {}, {}
    for voice in ("va", "vb"):
        for n in range(20):
            base = rng.normal(0, 3, len(FEATURES))
            for mood in ("neutral", "vui"):
                clip = f"{voice}-{mood}{n}"
                for k in range(3):
                    x = base + rng.normal(0, 1, len(FEATURES))
                    x[:2] += 3 * (mood == "vui")
                    e = VOICE[voice] + rng.normal(0, 0.05, 4)
                    rows.append(take(clip, k, voice, mood, f"Câu {n}."))
                    scores[f"{clip}.{k}"] = heard(clip, k)
                    measures[f"{clip}.{k}"] = {"profile": dict(zip(FEATURES, x)), "voice": e / np.linalg.norm(e)}
    return rows, scores, measures


def test_the_take_that_is_furthest_from_the_neutral_reading_is_kept():
    rows, scores, measures = scene()
    best, again, _, table, judged = P.choose(rows, scores, measures, {})
    glad = [r for r in best if r["mood"] == "vui"]
    assert len(glad) + sum(a["clip"].split("-")[1].startswith("vui") for a in again) == 40 and len(glad) > 30
    assert all(r["mood_score"] > 1 and r["steps"]["pitch"] + r["steps"]["range"] > 1 for r in glad)
    assert table["va", "vui"]["pitch"] > 2 and abs(table["va", "neutral"]["pitch"]) < 0.7
    score = {j["id"]: j["mood_score"] for j in judged if "mood_score" in j}
    assert all(score[r["id"]] == max(score[f"{r['clip']}.{k}"] for k in range(3)) for r in glad)
    way = np.array([P.WANTED["vui"].get(n, 0.0) for n in FEATURES])  # and the score follows the wanted way
    total = [float(np.array(list(measures[i]["profile"].values())) @ way) for i in score if "vui0." in i]
    assert np.corrcoef(total[:3], [score[f"va-vui0.{k}"] for k in range(3)])[0, 1] > 0.8
    assert len(judged) == len(rows) and {j["id"] for j in judged if j.get("clear")} >= {r["id"] for r in best}


def test_a_take_with_a_wrong_word_or_voice_fails_however_glad_it_is():
    rows, scores, measures = scene()
    best = {r["clip"]: r["id"] for r in P.choose(rows, scores, measures, {})[0]}
    clip, i = next((c, i) for c, i in best.items() if "vui" in c)
    kept = {r["clip"]: r["id"] for r in P.choose(rows, {**scores, i: heard(clip, 0, margin=4.0)}, measures, {})[0]}
    assert kept.get(clip) != i
    words = {i: {"ok": False, "reason": "words", "missed": [0], "extra": 0}}
    assert {r["clip"]: r["id"] for r in P.choose(rows, scores, measures, words)[0]}.get(clip) != i
    stranger = {**measures, i: {**measures[i], "voice": VOICE["vb" if clip.startswith("va") else "va"]}}
    best, _, why, *_ = P.choose(rows, scores, stranger, {})
    assert {r["clip"]: r["id"] for r in best}.get(clip) != i and why["another voice"] == 1


def test_a_neutral_reading_with_a_wrong_sound_still_tells_how_the_line_is_read():
    rows, scores, measures = scene()
    text = next(r["text"] for r in rows if r["clip"] == "va-vui0")
    calm = [r for r in rows if r["text"] == text and r["voice"] == "va" and r["mood"] == "neutral"]
    best = {r["clip"]: (r["id"], r["mood_score"]) for r in P.choose(rows, scores, measures, {})[0]}
    assert calm and "va-vui0" in best

    def after(change: dict) -> dict:
        return {r["clip"]: (r["id"], r["mood_score"]) for r in P.choose(rows, {**scores, **change}, measures, {})[0]}

    wrong = after({r["id"]: heard(r["clip"], 0, margin=4.0) for r in calm})
    assert wrong["va-vui0"] == best["va-vui0"] and not {r["clip"] for r in calm} & set(wrong)
    broken = after({r["id"]: {**scores[r["id"]], "stray": 1} for r in calm})  # it stopped inside a word
    assert "va-vui0" not in broken


def test_a_pause_is_not_strange_but_a_wild_number_is():
    rows, scores, measures = scene()
    for m in measures.values():
        m["profile"]["pause"] = 0.0  # as in most takes
    best = next(r for r in P.choose(rows, scores, measures, {})[0] if r["clip"] == "va-vui0")

    def fault(name: str, value: float) -> list[str]:
        profile = {**measures[best["id"]]["profile"], name: value}
        judged = P.choose(rows, scores, {**measures, best["id"]: {**measures[best["id"]], "profile": profile}}, {})[4]
        return next(j["faults"] for j in judged if j["id"] == best["id"])

    assert fault("pause", 15.0) == [] and fault("breath", 60.0) == ["strange numbers"]


def test_a_slip_that_comes_with_a_mood_is_not_the_accent_of_the_voice(tmp_path):
    rows, scores, measures = scene()
    takes = tmp_path / "takes"
    takes.mkdir()

    def usual(slips: dict[str, str]) -> tuple[list, set[str]]:
        """``slips``: {voice: in which mood it says "a" for the first "aː"} -> (accents found, clips kept)"""
        said = {r["id"]: heard(r["clip"], r["attempt"], margin=2.5 if slips.get(r["voice"]) in (r["mood"], "all") else -3)
                for r in rows}
        for name, x in (("metadata", rows), ("scores", said.values()),
                        ("measures", [{"id": i, **m, "voice": m["voice"].tolist()} for i, m in measures.items()])):
            write_jsonl(takes / f"{name}.jsonl", x)
        assert P.main(["pick", "--takes", str(takes)]) == 0
        return (json.loads((takes / "usual.json").read_text(encoding="utf-8")),
                {r["clip"] for r in read_jsonl(takes / "picked.jsonl")})

    for r in rows:
        r |= {"attempt": int(r["id"].rsplit(".", 1)[1]), "audio_path": f"{r['id']}.wav"}
    found, kept = usual({"va": "vui", "vb": "all"})
    assert found == [["vb", 1, "aː", "a"]]
    assert not any(c.startswith("va-vui") for c in kept) and any(c.startswith("vb-vui") for c in kept)


def test_only_the_words_of_the_transcript_count():
    def heard_as(missed: list[int], extra: int = 0, reason: str = "words") -> dict:
        return {"ok": not reason, "reason": reason, "missed": missed, "extra": extra}

    assert P.right_words(None, [])
    slow = heard_as([], reason="rate,pause")  # qc_asr finds a sad take too slow
    assert P.right_words(slow, [slow])
    assert not P.right_words(heard_as([3]), [heard_as([3])])  # one take: a slip, or an unknown word?
    assert P.right_words(heard_as([3]), [heard_as([3]), heard_as([3])])  # missed every time: unknown
    assert not P.right_words(heard_as([3]), [heard_as([3]), heard_as([])])
    assert not P.right_words(heard_as([], extra=1), [heard_as([], extra=1)] * 2)


def test_a_flat_line_is_not_given_the_name_of_a_mood():
    rows, scores, measures = scene()
    for r in rows:  # one glad line is read as if it were neutral
        if r["clip"] == "va-vui0":
            twin = r["id"].replace("vui", "neutral")
            measures[r["id"]] = {**measures[twin]}
    best, again, why, *_ = P.choose(rows, scores, measures, {})
    assert "va-vui0" not in {r["clip"] for r in best} and "va-vui0" in {a["clip"] for a in again}
    assert why["clips that stay neutral"] >= 1


def test_gentle_speech_does_not_have_to_be_sad():
    names = ["pace", "pitch"]
    calm = {f"Câu {n}": np.random.default_rng(n).normal(0, 1, (3, 2)) for n in range(30)}
    ways = P.Directions(calm, names)
    a_little, far = np.array([-2.5, -2.5]), np.array([-8.0, -8.0])
    assert ways.score("an_can", a_little) == ways.score("an_can", far) > 2
    assert ways.score("buon", far) > ways.score("buon", a_little)


def test_a_short_silence_is_no_fault_in_a_sad_line():
    rows, scores, measures = scene()
    long = {i: {**s, "pause": 1.0 if "vui" in i else 0.0} for i, s in scores.items()}
    assert P.choose(rows, long, measures, {})[2]["pause"] == 0
    longer = {i: {**s, "pause": 1.5 if "vui" in i else 0.0} for i, s in scores.items()}
    assert P.choose(rows, longer, measures, {})[2]["pause"] == 120


def test_a_mood_that_raises_the_voice_is_known_by_one_number():
    rows, _, measures = scene()
    rows = [{**r, "ref": f"{r['voice']}-{r['mood']}_0"} for r in rows]
    up = P.raise_of_moods(rows, measures, least=1.0)
    assert set(up) == {r["id"] for r in rows if r["mood"] == "vui"}  # the neutral takes are never changed
    assert {round(v) for v in up.values()} == {3} and len(set(up.values())) == 2  # one for each voice
    assert not P.raise_of_moods(rows, measures, least=5.0)


@pytest.mark.parametrize("semitones", [0.0, 4.7, -4.7])
def test_only_the_pitch_of_a_clip_changes(semitones):
    t = np.arange(SR) / SR
    x = 0.1 * sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 20))
    x[SR // 2 :] = 0.0  # the second half has no voice
    f0 = np.where(np.arange(80) < 40, 150.0, 0.0)
    y = shift_pitch(x, f0, semitones)
    assert len(y) == len(x) and np.abs(y[int(0.55 * SR) :]).max() < 1e-6
    spectrum = np.abs(np.fft.rfft(y[2000:10000] * np.hanning(8000)))
    assert np.argmax(spectrum[: 100]) * 3 == pytest.approx(150 * 2 ** (semitones / 12), abs=4)
    assert y[2000:10000].std() == pytest.approx(x[2000:10000].std(), rel=0.2)


def test_wanted_directions_use_numbers_that_exist():
    from training.vi.mood_metrics import FEATURES as measured

    assert set(P.WANTED) == set(M.MOODS) - {M.NEUTRAL}
    assert all(set(w) <= set(measured) for w in P.WANTED.values())


def test_measure_reads_the_clips(tmp_path, monkeypatch):
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("pyworld")
    takes = tmp_path / "takes"
    (takes / "va").mkdir(parents=True)
    t = np.arange(SR) / SR
    x = sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 20)).astype(np.float32) * 0.1
    sf.write(takes / "va/a.0.wav", x, SR, subtype="PCM_16")
    row = {"id": "a.0", "audio_path": "va/a.0.wav", "duration_s": 1.0, "n_syll": 4}
    write_jsonl(takes / "metadata.jsonl", [row, {**row, "id": "b.0"}])  # b.0 has no pitch yet
    np.savez(takes / "f0.npz", **{"a.0": np.full(80, 150.0, np.float32)})
    monkeypatch.setattr(P, "embed", lambda rows, *_: [[1.0, 0.0]] * len(rows))

    class Here:  # no processes in a test
        def __init__(self, _): pass
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def map(self, f, tasks, chunksize=1): return map(f, tasks)

    monkeypatch.setattr(P, "ProcessPoolExecutor", Here)
    P.measure(SimpleNamespace(takes=takes, device="cpu", workers=1))
    (got,) = read_jsonl(takes / "measures.jsonl")
    assert got["id"] == "a.0" and got["voice"] == [1.0, 0.0]
    assert got["profile"]["pitch"] == pytest.approx(12 * np.log2(1.5), abs=0.1)


# -- directions


def lines_of_two_moods() -> list[dict]:
    corpus = [line(f"s{n}", mood, f"Câu thường số {n}.", kind="shared") for mood in ("neutral", "vui") for n in range(50)]
    corpus += [line(f"f{n}", "vui", f"Vui ghê {n}!", kind="life" if n % 2 else "assistant") for n in range(60)]
    corpus += [line("own", "vui", "Hông vui!", voices=("va",))]
    return [{**r, "n_syll": 10} for r in corpus]


def test_a_mood_is_acted_with_fitting_lines_that_every_voice_reads():
    rows = R.acting_lines(lines_of_two_moods(), voices=2)
    glad = [r for r in rows if r["mood"] == "vui"]
    assert len(glad) == R.ACTED["vui"] and len(rows) - len(glad) == R.ACTED["neutral"]
    assert {k: sum(r["kind"] == k for r in glad) for k in ("life", "assistant")} == {"life": 20, "assistant": 20}
    assert all(r["takes"] == 1 and len(r["voices"]) == 2 for r in rows)
    assert not R.acting_lines([{**r, "n_syll": 3} for r in rows], voices=2)  # too short


def test_every_candidate_reads_the_same_acted_and_plain_lines():
    corpus = lines_of_two_moods()
    acting = R.acting_lines(corpus, voices=2)
    rows = R.tuning_lines(acting, corpus, ["vui"])
    tried = [r for r in rows if r["mood"] == "vui"]
    assert len(tried) == 2 * R.TRIED and {r["takes"] for r in tried} == {len(R.GRID)}
    plain = {r["norm"] for r in rows if r["mood"] == "neutral" and r["kind"] == "shared"}
    assert {r["norm"] for r in tried if r["kind"] == "shared"} <= plain
    # With the partners that mood_takes adds, there is a neutral reading of every line.
    every = M.with_partners(rows)
    assert {r["norm"] for r in tried} <= {r["norm"] for r in every if r["mood"] == "neutral"}
    assert len({r["id"] for r in every}) == len(every)
    calm = R.calm_lines(acting)
    assert {r["norm"] for r in calm} == {r["norm"] for r in acting} and {r["mood"] for r in calm} == {"neutral"}


def test_a_direction_is_what_the_voices_have_in_common():
    rng = np.random.default_rng(0)
    preset = {v: rng.normal(size=192) for v in "abcd"}
    glad = R.unit(rng.normal(size=192))
    neutral = {v: R.unit(p) + 0.03 * rng.normal(size=(12, 192)) for v, p in preset.items()}
    felt = {(v, "vui"): x + 0.4 * glad + 0.02 * rng.normal(size=192) for v, x in neutral.items()}
    for x in felt.values():
        x[0] = rng.normal(size=192) / 14  # one clip is another voice
    own, shared = R.directions(felt, neutral)
    alike = float(R.unit(shared["vui"]) @ glad)
    assert alike > 0.75 and alike > np.mean([float(R.unit(d) @ glad) for d in own.values()])
    assert min(R.agreement(own)["vui"].values()) > 0.3
    p = 13.0 * R.unit(preset["a"])
    assert np.allclose(R.moved(p, shared["vui"], 0.0), p)
    assert np.linalg.norm(R.moved(p, shared["vui"], 0.6) - p) == pytest.approx(13 * 0.6)


def test_what_tells_voices_apart_can_be_taken_out_of_a_direction():
    rng = np.random.default_rng(1)
    presets = {f"P{n}": rng.normal(size=192) for n in range(12)} | {v: rng.normal(size=192) for v in ("va", "vb", "vc")}
    regions = {f"P{n}": "Bắc" if n % 2 else "Nam" for n in range(12)}
    basis = R.telling_apart(presets, ["va", "vb", "vc"], regions)
    assert basis.shape == (3, 192) and np.allclose(basis @ basis.T, np.eye(3))
    between = R.unit(presets["va"]) - R.unit(presets["vb"])
    assert np.linalg.norm(R.without(between, basis)) < 1e-9
    way = rng.normal(size=192)
    assert np.linalg.norm(R.without(way, basis)) == pytest.approx(np.linalg.norm(way), rel=0.05)
    assert R.telling_apart(presets, ["va", "vb"], {}).shape == (1, 192)  # without presets of both regions


def test_what_the_moods_have_in_common_is_taken_out_and_gentle_is_a_little_sad():
    told, glad, sad, warm, mad = R.unit(np.random.default_rng(4).normal(size=(5, 192)))
    acted = {"vui": told + glad, "buon": told + sad, "an_can": told + warm, "buc": told + mad}
    ways = R.special(acted)
    for mood, own in (("vui", glad), ("buon", sad), ("buc", mad)):
        assert float(R.unit(ways[mood]) @ own) > 0.8 and abs(float(R.unit(ways[mood]) @ told)) < 0.2
    assert float(R.unit(ways["an_can"]) @ sad) > float(R.unit(acted["an_can"]) @ sad) + 0.1
    assert np.allclose(R.unit(R.special({"vui": glad})["vui"]), glad)  # one mood alone has nothing in common


def test_the_accent_of_a_voice_is_the_way_from_the_other_region():
    rng = np.random.default_rng(3)
    north, south = R.unit(rng.normal(size=(2, 192)))
    presets = {f"N{n}": 5 * north + 0.1 * rng.normal(size=192) for n in range(4)}
    presets |= {f"S{n}": 5 * south + 0.1 * rng.normal(size=192) for n in range(4)}
    regions = {k: "Bắc" if k[0] == "N" else "Nam" for k in presets}
    way = R.accent(presets, regions, "Bắc")
    assert float(way @ R.unit(north - south)) > 0.9 and np.allclose(way, -R.accent(presets, regions, "Nam"))
    p = 13 * R.unit(presets["N0"])
    assert np.allclose(R.moved(p, way, 0.0, 0.25 * way) - p, 13 * 0.25 * way)


def test_the_best_of_several_takes_counts_and_not_the_share_that_passes():
    assert R.best_of(1, 1.0, 2.0) == (2.0, 1.0)
    many, rare = R.best_of(8, 0.8, 1.0), R.best_of(8, 0.25, 2.5)
    assert rare[0] > many[0] and rare[1] == pytest.approx(1 - 0.75**8)

    def row(score: float, passed: float, likeness: float, clear: float = 1.0) -> dict:
        return {"score": score, "passed": passed, "clear": passed * clear, "likeness": likeness}

    table = {"t/va-neutral_0": row(0, 0.8, 0.8), "t/va-vui_0": row(1.0, 0.8, 0.79), "t/va-vui_1": row(2.5, 0.3, 0.75),
             "t/va-vui_2": row(5.0, 0.05, 0.75), "u/va-vui_0": row(4.0, 0.8, 0.4),
             "t/va-buon_0": row(1.0, 0.1, 0.8), "t/va-buon_1": row(2.0, 0.05, 0.8)}
    # vui_2 fails too often, and the one of the other folder is somebody else
    assert R.choose_candidates(table) == {("va", "vui"): "t/va-vui_1", ("va", "buon"): "t/va-buon_0"}
    table["u/va-vui_1"] = row(2.2, 0.3, 0.79)  # nearly as clear, and more like the speaker
    assert R.choose_candidates(table)["va", "vui"] == "u/va-vui_1"
    table["u/va-vui_1"] = row(2.2, 0.3, 0.79, clear=0.3)  # most of its lines would be dropped as neutral
    assert R.choose_candidates(table)["va", "vui"] == "t/va-vui_1"


def test_candidates_are_compared_by_the_takes_that_passed():
    takes = [{"id": f"{ref}{k}", "ref": ref, "voice": "va", "mood": mood, "text": f"Câu {k}"} for k in range(4)
             for ref, mood in (("va-neutral_0", "neutral"), ("va-vui_0", "vui"))]
    judged = {t["id"]: {"faults": ["words"] if t["id"] == "va-vui_00" else [], "mood_score": 2.0,
                        "clear": t["id"] != "va-vui_01"} for t in takes}
    voice = {t["id"]: np.array([1.0, 0.0] if t["mood"] == "neutral" else [0.6, 0.8]) for t in takes}
    numbers = {t["id"]: {"pitch": 5.0 * int(t["id"][-1]) + 3 * (t["mood"] == "vui")} for t in takes}
    numbers["va-vui_00"]["pitch"] = 99.0  # it failed
    table = R.compare_candidates(takes, judged, voice, numbers)
    assert table["va-vui_0"] == {"score": 2.0, "passed": 0.75, "clear": (2 + 1) / (4 + 2),
                                 "likeness": pytest.approx(0.6), "effect": {"pitch": 3.0}}


def test_the_choice_from_two_rounds_becomes_the_references(tmp_path):
    for name, score in (("tuning", 1.0), ("tuning2", 3.0)):
        folder = tmp_path / name / "takes"
        folder.mkdir(parents=True)
        refs = [{"voice": "va", "mood": "neutral", "n": 0, "for": "vieneu", "how": {"preset": "A"}},
                {"voice": "va", "mood": "vui", "n": 0, "for": "vieneu", "vector": [score, 0.0],
                 "how": {"direction": "shared", "step": 0.4}}]
        (tmp_path / name / "refs.json").write_text(json.dumps(refs), encoding="utf-8")
        takes = [{"id": f"{m}{k}", "ref": f"va-{m}_0", "voice": "va", "mood": m, "text": f"Câu {k}"}
                 for m in ("neutral", "vui") for k in range(3)]
        write_jsonl(folder / "metadata.jsonl", takes)
        write_jsonl(folder / "judged.jsonl", [{"id": t["id"], "faults": [], "mood_score": score, "clear": True}
                                              for t in takes])
        write_jsonl(folder / "measures.jsonl", [{"id": t["id"], "voice": [1.0, 0.0], "profile": {"pitch": 1.0}}
                                                for t in takes])
    settle = ["settle", "--work", str(tmp_path), "--tuning", "tuning", "tuning2"]
    assert R.main(settle) == 0
    calm, glad = json.loads((tmp_path / "refs/refs.json").read_text(encoding="utf-8"))
    assert calm["mood"] == "neutral" and "vector" not in calm
    assert glad["vector"] == [3.0, 0.0] and glad["n"] == 0 and M.INSTRUCTIONS["vui"][0] in glad["how"]["acted_by"]
    assert glad["how"]["candidate"] == "tuning2/va-vui_0" and "preferred" not in glad["how"]
    assert R.main([*settle, "--prefer", "tuning/va-vui_0"]) == 0  # somebody has listened to them
    _, glad = json.loads((tmp_path / "refs/refs.json").read_text(encoding="utf-8"))
    assert glad["vector"] == [1.0, 0.0] and glad["how"]["preferred"]
    with pytest.raises(SystemExit, match="no candidate"):
        R.main([*settle, "--prefer", "tuning/va-vui_7"])


def test_the_acting_is_measured_against_neutral_readings_of_the_same_lines():
    rng = np.random.default_rng(2)
    acted, plain, numbers = [], [], {}
    for v, other in (("va", 5.0), ("vb", -3.0)):  # the two teachers differ, in every voice in another way
        for n in range(60):
            text, base = f"Câu {n}", rng.normal(400, 20)
            for k in range(2):
                plain.append({"id": f"p{v}{n}.{k}", "voice": v, "mood": "neutral", "text": text})
                numbers[f"p{v}{n}.{k}"] = {"pace": base + rng.normal(), "range": 8.0}
            mood = "neutral" if n < 20 else "buon"
            slower = 0 if n < 20 else -20 if n < 50 else 0  # some of the sad clips are not sad
            acted.append({"id": f"a{v}{n}", "voice": v, "mood": mood, "text": text})
            numbers[f"a{v}{n}"] = {"pace": base + other + rng.normal() + slower, "range": 9.0}
    names, away = R.from_calm(acted, plain, numbers)
    table = R.summary(names, away)
    for who in ("va", "vb", "all"):
        middle, low, high = table[who]["buon"]["pace"]
        assert middle == pytest.approx(-20, abs=1.5) and low <= middle <= high
        assert table[who]["buon"]["range"] == [0, 0, 0] and abs(table[who]["neutral"]["pace"][0]) < 0.5
    assert table["all"]["buon"]["clips"] == 80
    clear = R.clear_clips(names, away)
    assert min(clear[f"ava{n}"] for n in range(20, 50)) > 1 > max(clear[f"ava{n}"] for n in range(50, 60))
    assert not any(i in clear for i in ("ava0", "avb19"))  # neutral clips have no mood


# -- the runner


def test_the_runner_only_writes_into_its_own_folder(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    runner = importlib.import_module("run_moods")
    ran = []
    monkeypatch.setattr(runner, "run_step", lambda name, commands, work: ran.append((name, commands)) or 0)
    first, work = tmp_path / "vi", tmp_path / "vi/moods"
    for name in ("audio/aligner.pt", "vocab.json", "recognizer/loss.pt", "recognizer/loss_b.pt"):
        (first / name).parent.mkdir(parents=True, exist_ok=True)
        (first / name).write_text("x")
    where = ["--first", str(first), "--work", str(work), "--old-pack", str(first / "round2/pack")]
    with pytest.raises(SystemExit):
        runner.main(where)  # the acting needs VoxCPM2
    assert runner.main([*where, "--voxcpm-python", "p", "--voxcpm-model", "m", "--moods", "vui"]) == 0
    assert [n for n, _ in ran] == ["text", "acting", "study", "tuning", "synth", "align", "f0", "takes", "qc", "retry",
                                    "pack", "train"]
    commands = [c for _, cs in ran for c in cs]
    for c in commands:
        for a, b in zip(c, c[1:]):
            if a in ("--out", "--out-dir", "--takes", "--work", "--audio", "--meta", "--raw") and not b.isdigit():
                assert Path(b).is_relative_to(work), c
        assert "judge.pt" not in " ".join(c)
    assert (work / "takes/aligner.pt").exists() and (work / "tuning/takes/aligner.pt").exists()
    ran.clear()
    assert runner.main([*where, "--steps", "pack"]) == 0 and [n for n, _ in ran] == ["pack"]


def test_a_night_without_attention_goes_group_by_group_and_on_after_a_stop(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "scripts"))
    runner = importlib.import_module("run_moods")
    ran, broken = [], {}

    def run_step(name, commands, work):
        ran.append((name, " ".join(commands[0])))
        broken[name] = broken.get(name, 0) - 1
        return int(broken[name] >= 0)

    monkeypatch.setattr(runner, "run_step", run_step)
    monkeypatch.setattr(runner.time, "sleep", lambda s: None)
    first, work = tmp_path / "first", tmp_path / "moods"
    for name in ("audio/aligner.pt", "vocab.json", "recognizer/loss.pt", "recognizer/loss_b.pt"):
        (first / name).parent.mkdir(parents=True, exist_ok=True)
        (first / name).touch()
    night = ["--first", str(first), "--work", str(work), "--produce"]
    with pytest.raises(SystemExit):
        runner.main(night)  # there are no references yet
    (work / "refs").mkdir(parents=True)
    (work / "refs/refs.json").write_text("[]")

    every = [n for together in runner.PRODUCTION for n in together]
    names = lambda: [n for n, _ in ran]  # noqa: E731
    broken["qc"] = 2  # fails twice, so the night ends there
    assert runner.main(night) == 1
    assert sorted(names()) == sorted([*every[: every.index("qc")], "qc", "qc"])
    ran.clear()
    broken["retry"] = 1  # fails once
    assert runner.main(night) == 0
    assert names()[:4] == ["qc", "retry", "retry", "pack"] and sorted(names()[4:]) == sorted(every)
    ran.clear()
    assert runner.main(night) == 0 and not ran  # all is done

    assert runner.main([*night, "--moods", "vui", "gap"]) == 0  # not the same as the whole groups
    made = [text for n, text in ran if n == "synth"]
    assert [t.split("--moods ")[1].split(" --")[0] for t in made] == ["vui", "gap"]
    assert [t.split("--good ")[1].split()[0] for t in made] == [str(good) for good, *_ in runner.GROUPS]
    assert [m for _, *moods in runner.GROUPS for m in moods] == list(M.MOODS[1:])
