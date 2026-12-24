"""Evaluation of moods: measurements on synthetic voices, the classifier, the report, the page."""
from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")
pytest.importorskip("rapidfuzz")

from training.vi import evaluate_moods, mood_report
from training.vi import mood_metrics as moods
from training.vi.benchmark_systems import write_jsonl
from training.vi.eval_metrics import FS, HOP

VOICES = ("vf_mai_anh", "vm_duc_tri", "vf_kim_thanh", "vm_adam")


def voice(f0: np.ndarray, slope: float = 1.0, noise: float = 0.0) -> np.ndarray:
    """Harmonics that fall with 1 / k ** slope, with a pitch per 12.5 ms frame (0 = silence)."""
    hz = np.repeat(f0, HOP).astype(float)
    phase = 2 * np.pi * np.cumsum(hz) / FS
    x = sum(np.sin(k * phase) / k**slope * (k * hz < FS / 2) for k in range(1, 40))
    x = x + noise * np.random.default_rng(0).standard_normal(len(x))
    return (0.05 * x * (hz > 0)).astype(np.float32)


def wave(st: float = 0.0, width: float = 2.0, n: int = 120) -> np.ndarray:
    """A pitch that swings ``width`` semitones around 150 Hz + ``st`` semitones."""
    return 150 * 2 ** ((st + width * np.sin(np.arange(n) / 8)) / 12)


# -- names and folders ----------------------------------------------------------------------
@pytest.mark.parametrize(("name", "mood"), [
    (None, "neutral"), ("", "neutral"), ("0_binh_thuong", "neutral"), ("bình thường", "neutral"),
    ("1_vui", "vui"), ("Ân cần", "an_can"), ("5_buc_minh", "buc"), ("ngac_nhien", "ngac_nhien"),
])
def test_mood_names(name, mood):
    assert evaluate_moods.mood_name(name) == mood


def test_unknown_moods_are_refused():
    with pytest.raises(ValueError, match="unknown mood"):
        evaluate_moods.mood_name("vuive")


def test_folders_with_any_of_the_manifests(tmp_path):
    rows = [
        {"id": "a", "voice": "vf_x", "text": "[vui] Chào bạn.", "mood": "vui"},
        {"id": "b", "voice": "vf_x-buon", "text": "chào  bạn.", "audio_path": "vf_x/b.wav"},
        {"file": "c.wav", "voice": "vf_x", "style": "0_binh_thuong", "text": "Chào bạn."},
    ]
    write_jsonl(tmp_path / "metadata.jsonl", rows)
    clips = evaluate_moods.load_clips(tmp_path)
    assert [c["mood"] for c in clips] == ["vui", "buon", "neutral"]
    assert {c["voice"] for c in clips} == {"vf_x"}
    assert len({c["sid"] for c in clips}) == 1  # the same words
    assert clips[0]["text"] == "Chào bạn."
    assert [c["path"].name for c in clips] == ["a.wav", "b.wav", "c.wav"]
    write_jsonl(tmp_path / "picked.jsonl", [{"id": "b"}])
    assert [c["picked"] for c in evaluate_moods.load_clips(tmp_path)] == [False, True, False]
    with pytest.raises(SystemExit, match="none of"):
        evaluate_moods.load_clips(tmp_path / "nothing")


def clip(voice="vf_x", mood="neutral", sid="s", picked=True, path=None, **more) -> dict:
    return {"id": f"{voice}-{mood}-{sid}", "voice": voice, "mood": mood, "sid": sid, "text": sid,
            "picked": picked, "path": path, **more}


def test_choose_prefers_sentences_of_every_mood_and_keeps_their_neutral_reading(tmp_path):
    path = tmp_path / "x.wav"
    path.write_bytes(b"x")
    rows = [clip(sid=f"n{i}", path=path) for i in range(9)]
    rows += [clip(mood=m, sid=s, path=path) for s in ("both1", "both2")
             for m in ("neutral", "vui", "buon")]
    rows += [clip(mood="vui", sid=f"v{i}", path=path) for i in range(5)]
    rows += [clip(mood="vui", sid="both1", path=path, picked=False)] * 4
    out = evaluate_moods.choose(rows, 3)
    count = Counter((r["mood"], r["sid"]) for r in out)
    assert {s for m, s in count if m == "vui"} > {"both1", "both2"}
    assert len({s for m, s in count if m == "vui"}) == 3
    assert {("neutral", "both1"), ("neutral", "both2")} <= set(count)
    assert count["vui", "both1"] == 3  # not more than three takes
    assert next(r for r in out if r["sid"] == "both1" and r["mood"] == "vui")["picked"]


# -- measurements -----------------------------------------------------------------------------
def test_profile_measures_known_changes():
    base = moods.profile(voice(wave()), wave(), 6)
    higher = moods.profile(voice(wave(st=3)), wave(st=3), 6)
    assert higher["pitch"] - base["pitch"] == pytest.approx(3, abs=0.05)
    assert higher["range"] == pytest.approx(base["range"], abs=0.05)
    wider = moods.profile(voice(wave(width=4)), wave(width=4), 6)
    assert wider["range"] / base["range"] == pytest.approx(2, rel=0.02)
    assert wider["motion"] / base["motion"] == pytest.approx(2, rel=0.05)
    bright = moods.profile(voice(wave(), slope=0.5), wave(), 6)
    assert bright["tilt"] > base["tilt"] + 3
    breathy = moods.profile(voice(wave(), noise=0.5), wave(), 6)
    assert breathy["breath"] > base["breath"] + 3
    creak = np.full(120, 45.0)
    assert np.isfinite(moods.profile(voice(creak), creak, 6)["breath"])


def test_profile_of_pauses_pace_and_the_end():
    f0 = np.concatenate([wave(n=80), np.zeros(40), wave(n=80)])
    paused = moods.profile(voice(f0), f0, 10)
    assert paused["pause"] == pytest.approx(20, abs=2)
    f0 = wave(n=160)
    whole = moods.profile(voice(f0), f0, 10)
    assert whole["pause"] == 0
    assert paused["pace"] == pytest.approx(whole["pace"], abs=3)  # pauses do not count
    twice = moods.profile(voice(f0), f0, 20)
    assert twice["pace"] - whole["pace"] == pytest.approx(100 * np.log(2), abs=0.1)
    rising = np.concatenate([np.full(120, 150.0), np.linspace(150, 190, 30)])
    assert moods.profile(voice(rising), rising, 5)["final"] > 2
    assert moods.profile(np.zeros(FS, np.float32), np.zeros(80), 5) is None


def test_move_pitch_moves_height_and_range_only():
    pyworld = pytest.importorskip("pyworld")
    f0 = wave(width=2)
    x = voice(f0)
    y = moods.move_pitch(x, f0, 3.0, 0.7)
    assert len(y) == len(x)

    def pitch(z):
        found, _ = pyworld.harvest(z.astype(np.float64), FS, f0_floor=80, f0_ceil=400)
        st = 12 * np.log2(found[found > 0][20:-20])
        return np.median(st), np.subtract(*np.percentile(st, [90, 10]))

    (a, wide_a), (b, wide_b) = pitch(x), pitch(y)
    assert b - a == pytest.approx(3, abs=0.2)
    assert wide_b / wide_a == pytest.approx(0.7, rel=0.07)


def test_mood_clips_are_judged_at_the_pitch_of_their_neutral_reading():
    def profile(pitch, wide):
        return {"pitch": pitch, "range": wide}

    rows = [clip(sid="a", profile=profile(0.0, 8.0)), clip(mood="vui", sid="a", profile=None),
            clip(mood="vui", sid="a", profile=profile(4.04, 10.0)),
            clip(mood="buon", sid="a", profile=profile(-2.0, 3.0)),  # squashed: must stay so
            clip(mood="vui", sid="alone", profile=profile(4.0, 10.0))]
    assert evaluate_moods.calm_pitch(rows) == {0: (0.0, 1.0), 2: (-4.0, 0.8), 3: (2.0, 1.0)}


def test_identity_separates_the_mood_from_its_source():
    """Moods from another system: it is not the fault of a mood that the system sounds different."""
    def spoken_by(who, mood, sid, likeness, key):
        own = np.eye(2)[("a", "b").index(who)]
        return clip(who, mood, sid, key=key, speaker=(likeness * own + (1 - likeness) * 0.7).tolist())

    ref = [spoken_by(v, "neutral", s, 1.0, f"{v}{s}") for v in "ab" for s in "12"]
    rows = ref + [spoken_by("a", m, "3", 0.6, f"{m}3") for m in ("neutral", "vui")]
    out = evaluate_moods.report_identity(rows, ref)
    assert out["neutral"]["own"]["value"] == pytest.approx(1)
    assert out["source"]["own"]["value"] == pytest.approx(out["vui"]["own"]["value"])
    assert out["vui"]["own"]["value"] < 0.97
    assert "source" not in evaluate_moods.report_identity(ref, ref)


def test_differences_use_the_same_voice_and_words():
    rows = [clip(sid="a"), clip(sid="a"), clip(sid="b"), clip(mood="vui", sid="a"),
            clip(mood="vui", sid="new"), clip("vf_y", "vui", "a")]
    x = np.array([[1.0], [3.0], [50.0], [7.0], [9.0], [9.0]])
    at, diff = moods.against_neutral(rows, x)
    assert at == [3]
    assert diff.tolist() == [[5.0]]


# -- the classifier -----------------------------------------------------------------------------
def spoken(effect: float, seed: int = 0) -> tuple[list[dict], np.ndarray]:
    """Four voices read 12 sentences in three moods that change three numbers by ``effect``."""
    rng, rows, x = np.random.default_rng(seed), [], []
    shift = {"neutral": [0, 0, 0], "vui": [1, 1, 0], "buon": [-1, 0, 1]}
    for v, who in enumerate(VOICES):
        for s in range(12):
            for mood, d in shift.items():
                rows.append(clip(who, mood, f"s{s}"))
                x.append(10.0 * v + effect * np.array(d) + rng.normal(size=3))
    return rows, np.array(x)


def test_moods_are_told_in_an_unknown_voice_only_if_they_differ():
    for effect, low, high in ((5.0, 0.95, 1.0), (0.0, 0.15, 0.52)):
        rows, x = spoken(effect)
        said = moods.tell_moods(rows, moods.by_voice(rows, x))
        assert low <= np.mean([s == r["mood"] for s, r in zip(said, rows)]) <= high


def test_the_classifier_never_trains_on_the_voice_or_sentence_it_judges(monkeypatch):
    rows, x = spoken(1.0)
    x = np.arange(len(rows), dtype=float)[:, None] * np.ones(3)
    trained: list[list[int]] = []

    class Spy(moods.MoodModel):
        def __init__(self, numbers, names):
            trained.append(numbers[:, 0].astype(int).tolist())
            super().__init__(numbers + np.random.default_rng(0).normal(size=numbers.shape), names)

        def __call__(self, numbers):
            for i in numbers[:, 0].astype(int):
                assert not any(rows[j]["voice"] == rows[i]["voice"] or rows[j]["sid"] == rows[i]["sid"]
                               for j in trained[-1])
            return super().__call__(numbers)

    monkeypatch.setattr(moods, "MoodModel", Spy)
    assert None not in moods.tell_moods(rows, x)


def test_another_system_is_judged_by_the_model_of_the_teacher():
    rows, x = spoken(5.0)
    flat, y = spoken(0.0, seed=1)  # a system whose moods all sound the same
    x, y = moods.by_voice(rows, x), moods.by_voice(flat, y)
    said = moods.tell_moods(rows, x, flat, y)
    assert np.mean([s == r["mood"] for s, r in zip(said, flat)]) < 0.55
    line = moods.confusion(flat, said)
    assert sum(sum(v.values()) for v in line.values()) == len(flat)


def test_voice_likeness_ignores_the_same_sentence():
    ref_rows = [clip("a", sid="1"), clip("a", sid="2"), clip("b", sid="1"), clip("b", sid="2")]
    ref = np.array([[1, 0.1], [1, 0], [0, 1], [0.1, 1]], float)
    like = moods.voice_likeness([clip("a", "vui", "1"), clip("b", "vui", "2")],
                                np.array([[1, 0.2], [1, 0.1]]), ref_rows, ref)
    assert like[0]["right"] and not like[1]["right"]
    assert like[0]["own"] == pytest.approx(1 / np.hypot(1, 0.2))
    assert moods.voice_likeness([clip("a", sid="1")], ref[:1], ref_rows[:2], ref[:2]) == [None]


# -- report and page ------------------------------------------------------------------------------
def test_only_more_than_the_error_of_the_measure_counts_as_damage():
    def more(value, lo, hi):
        return {"value": value, "lo": lo, "hi": hi}

    found = {"vui": more(0.057, 0.025, 0.079), "gap": more(0.215, 0.157, 0.267),
             "buon": more(0.028, -0.009, 0.064)}
    clear, unsure = mood_report.increases(found, 6).split("; “")
    assert "tăng rõ" in clear and "gấp" in clear and "+21,5" in clear
    assert unsure.startswith("vui") and "sai số" in unsure
    assert "buồn" not in clear + unsure
    assert "tăng rõ ở “vui”" in mood_report.increases({"vui": found["vui"]}, 0)
    assert mood_report.increases({"buon": found["buon"]}, 6).startswith("chưa thấy")


@pytest.fixture()
def folder(tmp_path):
    """Four voices, two takes of five sentences in three moods; "vui" is higher, "buon" lower."""
    rows = []
    for v, who in enumerate(VOICES):
        for s, text in enumerate(("Tôi đi học.", "Trời đẹp quá.", "Mẹ đang nấu cơm.", "Xe đến rồi.",
                                  "Bạn ăn chưa?")):
            for mood, st in (("neutral", 0), ("vui", 3), ("buon", -2)):
                for take in range(2):
                    name = f"{who}-{mood}-{s}.{take}"
                    f0 = wave(st + 2.37 * v + 0.2 * s + 0.1 * take, 2 + 0.1 * take, 90 + 6 * take)
                    sf.write(tmp_path / f"{name}.wav", voice(f0), FS)
                    np.save(tmp_path / f"{name}.npy", f0)
                    rows.append({"id": name, "voice": who, "mood": mood, "text": text})
    write_jsonl(tmp_path / "clips.jsonl", rows)
    return tmp_path


def test_report_from_a_folder(folder, tmp_path, monkeypatch):
    pytest.importorskip("pyworld")

    def pitch_contours(rows, cache, device):
        for r in rows:
            f0 = np.load(r["path"].with_suffix(".npy"))
            cache.add(f"f0:{r['key']}", f0.tolist())

    def transcripts(rows, models, cache, device):  # sad speech is not understood
        for r in rows:
            text = "" if r["mood"] == "buon" else r["text"]
            cache.add(evaluate_moods.asr_key(models[0], r["key"], None), text)

    def judge_sounds(rows, path, vocab, cache, device):  # and happy speech loses the tone "sac"
        for r in rows:
            heard = "ngang" if r["mood"] == "vui" else "sac"
            cache.add(f"judge:{r['key']}", [["onset", "t", "t", 0, 0.9], ["tone", "sac", heard, 0, 0.5]])

    def judge_calm(rows, path, vocab, cache, device):  # at a calm pitch they are right again
        for r in rows:
            r["calm"] = f"calm:{r['key']}"
            cache.add(r["calm"], [["tone", "sac", "sac", 0, 0.5]])

    def speakers(rows, cache, device):
        for r in rows:
            v = np.eye(4)[VOICES.index(r["voice"])] + 0.1
            cache.add(f"speaker:{r['key']}", v.tolist())

    for f in (pitch_contours, transcripts, judge_sounds, judge_calm, speakers):
        monkeypatch.setattr(evaluate_moods, f.__name__, f)
    vocab = tmp_path / "vocab.json"
    vocab.write_text("{}")
    out = tmp_path / "report"
    command = ["report", "--teacher", str(folder), "--ours", str(folder), "--asr", "zip", "--vocab",
               str(vocab), "--cache", str(tmp_path / "cache.jsonl"), "--out", str(out)]
    assert evaluate_moods.main(command) == 0
    r = json.loads((out / "moods.json").read_text(encoding="utf-8"))
    happy = r["profile"]["teacher"]["vui"]["pitch"]
    assert happy["value"] == pytest.approx(3, abs=0.1) and happy["lo"] > 2.5
    assert r["profile"]["ours"]["vm_adam/buon"]["pitch"]["value"] == pytest.approx(-2, abs=0.1)
    telling = r["telling"]["ours"]["new_voice"]
    assert telling["chance"] == pytest.approx(1 / 3)
    assert telling["right"]["value"] == 1
    assert r["identity"]["teacher"]["vui"]["right"]["value"] == 1
    clear = r["clarity"]["teacher"]
    assert clear["buon"]["zip/ser"]["more"]["value"] == 1
    assert clear["vui"]["zip/ser"]["more"]["value"] == 0
    assert clear["vui"]["tone/sac"]["rate"]["value"] == 1
    assert clear["vui"]["judge/tone"]["more"]["value"] == 1
    assert clear["vui"]["calm/tone"]["more"]["value"] == 0
    assert r["variety"]["teacher"]["neutral"]["pitch"]["value"] > 0
    text = (out / "MOODS.md").read_text(encoding="utf-8")
    assert "chọn bừa được 33%" in text
    assert "không có nghĩa là người nghe cảm được" in text
    assert "“buồn” **+100,0" in text
    assert "Lưu ý:" not in text  # every sentence was read in every mood


def test_page_is_balanced_and_complete(folder, tmp_path):
    out = tmp_path / "page"
    command = ["page", "--clips", str(folder), "--picks", "24", "--pairs", "16", "--out", str(out)]
    assert evaluate_moods.main(command) == 0
    page = (out / "index.html").read_text(encoding="utf-8")
    assert "http" not in page  # nothing is loaded or sent
    data = json.loads(page.split("const D = ")[1].split(";\nconst $")[0].replace("<\\/", "</"))
    assert data["short"]["size"] == [15, 12] and data["full"]["size"] == [24, 16]
    for n in (15, 24):  # both versions are balanced
        assert set(Counter(p["mood"] for p in data["picks"][:n]).values()) == {n // 3}
        assert max(Counter(p["voice"] for p in data["picks"][:n]).values()) <= n // 4 + 1
    assert len({p["text"] for p in data["picks"]}) == 5
    assert [m for m, _ in data["moods"]] == ["neutral", "vui", "buon"]
    assert data["fair"]
    assert set(Counter(p["mood"] for p in data["pairs"][:12]).values()) == {6}
    assert all(p["mood"] != "neutral" and p["clips"][0] != p["clips"][1] for p in data["pairs"])
    assert data["names"] == ["có cảm xúc", "bình thường"]


def test_pairs_of_two_versions_have_the_same_mood_and_words():
    rows = [clip(v, m, s, take=0) for v in VOICES for m in ("neutral", "vui") for s in "ab"]
    other = [{**r, "id": f"{r['id']}-new"} for r in rows if r["sid"] == "a"]
    pairs = mood_report.pick_pairs(rows, other, 6)
    assert len(pairs) == 6
    assert all(a["sid"] == b["sid"] == "a" and a["mood"] == b["mood"] and b["id"].endswith("new")
               for a, b in pairs)


def test_words_that_give_the_mood_away_come_last():
    rows = [clip(mood=m, sid="same", take=0) for m in ("neutral", "vui", "buon")]
    rows += [clip(mood="vui", sid="hurray", take=0), clip(sid="hurray", take=0)]
    assert [r["sid"] for r in mood_report.pick_moods(rows, 3)] == ["same"] * 3
    again = [{**r, "take": 1} for r in rows[:3]]  # second takes of the fair sentence come next
    assert [r["sid"] for r in mood_report.pick_moods(rows + again, 6)] == ["same"] * 6
    (happy, plain), *_ = mood_report.pick_pairs(rows, None, 1)
    assert (happy["sid"], plain["mood"]) == ("hurray", "neutral")  # words written for the mood


def test_render_reads_every_text_neutrally_and_in_its_mood(tmp_path, monkeypatch):
    from training import hub

    export = tmp_path / "export"
    (export / "voices").mkdir(parents=True)
    (export / "m_fp32.onnx").write_bytes(b"")
    for name in ("vf_a", "vf_a-vui", "vf_a-buon"):
        np.zeros(4, np.float32).tofile(export / "voices" / f"{name}.bin")

    spoken = []

    class Backend:
        def __init__(self, *args, **kwargs):
            pass

        def synthesize(self, text, voice, voice_path, style):
            assert voice == "vf_a" and voice_path.name == "vf_a.bin"
            spoken.append((text, style.mood, style.seed))
            return np.zeros(2400, np.float32)

    monkeypatch.setattr(hub, "OnnxBackend", Backend)
    texts = [{"id": "1", "text": "Vui quá!", "mood": "vui"},
             {"id": "2", "text": "Mai gọi lại nhé.", "mood": "neutral"},
             {"id": "3", "text": "Vui dữ thần!", "mood": "vui", "voices": ["vf_southern"]}]
    write_jsonl(tmp_path / "texts.jsonl", texts)
    out = tmp_path / "ours"
    command = ["render", "--export", str(export), "--texts", str(tmp_path / "texts.jsonl"), "--out",
               str(out)]
    evaluate_moods.main(command)
    clips = evaluate_moods.load_clips(out)
    read = {(c["id"].rsplit("-", 1)[1], c["mood"]) for c in clips}
    assert read == {("1.0", "neutral"), ("1.0", "vui"), ("2.0", "neutral"), ("2.0", "vui"),
                    ("2.0", "buon")}
    assert all(c["path"].exists() for c in clips)
    assert ("Vui quá!", "", 0) in spoken  # neutral: no mood is asked for
    spoken.clear()
    evaluate_moods.main([*command, "--takes", "2"])
    assert {seed for *_, seed in spoken} == {0, 1} and len(spoken) == 10
