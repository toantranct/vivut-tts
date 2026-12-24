from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("sea_g2p")
pytest.importorskip("rapidfuzz")
sf = pytest.importorskip("soundfile")

from vivut.text.textnorm_vi import TONE_IDS, VI_TOKEN_IDS, phonemize_vi
from training.vi import benchmark_systems as systems
from training.vi import eval_metrics as metrics
from training.vi import eval_report, evaluate
from training.vi.eval_metrics import FS, HOP

VOICES = systems.load_voices()[:2]


def vowel(seconds: float = 1.0, f0: float = 150.0, level: float = 0.1) -> np.ndarray:
    t = np.arange(int(seconds * FS)) / FS
    x = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 8))
    return (level * x / np.abs(x).max()).astype(np.float32)


# -- statistics ---------------------------------------------------------------------------
def test_estimate_is_a_ratio_of_sums_with_an_interval_around_it():
    e = metrics.estimate([[1, 10], [0, 30], [2, 20], [3, 40]], ["a", "b", "c", "d"])
    assert e["value"] == pytest.approx(6 / 100)
    assert e["lo"] <= e["value"] <= e["hi"]
    assert (e["n"], e["total"]) == (4, 100)


def test_two_voices_of_one_sentence_are_one_draw():
    one = metrics.estimate([[0, 10], [5, 10]], ["a", "b"])
    twice = metrics.estimate([[0, 10], [5, 10]] * 2, ["a", "b"] * 2)
    assert (twice["lo"], twice["hi"]) == (one["lo"], one["hi"])  # not narrower


def test_no_errors_and_only_errors_still_have_an_interval():
    none = metrics.estimate([[0, 50], [0, 50]], ["a", "b"])
    assert (none["value"], none["hi"]) == (0, pytest.approx(0.03))
    every = metrics.estimate([[50, 50], [50, 50]], ["a", "b"])
    assert (every["value"], every["lo"]) == (1, pytest.approx(0.97))
    assert metrics.estimate([[0, 0]], ["a"])["value"] is None


def test_difference_is_paired_and_uses_common_sentences_only():
    x, sids = [[1, 10], [4, 10], [9, 10]], ["a", "b", "c"]
    same = metrics.difference(x, sids, x, sids)
    assert (same["value"], same["lo"], same["hi"]) == (0, 0, 0)
    d = metrics.difference(x, sids, [[0, 10], [3, 10]], ["b", "a"])
    assert d["n"] == 2
    assert d["value"] == pytest.approx(0.25 - 0.15)


# -- the signal -----------------------------------------------------------------------------
def test_noise_has_the_asked_level_and_is_the_same_for_a_sentence():
    x = vowel()
    noise = metrics.add_noise(x, 5, "s1") - x
    assert 20 * np.log10(np.sqrt(np.mean(x**2)) / noise.std()) == pytest.approx(5, abs=0.3)
    louder = metrics.add_noise(2 * x, 5, "s1") - 2 * x
    np.testing.assert_allclose(louder, 2 * noise, atol=2e-3)
    assert np.abs(metrics.add_noise(x, 5, "s2") - x - noise).max() > 0.01


def test_small_differences_are_only_looked_for_in_noise():
    def heard(suite, name):
        return evaluate.conditions(suite, name, main="fp32")

    assert heard("test", "teacher") == heard("test", "fp32") == (None, 5, 0)
    assert heard("test", "mms") == heard("test", "int8") == (None, 0)
    assert heard("test", "dur_f0") == heard("test", "stream") == (0,)
    assert heard("pairs", "fp32") == (None,)


def test_group_rows_by_region_voice_and_foreign_voice():
    rows = [{"voice": VOICES[0]["name"]}, {"voice": None, "own_voice": "Quỳnh Anh"},
            {"voice": None, "own_voice": None}]
    assert evaluate.group_rows(rows, VOICES) == {
        "all": [0, 1, 2], VOICES[0]["region"]: [0], VOICES[0]["name"]: [0], "Quỳnh Anh": [1],
    }


def test_split_long_cuts_in_the_pause():
    x = np.concatenate([vowel(20), np.zeros(FS // 2, np.float32), vowel(15)])
    parts = metrics.split_long(x)
    assert len(parts) == 2
    np.testing.assert_array_equal(np.concatenate(parts), x)
    assert 20 <= len(parts[0]) / FS <= 20.5
    assert len(metrics.split_long(vowel(3))) == 1


def test_clicks_are_found_and_a_vowel_has_none():
    x = vowel()
    assert metrics.count_clicks(x) == 0
    x[12000] += 0.2
    assert metrics.count_clicks(x) == 1


@pytest.mark.parametrize(
    ("name", "wav"),
    [
        ("silence", np.concatenate([vowel(0.5), np.zeros(36000, np.float32), vowel(0.5)])),
        ("clipping", np.clip(20 * vowel(2), -0.99, 0.99)),
        ("length", vowel(9)),
        ("silent", np.zeros(2 * FS, np.float32)),
        ("nan", np.where(np.arange(2 * FS) == 5000, np.nan, vowel(2))),
    ],
)
def test_inspect_audio_names_the_problem(name, wav):
    assert name in metrics.inspect_audio(wav, expected_s=2.0)["problems"]


def test_inspect_audio_accepts_clean_speech():
    x = np.concatenate([np.zeros(1200, np.float32), vowel(2), np.zeros(2400, np.float32)])
    out = metrics.inspect_audio(x, expected_s=2.0)
    assert out["problems"] == []
    assert out["speech_s"] == pytest.approx(2.0, abs=0.05)
    assert out["level_db"] == pytest.approx(20 * np.log10(np.sqrt(np.mean(vowel(2) ** 2))), abs=0.3)


def test_comma_pauses_counts_only_real_pauses():
    ipa = phonemize_vi("táo, lê, mận.")
    pause, closure = np.zeros(FS // 4, np.float32), np.zeros(FS // 12, np.float32)
    x = np.concatenate([vowel(0.4), pause, vowel(0.4), closure, vowel(0.4)])
    assert metrics.comma_pauses(x, ipa) == (1, 2)
    assert metrics.comma_pauses(x, phonemize_vi("một câu ngắn.")) == (0, 0)


# -- what was heard ---------------------------------------------------------------------------
def test_count_errors_tells_sounds_from_tones():
    ref = phonemize_vi("má tôi đi chợ")
    right = metrics.count_errors(ref, "Má tôi đi chợ.")
    assert (right["per"], right["ser"], right["ter"]) == ((0, 13), (0, 4), (0, 4))
    tone = metrics.count_errors(ref, "mà tôi đi chợ")
    assert (tone["per"][0], tone["ser"][0], tone["ter"]) == (1, 1, (1, 4))
    assert (tone["tone"], tone["nasal"]) == ((1, 4), (0, 1))
    sound = metrics.count_errors(ref, "bá tôi đi chợ")
    assert (sound["per"][0], sound["ser"][0], sound["ter"]) == (1, 1, (0, 3))
    assert (sound["tone"], sound["nasal"]) == ((0, 4), (1, 1))


def test_a_hallucinated_transcript_is_at_most_all_wrong():
    e = metrics.count_errors(phonemize_vi("dạ"), "Hãy đăng ký kênh để không bỏ lỡ những video")
    assert e["per"][0] == e["per"][1]
    assert e["ser"] == (1, 1)


@pytest.mark.parametrize(
    ("kind", "word", "heard", "expected"),
    [
        ("tone", "mãi", "Tôi vừa nghe chữ mải đấy", (False, False)),
        ("tone", "mãi", "tôi vừa nghe chữ bãi đấy", (True, False)),
        ("stop", "mắt", "tôi vừa nghe chữ mặt đấy", (False, False)),
        ("coda", "cát", "tôi vừa nghe chữ các đấy", (False, False)),
        ("coda", "cát", "tôi vừa nghe chữ mát đấy", (True, False)),
        ("onset", "tha", "vừa nghe chữ tha đấy", (True, True)),
        ("onset", "tha", "tôi vừa nghe chữ đấy", (False, False)),
    ],
)
def test_score_pair_looks_at_the_contrast(kind, word, heard, expected):
    row = {"kind": kind, "at": 4, "ipa": phonemize_vi(f"Tôi vừa nghe chữ {word} đấy.")}
    assert metrics.score_pair(row, heard) == expected
    if word in ("mãi", "cát"):  # the two sounds are one in the south
        assert metrics.score_pair(row, heard, "Nam")[0]


def test_the_published_rule_only_reads_the_tone_mark_of_the_last_word():
    assert metrics.score_pair_published("mỡ", "Từ tiếp theo là lỡ.")
    assert not metrics.score_pair_published("mỡ", "Từ tiếp theo là mở.")
    assert metrics.score_pair_published("ma", "từ tiếp theo là mơ")
    assert not metrics.score_pair_published("ma", "")


def test_align_tokens_finds_the_segments():
    tone = next(iter(TONE_IDS))
    ids = np.array([0, 50, tone, 43, 16, 55, tone, 43, 0])
    seg = np.array([0, 1, -100, 2, 0, 3, -100, 2, 0])  # h a, m a with a pause class at 0
    truth = [0] * 4 + [1] * 5 + [2] * 8 + [3] * 6 + [2] * 9 + [0] * 3  # no pause between words
    logp = np.full((len(truth), 4), np.log(0.02))
    logp[np.arange(len(truth)), truth] = np.log(0.94)
    assert metrics.align_tokens(logp, ids, seg).tolist() == [4, 5, 0, 8, 0, 6, 0, 9, 3]


def test_align_tokens_survives_audio_that_is_too_short():
    seg = np.array([1, 2, 3, 1, 2, 3])
    assert metrics.align_tokens(np.zeros((2, 4)), np.arange(40, 46), seg).sum() == 2


def test_judged_part_finds_the_syllable():
    heard = [
        ["onset", "l", "l", 0, 0.9], ["tone", "sac", "sac", 0, 0.9], ["coda", "-n", "-ŋ", 0, 0.2],
        ["tone", "nga", "hoi", 1, 0.3], ["coda", "-n", "-n", 1, 0.8],
    ]
    assert evaluate.judged_part(heard, 0, "tone")
    assert not evaluate.judged_part(heard, 0, "coda")
    assert not evaluate.judged_part(heard, 1, "tone")
    assert evaluate.judged_part(heard, 1, "coda")
    assert not evaluate.judged_part(heard, 1, "onset")  # it has none
    # Hỏi and ngã, final n and ng are one sound in the south.
    assert evaluate.judged_part(heard, 0, "coda", "Nam") and evaluate.judged_part(heard, 1, "tone", "Nam")
    assert not evaluate.judged_part(heard, 0, "coda", "Bắc")

    def accuracy(region):
        out = evaluate.summarize_judge([{"sid": "s", "voice": "v"}], [heard], {"all": [0]}, {"v": region})
        return out["accuracy"]["all"], out["confusions"]["all"]

    north, mistakes = accuracy("Bắc")
    assert [north[k]["value"] for k in ("tone", "coda", "syllable", "hoi_nga")] == [0.5, 0.5, 0, 0]
    assert north["p_coda"]["value"] == pytest.approx(0.5)
    assert sorted(mistakes) == [["coda", "-n", "-ŋ", 1, 2], ["tone", "nga", "hoi", 1, 1]]
    south, mistakes = accuracy("Nam")
    assert [south[k]["value"] for k in ("tone", "coda", "syllable", "hoi_nga")] == [1, 1, 1, 0]
    assert not mistakes


def test_warp_follows_a_stretched_sequence():
    a = np.arange(20, dtype=np.float64)[:, None]
    i, j = metrics.warp(a, np.repeat(a, 2, axis=0))
    np.testing.assert_array_equal(i, j // 2)
    assert (i[0], j[0], i[-1], j[-1]) == (0, 0, 19, 39)


# -- text -------------------------------------------------------------------------------------
def test_expand_lists_every_accepted_reading():
    readings = ["ba phút hai", "ba phút tư", "ba hai", "ba tư"]
    assert metrics.expand("ba( phút|) (hai|tư)") == readings
    assert metrics.expand("không đổi") == ["không đổi"]


def test_stress_cases_are_well_formed():
    cases = systems.read_jsonl(systems.SUITES["stress"])
    assert len({c["id"] for c in cases}) == len(cases) >= 100
    assert max(Counter(c["text"] for c in cases).values()) == 1
    for c in cases:
        assert {"id", "set", "category", "text"} <= set(c)
        assert c["set"] == "dev" or "expected" in c
        for reading in metrics.expand(c.get("expected", "")):
            assert not any(ch.isdigit() or ch in "()|" for ch in reading), c["id"]


def test_minimal_pairs_point_at_their_word():
    rows = systems.read_jsonl(systems.SUITES["pairs"])
    assert Counter(r["set"] for r in rows)["tv48"] == 48
    for r in rows:
        assert r["text"].lower().rstrip(".?").split()[r["at"]] == r["word"], r["id"]


def test_texts_without_words_stay_in_the_stress_suite(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    systems.write_jsonl(corpus, [{"id": "s", "split": "test", "text": "Có 5 người."}])
    texts = systems.load_texts(corpus, "test")
    assert texts[0] == {"id": "s", "suite": "test", "text": "có năm người."}
    stress = [t for t in texts if t["suite"] == "stress"]
    assert len(stress) == len(systems.read_jsonl(systems.SUITES["stress"]))


def test_stress_cases_are_read_again_and_as_a_stream(tmp_path):
    calls = []

    def speak(text: str, voice: str, stream: bool = False) -> np.ndarray:
        calls.append(stream)
        if text == "boom":
            raise ValueError("too long")
        return np.full(FS + 240 * stream, 0.1, np.float32)

    case = {"id": "a", "suite": "stress", "text": "xin chào"}
    row = evaluate.speak_case(speak, case, "v", tmp_path)
    assert (row["error"], row["finite"], row["repeat"]) == (None, True, 0)
    assert row["stream_s"] == pytest.approx(0.01)
    assert (tmp_path / "v-a.wav").exists()
    row = evaluate.speak_case(speak, {**case, "text": "boom"}, "v", tmp_path)
    assert row["error"] == "ValueError: too long"
    calls.clear()
    row = evaluate.speak_case(speak, {**case, "suite": "pairs"}, "v", tmp_path)
    assert (row["error"], calls) == (None, [False])


def test_a_failing_side_step_does_not_stop_the_evaluation(capsys):
    def fail():
        raise ValueError("no pitch")

    def out_of_time():
        raise evaluate.OutOfTime

    evaluate.side_step("pitch", fail)
    assert "WITHOUT pitch: ValueError: no pitch" in capsys.readouterr().out
    with pytest.raises(evaluate.OutOfTime):
        evaluate.side_step("judge", out_of_time)


def test_track_pitch_with_the_real_tracker(tmp_path):
    pytest.importorskip("torchfcpe")
    row = {"id": "a", "voice": "v", "path": tmp_path / "a.wav"}
    evaluate.save_wav(row["path"], vowel(1.0, f0=180.0))
    cache = evaluate.Cache(tmp_path / "cache.jsonl")
    args = SimpleNamespace(device="cpu", onnx_dir=None)
    evaluate.track_pitch(args, [("teacher", row, "key")], cache)
    f0 = np.array(cache.rows["f0:key"])
    assert len(f0) == FS // HOP
    assert np.median(f0[f0 > 0]) == pytest.approx(180, rel=0.03)


def test_score_normalizer_compares_what_is_spoken():
    cases = [
        {"id": "a", "set": "dev", "text": "Có 5 người.", "expected": "Có năm người."},
        {"id": "b", "set": "dev", "text": "Có 5 người.", "expected": "Có sáu người."},
        {"id": "c", "set": "dev", "text": "Không có số."},
    ]
    assert [(r["id"], r["ok"], r["raw_ok"]) for r in metrics.score_normalizer(cases)] == [
        ("a", True, True), ("b", False, False),
    ]


def test_the_first_run_of_a_held_out_set_is_kept(tmp_path):
    row = {"id": "h", "set": "new", "text": "t", "read": "r", "expected": "e", "raw_ok": False}
    path = tmp_path / "first.json"
    assert evaluate.freeze_first_run([{**row, "ok": False}], path)["new"]["ok"] == 0
    later = evaluate.freeze_first_run([{**row, "ok": True}], path)["new"]
    assert later["ok"] == 0
    assert later["wrong"] == ["h"]
    # A set that was run before this file existed carries its results.
    done = {**row, "set": "older", "ok": True, "first_run": False, "first_run_before_fixes": True}
    older = evaluate.freeze_first_run([done], path)["older"]
    assert (older["ok"], older["before"], older["date"]) == (0, 1, None)


def test_binomial_interval():
    e = metrics.binomial(60, 75)  # Wilson
    assert (e["value"], e["lo"], e["hi"]) == pytest.approx((0.8, 0.6959, 0.8749), abs=1e-3)
    assert metrics.binomial(5, 5)["hi"] == 1
    assert eval_report.share(60, 75) == "60/75 (80,0% [69,6–87,5])"


# -- other systems ------------------------------------------------------------------------------
def test_plan_clips_gives_every_voice_to_the_teacher_and_rotates_the_others():
    texts = [{"id": f"s{i}", "suite": "test", "text": "a"} for i in range(4)]
    texts += [
        {"id": "p", "suite": "pairs", "set": "tv48", "text": "b"},
        {"id": "q", "suite": "pairs", "set": "own", "text": "b"},
        {"id": "x", "suite": "stress", "text": "c"},
        {"id": "y", "suite": "stress", "text": "."},  # nothing to say
    ]
    names = [v["name"] for v in VOICES]
    teacher = systems.plan_clips("turbo_gpu", texts, VOICES)
    assert Counter(c["sid"] for c in teacher) == {
        "s0": 2, "s1": 2, "s2": 2, "s3": 2, "p": 2, "q": 1, "x": 1,
    }
    rotated = systems.plan_clips("turbo_int8", texts, VOICES)
    assert [c["voice"] for c in rotated] == [*names, *names, names[0]]
    assert rotated[0]["own_voice"] == VOICES[0]["teacher"]
    single = systems.plan_clips("mms", texts, VOICES)
    assert {c["voice"] for c in single} == {None}
    assert {c["sid"] for c in rotated + single} == {"s0", "s1", "s2", "s3", "p"}
    assert len({c["id"] for c in teacher}) == len(teacher)


def test_one_failing_system_does_not_stop_the_others(tmp_path, monkeypatch, capsys):
    made = []

    def make_audio(system, clips, out, **kwargs):
        if system == "nano":
            raise OSError("no model")
        made.append(system)

    monkeypatch.setattr(systems, "make_audio", make_audio)
    corpus = tmp_path / "corpus.jsonl"
    systems.write_jsonl(corpus, [{"id": "s", "split": "test", "norm": "xin chào."}])
    command = ["--corpus", str(corpus), "--out", str(tmp_path / "out"), "--systems"]
    assert systems.main([*command, "piper", "nano", "mms"]) == 1
    assert made == ["mms"]
    out = capsys.readouterr().out
    assert "[piper] skipped" in out and "[nano] OSError: no model" in out


def test_speeds_are_kept_unless_the_machine_was_busy(tmp_path):
    assert not systems.measured(tmp_path)
    for busy, kept in ((0.1, True), (0.8, False)):
        speed = {"threads": {"1": {"cpu_busy": 0.0}, "4": {"cpu_busy": busy}}}
        (tmp_path / "speed.json").write_text(json.dumps(speed), encoding="utf-8")
        assert systems.measured(tmp_path) == kept


def test_child_writes_audio_and_times_the_first_chunk(tmp_path, monkeypatch):
    class Fake:
        sr = 16000

        def __init__(self, job):
            pass

        def stream(self, text, voice):
            yield np.zeros(1600)
            yield np.zeros(1600)

    monkeypatch.setitem(systems.ADAPTERS, "mms", Fake)
    clip = {"id": "c", "text": "a", "own_voice": None}
    job = {"system": "mms", "clips": [clip], "speed": [clip], "repeats": 3, "out": str(tmp_path)}
    result = systems.child(job)
    assert sf.info(tmp_path / "c.wav").frames == 3200
    assert [audio for _, _, audio in result["runs"]] == [0.2] * 3
    assert all(0 < first <= total for first, total, _ in result["runs"])
    assert result["peak_mb"] > 10


# -- the whole report ----------------------------------------------------------------------------
class SerialPool:
    def __init__(self, *_):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def map(self, f, items, chunksize=1):
        return map(f, items)


@pytest.fixture()
def finished_run(tmp_path, monkeypatch):
    """Teacher, PyTorch model, two ONNX builds, a folder of foreign audio, and transcripts that
    repeat the text."""
    pytest.importorskip("pyworld")
    monkeypatch.setattr(evaluate, "ProcessPoolExecutor", SerialPool)
    monkeypatch.setitem(systems.SUITES, "zerobench", tmp_path / "missing.jsonl")
    pack, out, other, onnx = (tmp_path / d for d in ("pack", "eval", "systems", "export"))
    for d in (pack, out, onnx, other / "rival", other / "vivut-vi_fp32"):
        d.mkdir(parents=True)
    for name, size in (("vi_int8", 1000), ("vi_fp32", 3000)):
        (onnx / f"{name}.onnx").write_bytes(bytes(size))
    texts = {"s0": "tôi đi học.", "s1": "trời hôm nay, đẹp quá.", "s2": "một tòa nhà to."}
    models = ["large-v3", "phowhisper"]
    clips, audio, cache = [], [], evaluate.Cache(tmp_path / "cache.jsonl")
    frames = 0

    def hear(row: dict, text: str, f0: float = 150.0) -> None:
        key = evaluate.audio_key(row)
        for model in models:
            for snr in (None, *evaluate.SNRS):
                cache.add(evaluate.asr_key(model, key, snr), text)
        n = -(-len(evaluate.load_audio(row)) // HOP)
        cache.add(f"f0:{key}", [f0 + 1] * n)  # the coarse contour is a little off

    for v, voice in enumerate(VOICES):
        for s, (sid, text) in enumerate(texts.items()):
            f0 = 130.0 + 60 * v + 5 * s
            wav = vowel(0.9 + 0.1 * s, f0)
            wav = np.pad(wav, (0, -len(wav) % HOP))
            n = len(wav) // HOP
            clip = {"id": f"{voice['name']}-{sid}", "voice": voice["name"], "spk_id": v,
                    "split": "test", "text": text, "tok_off": 0,
                    # The teacher did not pause, so the aligner took the comma out.
                    "ipa": phonemize_vi(text.replace(",", "")),
                    "n_tok": 1, "frame_off": frames, "n_frames": n}
            clips.append(clip)
            audio.append((wav * 32768).astype(np.int16))
            frames += n
            hear({"pcm": audio[-1]}, text, f0)
            for name in (*evaluate.RUNGS, "vi_fp32", "vi_int8"):
                path = out / "audio" / name / f"{clip['id']}.wav"
                longer = 0.02 if name == "vi_int8" else 0.0
                evaluate.save_wav(path, vowel(1.0 + 0.1 * s + longer, f0 + 5))
                hear({"path": path}, "" if name == "vi_int8" else text, f0 + 5)
    systems.write_jsonl(pack / "clips.jsonl", clips)
    np.save(pack / "audio.npy", np.concatenate(audio))
    np.save(pack / "feats.npy", np.zeros((frames, 56), np.float32))
    for name in ("tokens", "durs"):
        np.save(pack / f"{name}.npy", np.zeros(1, np.int16))
    corpus = tmp_path / "corpus.jsonl"
    systems.write_jsonl(corpus, [{"id": s, "split": "test", "norm": t} for s, t in texts.items()])

    # A folder as another team would deliver it: own ids for the pairs, no "suite".
    pair = systems.read_jsonl(systems.SUITES["pairs"])[0]
    rows = [{"id": f"r-{s}", "sid": s, "voice": None, "gender": "male", "text": t, "set": "test"}
            for s, t in texts.items()]
    # One voice, delivered twice.
    rows += [{"id": f"{g}-p", "sid": "tone_000", "voice": None, "gender": g,
              "text": pair["text"], "set": "pairs"} for g in ("female", "male")]
    # Without audio, so they must be ignored: a replaced voice, a sentence of an older corpus.
    old = [{**rows[0], "voice": "vm_replaced"}, {**rows[0], "text": "câu của bộ cũ"}]
    rows[2]["text"] = "một toà nhà to."  # another spelling of the same words
    systems.write_jsonl(other / "rival" / "clips.jsonl", [*old, *rows])
    about = json.dumps({"label": "Đối thủ", "license": "MIT", "note": "chỉ có giọng Bắc"})
    (other / "rival" / "system.json").write_text(about, encoding="utf-8")
    for r in rows:
        path = other / "rival" / f"{r['id']}.wav"
        sf.write(path, vowel(1.0, f0=200 + len(r["text"])), FS)
        hear({"path": path}, pair["text"] if r["set"] == "pairs" else "không hiểu gì cả")
    # A large model that is still being run: one clip is there, one is missing, the last line of
    # the manifest is cut off. Another one is only announced.
    about = {"label": "Khổng lồ", "group": "large", "facts": {"Tham số": "2 tỷ"}}
    for name in ("giant", "soon"):
        (other / name).mkdir()
        text = json.dumps({**about, "label": f"{about['label']} {name}"})
        (other / name / "system.json").write_text(text, encoding="utf-8")
    row = {"id": "g-s0", "sid": "s0", "voice": VOICES[0]["name"], "text": texts["s0"],
           "set": "test"}
    lines = [json.dumps(row), json.dumps({**row, "id": "g-s1", "sid": "s1", "text": texts["s1"]})]
    (other / "giant" / "clips.jsonl").write_text("\n".join([*lines, '{"id": "g-']))
    path = other / "giant" / "g-s0.wav"
    sf.write(path, vowel(1.0, f0=333), FS)
    hear({"path": path}, texts["s0"])
    run = {"load_s": 1.0, "peak_mb": 200.0, "cpu_busy": 0.9, "runs": [[0.1, 0.2, 1.0]] * 2}
    speed = {"label": "vi_fp32", "model_bytes": 5e6, "threads": {"1": run, "4": run}}
    (other / "vivut-vi_fp32" / "speed.json").write_text(json.dumps(speed), encoding="utf-8")
    return SimpleNamespace(
        pack=pack, out=out, systems=other, corpus=corpus, cache=cache.path, asr=models, ckpt=None,
        onnx_dir=onnx, judge=None, split="test", limit=0,
    )


def test_report_from_a_finished_run(finished_run):
    args = finished_run
    clips = evaluate.load_clips(args.pack, args.split, args.limit)
    report = json.loads(json.dumps(evaluate.build_report(args, clips)))  # everything is plain JSON
    main = report["meta"]["main"]
    assert (main, report["meta"]["small"]) == ("vi_fp32", "vi_int8")
    assert report["builds"]["vi_int8"] == {"bytes": 1000, "length_ms": pytest.approx(20)}
    for tag in ("large-v3", "phowhisper"):
        ours = report["clarity"][tag][main]["clean"]["ser"]
        assert (ours["all"]["value"], ours["all"]["n"]) == (0, 6)
        assert set(ours) == {"all", VOICES[0]["region"], *(v["name"] for v in VOICES)}
        assert report["clarity"][tag]["rival"]["clean"]["ser"]["all"]["value"] == 1
        assert report["vs_main"][tag]["rival"]["clean"]["lo"] > 0
        assert report["vs_main"][tag]["vi_int8"]["0"]["value"] == 1
        public = report["pairs"]["tv48"][tag]["rival"]["all"]
        assert (public["value"], public["n"]) == (1, 1)
    assert report["readings"]["giant"] == {"test": [1, 3], "tv48": [0, 48]}
    assert report["readings"]["soon"]["test"] == [0, 3]
    assert report["readings"]["rival"]["test"] == [3, 3]
    commas = report["commas"]["teacher"]["all"]
    assert (commas["value"], commas["total"]) == (0, 2)  # one in the text, two voices
    assert report["pauses"][main]["all"]["value"] == 0
    close = report["faithful"][main]
    apart = 12 * np.log2(135 / 130)  # 0.65 semitones, less for the higher voice
    assert 0.5 * apart < close["f0_rmse"]["all"]["value"] < apart
    assert close["length"]["all"]["value"] == pytest.approx(1.1, abs=0.03)

    eval_report.write_report(report, evaluate.collect(args, clips)["test"], args.out)
    text = (args.out / "REPORT.md").read_text(encoding="utf-8")
    assert "không phải kết quả nghe thử với người thật" in text
    assert "không phải chúng tôi đo" in text
    assert "**Lần này chưa đo được:** máy nghe không biết từ vựng (mục 2); " in text
    assert "CPU đang bận tới 90%" in text
    assert "## 4. Độ rõ mất ở khâu nào" in text
    assert "Cảnh báo" not in text
    assert "| Tiêu chí | ViVút | Bản nhỏ int8 | Giọng mẫu (trần) |" in text
    assert "### Bản nhỏ hơn mất bao nhiêu" in text
    assert "- Đối thủ: chỉ có giọng Bắc." in text
    assert "Chưa có bản đọc để so của: " in text and "Piper vais1000 medium" in text
    assert "Chưa đo tốc độ trên máy này: Đối thủ." in text
    small, large = text.split("### Mô hình lớn cần GPU")
    assert "Khổng lồ" not in small.split("## 8.")[1]
    assert "| Khổng lồ giant | 2 tỷ | – |" in large
    assert "Khổng lồ giant (mới có 1/3 câu và 0/48 từ" in large
    assert "Khổng lồ soon (mới có 0/3 câu" in large
    assert "Khi yên tĩnh, so với hệ thống khác, ViVút rõ hơn Đối thủ." in text
    assert "Khi yên tĩnh, chưa chắc ViVút rõ hơn hay kém giọng mẫu: " in text
    assert "nan" not in text.lower().split()
    assert "Ngắt hơi ở dấu phẩy" in text and "đều hơn giọng mẫu" not in text
    assert "| 75 | 52/75 (69,3% [58,2–78,6]) | **60/75 (80,0% [69,6–87,5])** |" in text
    assert "bản trước khi sửa đúng 59/80" in text and "sửa đúng 68/80 (85,0% [" in text
    report["commas_vs_teacher"] = {"value": 0.3, "lo": 0.1, "hi": 0.5, "n": 3}
    report["length_gap_ms"]["full"] = 25.0
    text = eval_report.Writer(report).write()
    assert "ViVút ngắt ở dấu phẩy đều hơn giọng mẫu (**+30,0 [+10,0; +50,0]** điểm %)" in text
    assert "**Cảnh báo: các tệp ONNX không được xuất từ checkpoint này**" in text
    page = (args.out / "index.html").read_text(encoding="utf-8")
    assert "/*DATA*/null" not in page
    assert "Đối thủ: chỉ có giọng Bắc." in page  # the report is on the page too
    assert page.count("data:audio/flac;base64,") == 3 * 4 + 1  # the large model has one clip
    assert "http" not in page  # nothing is loaded or sent


def test_page_takes_the_voices_that_the_other_systems_used():
    voices = ["a", "b"]
    teacher = [{"sid": s, "voice": v} for v in voices for s in ("3", "1", "2", "0")]
    sets = {"teacher": [r for r in teacher if r != {"sid": "1", "voice": "b"}]}
    assert eval_report.pick_sentences(sets, voices) == [("3", "a"), ("2", "a"), ("0", "b")]
    rival = {"0": "a", "1": "b", "2": "a", "3": "b"}
    sets["rival"] = [{"sid": s, "voice": v} for s, v in rival.items()]
    assert sorted(eval_report.pick_sentences(sets, voices)) == [("0", "a"), ("2", "a"), ("3", "b")]


def test_ladder_reads_the_text_itself_only_in_the_last_step(tmp_path):
    torch = pytest.importorskip("torch")
    from training.models import ViVutPredictor, ViVutVocoder

    torch.manual_seed(0)
    small = {"enc_dim": 32, "enc_heads": 2, "dec_dim": 32, "dec_heads": 2, "film_hidden": 4}
    pred = ViVutPredictor({"num_speakers": 2, "voice_dim": 160, **small})
    voc = ViVutVocoder({"dim": 16, "mid_dim": 16, "head_mid": 8, "film_hidden": 4})
    torch.save({
        "pred_state_dict": pred.state_dict(), "predictor_config": pred.config(),
        "vocoder_state_dict": voc.state_dict(), "vocoder_config": voc.config(),
        "voices": ["vf_a", "vm_b"],
    }, tmp_path / "model.pt")
    (tmp_path / "vocab.json").write_text(json.dumps({" ": 16, **VI_TOKEN_IDS}), encoding="utf-8")
    (tmp_path / "clips.jsonl").write_text("", encoding="utf-8")
    clip = {"id": "vm_b-s", "voice": "vm_b", "text": "một hai ba bốn năm.",
            "ids": np.array([0, 50, 60, 0]), "durs": np.array([3, 10, 11, 4]),
            "feats": np.zeros((28, 56), np.float32)}
    args = SimpleNamespace(out=tmp_path / "eval", ckpt=tmp_path / "model.pt", pack=tmp_path,
                           corpus=tmp_path / "corpus" / "corpus.jsonl", device="cpu")
    evaluate.render_ladder(args, [clip])
    length = {r: sf.info(args.out / "audio" / r / "vm_b-s.wav").frames for r in evaluate.RUNGS}
    assert {length[r] for r in ("voc", "dur_f0", "dur")} == {28 * HOP}
    assert length["full"] != 28 * HOP


def test_the_step_others_leaves_our_model_out(finished_run, monkeypatch):
    pytest.importorskip("torch")
    args, heard = finished_run, set()
    args.device, args.max_minutes = "cpu", 0
    args.cache.write_text("", encoding="utf-8")
    monkeypatch.setattr(evaluate, "track_pitch", lambda *_: None)
    monkeypatch.setattr(evaluate, "score_clips", lambda *_: None)

    def transcribe(args, model, jobs, cache, check_time):
        heard.update(str(r.get("path", "teacher")) for r, _ in jobs.values())

    monkeypatch.setattr(evaluate, "transcribe", transcribe)
    clips = evaluate.load_clips(args.pack, args.split, args.limit)
    evaluate.listen(args, clips, ours=False)
    assert "teacher" in heard
    assert {Path(p).parent.name for p in heard - {"teacher"}} == {"rival", "giant"}
    evaluate.listen(args, clips)
    assert {Path(p).parent.name for p in heard} >= {"vi_int8", "rival"}


def test_limit_takes_texts_from_every_suite(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    systems.write_jsonl(corpus, [{"id": "s", "split": "test", "norm": "xin chào."}])
    args = SimpleNamespace(corpus=corpus, split="test", limit=5)
    count = Counter(t["suite"] for t in evaluate.suite_texts(args))
    assert count["test"] == 1
    assert 3 <= count["pairs"] <= 5
    assert 3 <= count["stress"] <= 5


def test_world_keeps_the_length_and_the_pitch(tmp_path, monkeypatch):
    pytest.importorskip("pyworld")
    pytest.importorskip("torch")
    monkeypatch.setattr(evaluate, "ProcessPoolExecutor", SerialPool)
    wav, n = vowel(1.0, f0=150.0), 80
    feats = np.zeros((n, 56), np.float32)
    feats[:, 53], feats[:, 54] = np.log(150.0), 1.0
    clip = {"id": "v-s", "pcm": (wav[: n * HOP] * 32767).astype(np.int16), "feats": feats,
            "durs": np.array([n]), "n_frames": n}
    (tmp_path / "clips.jsonl").write_text("", encoding="utf-8")
    evaluate.render_world(SimpleNamespace(out=tmp_path / "eval", pack=tmp_path), [clip])
    y, _ = sf.read(tmp_path / "eval" / "audio" / "world" / "v-s.wav")
    assert len(y) == n * HOP
    spectrum = np.abs(np.fft.rfft(y[4800:19200] * np.hanning(14400)))
    peaks = [spectrum[round(k * 150 * 14400 / FS)] for k in (1, 2, 3)]
    assert min(peaks) > 20 * np.median(spectrum)


def test_every_voice_is_compared_with_its_own_teacher():
    def rates(value):
        e = {"value": value, "lo": value, "hi": value}
        return {"syllable": e, "tone": e}

    a, b = (v["name"] for v in VOICES)
    report = {
        "meta": {"main": "m", "small": None, "voices": VOICES, "asr": [], "snrs": [5, 0]},
        "systems": {}, "judge": {
            "m": {"accuracy": {a: rates(0.7), b: rates(0.8)}},
            "teacher": {"accuracy": {a: rates(0.94), b: rates(0.818)}},
        },
    }
    writer = eval_report.Writer(report)
    writer.each_voice()
    text = "\n".join(writer.parts)
    assert f"94,0% ở giọng mẫu {VOICES[0]['teacher']}" in text
    assert f"nhưng 81,8% ở {VOICES[1]['teacher']}" in text
    assert "| 70,0 [70,0–70,0] | 94,0 [94,0–94,0] |" in text


def test_report_needs_every_transcript(finished_run):
    finished_run.cache.write_text("", encoding="utf-8")
    clips = evaluate.load_clips(finished_run.pack, "test", 0)
    with pytest.raises(SystemExit, match="transcripts are missing"):
        evaluate.build_report(finished_run, clips)


def test_page_version_of_the_report():
    pytest.importorskip("markdown_it")
    page = eval_report.as_html("## Tốc độ\n\n| a |\n| --- |\n| **+1,2 [+0,3; +2,1]** |\n\n<b>[1]")
    assert "<h2>Tốc độ</h2>" in page
    assert '<strong>+1,2 <span class="interval">[+0,3; +2,1]</span></strong>' in page
    assert "&lt;b&gt;[1]" in page  # texts of the test sets cannot add HTML
    assert page.count('<div class="scroll"><table>') == page.count("</table></div>") == 1


def test_numbers_are_written_the_vietnamese_way():
    e = {"value": 0.0312, "lo": 0.024, "hi": 0.039}
    assert eval_report.rate(e) == "3,1 [2,4–3,9]"
    sure = {"value": 0.012, "lo": 0.003, "hi": 0.021}
    assert eval_report.delta(sure) == "**+1,2 [+0,3; +2,1]**"
    assert eval_report.delta({**sure, "lo": -0.003}) == "+1,2 [-0,3; +2,1]"
    assert eval_report.rate({"value": None, "lo": None, "hi": None}) == "–"
