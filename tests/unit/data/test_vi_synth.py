"""Teacher audio and its quality control: planning, trimming, resuming, judging transcripts."""
from __future__ import annotations

import json

import numpy as np
import pytest

from vivut.text.textnorm_vi import phonemize_vi
from data.vi import qc_asr
from data.vi import synthesize_vieneu as sv
from data.vi.asr import Transcriber, cut_transcript

VOICES = [{"name": f"v{c}", "teacher": c.upper()} for c in "abc"]


def _corpus(n_train: int, n_val: int = 0) -> list[dict]:
    splits = ["train"] * n_train + ["val"] * n_val
    return [{"id": f"s{i:03d}", "text": f"Câu {i}.", "norm": f"câu {i}.",
             "ipa": "kˈəw" + " mˈaː" * (i % 7), "n_syll": 1 + i % 7, "source": "tatoeba",
             "split": split} for i, split in enumerate(splits)]


def _speech(seconds: float, level: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * sv.SR)) / sv.SR
    return (level * np.sin(2 * np.pi * 150 * t)).astype(np.float32)


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * sv.SR), dtype=np.float32)


# -- plan


def test_train_sentences_take_turns_and_the_rest_goes_to_every_voice():
    clips = sv.plan_clips(_corpus(7, 2), VOICES)
    train = [c["voice"] for c in clips if c["split"] == "train"]
    assert train == ["va", "vb", "vc", "va", "vb", "vc", "va"]
    assert [c["id"] for c in clips if c["corpus_id"] == "s008"] == ["va-s008", "vb-s008", "vc-s008"]
    assert len({c["id"] for c in clips}) == len(clips) == 7 + 2 * 3


def test_batches_are_reproducible_and_retries_get_a_new_seed():
    clips = sv.plan_clips(_corpus(40), VOICES)
    first = sv.plan_batches(clips, {}, 8, seed=0)
    assert first == sv.plan_batches(clips, {}, 8, seed=0)
    assert all(len({c["voice"] for c in batch}) == 1 and len(batch) <= 8 for _, _, batch in first)
    assert sorted(c["id"] for *_, b in first for c in b) == sorted(c["id"] for c in clips)

    again = sv.plan_batches(clips, {"va-s000": 1}, 8, seed=0)
    retries = [(seed, [c["id"] for c in b]) for attempt, seed, b in again if attempt == 1]
    assert [ids for _, ids in retries] == [["va-s000"]]
    assert retries[0][0] not in {seed for _, seed, _ in first}
    assert {seed for a, seed, _ in again if a == 0} == {seed for _, seed, _ in first}


# -- audio


def test_finish_clip_sets_margins_and_level():
    x = np.concatenate([_silence(0.4), _speech(1.0, 0.02), _silence(0.6)])
    y = sv.finish_clip(x)
    assert len(y) / sv.SR == pytest.approx(1.0 + sv.LEAD_S + sv.TAIL_S, abs=0.02)
    assert sv.active_rms(y) == pytest.approx(sv.ACTIVE_RMS, rel=0.05)
    # Speech that starts and ends with the file gets its margins from added silence.
    assert len(sv.finish_clip(_speech(1.0))) / sv.SR == pytest.approx(1.15, abs=0.02)


def test_finish_clip_keeps_a_quiet_onset():
    onset = 0.006 * np.random.default_rng(0).standard_normal(int(0.08 * sv.SR)).astype(np.float32)
    x = np.concatenate([_silence(0.3), onset, _speech(0.5, 0.3), _silence(0.3)])
    y = sv.finish_clip(x)
    start = int(sv.LEAD_S * sv.SR)
    assert np.abs(y[start : start + len(onset)]).max() > 1e-3
    assert np.abs(y[: start // 2]).max() == 0


@pytest.mark.parametrize("x", [np.zeros(0, np.float32), _silence(1.0), 1e-5 * _speech(1.0)])
def test_finish_clip_does_not_amplify_silence(x):
    assert np.abs(sv.finish_clip(x)).max() < 1e-3


# -- run


class FakeTeacher:
    calls: list[tuple[list[str], str, int]] = []

    def __init__(self, temperature):
        pass

    def __call__(self, norms, voice, seed):
        FakeTeacher.calls.append((norms, voice, seed))
        t = np.arange(sv.TEACHER_SR // 2) / sv.TEACHER_SR
        tone = 0.3 * np.sin(2 * np.pi * (100 + seed % 100) * t)
        return [tone.astype(np.float32) for _ in norms]


@pytest.fixture
def run(tmp_path, monkeypatch):
    pytest.importorskip("soxr")
    pytest.importorskip("soundfile")
    monkeypatch.setattr(sv, "Teacher", FakeTeacher)
    sv.write_jsonl(tmp_path / "corpus.jsonl", _corpus(20, 2))
    (tmp_path / "voices.json").write_text(json.dumps(VOICES), encoding="utf-8")
    out = tmp_path / "audio"

    def go(*extra: str) -> list[dict]:
        FakeTeacher.calls = []
        args = ["--corpus", str(tmp_path / "corpus.jsonl"), "--out", str(out),
                "--voices", str(tmp_path / "voices.json"), "--batch-size", "4"]
        assert sv.main([*args, *extra]) == 0
        return sv.read_jsonl(out / "metadata.jsonl")

    go.out = out
    return go


def test_a_run_can_be_stopped_and_resumed(run):
    part = run("--limit", "5")
    assert 5 <= len(part) <= 8
    # A killed run leaves a wav without a row, or half a row.
    with (run.out / "metadata.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"id": "va-s0')
    rows = run()
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)) == 20 + 2 * 3
    assert ids[: len(part)] == [r["id"] for r in part]
    assert all((run.out / r["audio_path"]).exists() and r["duration_s"] > 0.4 for r in rows)
    assert run() == rows and not FakeTeacher.calls


def test_retry_failed_replaces_only_the_rejected_clips(run):
    rows = run()
    bad = rows[3]["id"]
    qc = [{"id": r["id"], "ok": r["id"] != bad, "missed": []} for r in rows]
    sv.write_jsonl(run.out / "qc.jsonl", qc)
    before = {r["id"]: (run.out / r["audio_path"]).read_bytes() for r in rows}

    rows = run("--retry-failed")
    changed = [r["id"] for r in rows if (run.out / r["audio_path"]).read_bytes() != before[r["id"]]]
    assert changed == [bad]
    assert {r["id"]: r["attempt"] for r in rows if r["attempt"]} == {bad: 1}
    assert len(rows) == len(before)
    assert bad not in {r["id"] for r in sv.read_jsonl(run.out / "qc.jsonl")}  # will be scored again
    assert sv.count_attempts(run.out) == {bad: 1}
    run("--retry-failed")
    assert not FakeTeacher.calls


# -- transcripts

REFS = ["t̪ˈoj ɗˈi hˈɔ6k.", "ˈe-ɲ ˈəɪɜ vˈe2 ɲˈaː2."]  # Tôi đi học. Anh ấy về nhà.


def test_cut_transcript():
    pytest.importorskip("sea_g2p")
    assert cut_transcript(REFS, "Tôi đi học. Anh ấy về nhà.") == ["Tôi đi học.", "Anh ấy về nhà."]
    assert cut_transcript(REFS, "") == ["", ""]
    assert cut_transcript(REFS, "Anh ấy về nhà.")[1] == "Anh ấy về nhà."
    # Nobody knows who said the extra words, so both clips get them.
    first, second = cut_transcript(REFS, "Tôi đi học rồi nhé. Anh ấy về nhà.")
    assert first == "Tôi đi học rồi nhé." and second.startswith("rồi nhé.")


def test_packed_windows_give_every_clip_its_transcript():
    pytest.importorskip("sea_g2p")
    texts = ["Tôi đi học.", "Anh ấy về nhà.", "Trời mưa to.", "Mẹ nấu cơm."] * 3
    refs = [phonemize_vi(t) for t in texts]
    lengths = [9, 2, 14, 5, 3, 8, 1, 12, 6, 4, 7, 10]  # seconds
    calls = []

    class Fake(Transcriber):
        def __init__(self):
            pass

        def __call__(self, wavs, sample_rate, batch_size):
            calls.append([len(w) / sample_rate for w in wavs])
            # The level of a clip says which one it is.
            starts = [w[np.nonzero(np.diff(w, prepend=0) > 0)] for w in wavs]
            return [" ".join(texts[round(v * 100) - 1] for v in levels) for levels in starts]

    wavs = [np.full(n * 24000, (i + 1) / 100, np.float32) for i, n in enumerate(lengths)]
    assert Fake().packed(wavs, refs) == texts
    assert len(calls[0]) == 4 and max(calls[0]) <= 28


def test_look_and_judge():
    pytest.importorskip("sea_g2p")
    ref = "t̪ˈɔm vˌaː2 mˈɛɹi ˈan kˈəːm."  # Tom và Mary ăn cơm.
    assert qc_asr.look(ref, "Tom và Mary ăn cơm.").clean
    assert qc_asr.look(ref, "Tom và Marie ăn cơm!").clean  # another spelling of the name
    wrong, dropped = qc_asr.look(ref, "Tom và Mary ăn cam."), qc_asr.look(ref, "Tom và Mary cơm.")
    extra = qc_asr.look(ref, "Tom và Mary ăn cơm rồi nhé.")
    assert wrong.missed == {4} and not wrong.extra and not wrong.skipped
    assert dropped.missed == {3} and dropped.skipped
    assert extra.extra == 2 and not extra.missed

    other = qc_asr.look(ref, "Tom và Mary ăng cơm.")
    assert not qc_asr.judge([wrong, wrong], [])[0]
    assert qc_asr.judge([wrong, other], [])[0]  # every word was heard once
    assert qc_asr.judge([wrong, wrong], [frozenset({4})])[0]  # missed in every take
    assert not qc_asr.judge([dropped, dropped], [frozenset({3})])[0]
    assert not qc_asr.judge([extra, extra], [frozenset()])[0]


def test_sounds_that_an_accent_merges_are_no_error():
    pytest.importorskip("sea_g2p")
    ref = "ˈoŋ t̪ˈaː ɹˈaː ŋˈaː5."  # Ông ta ra ngã.
    assert qc_asr.look(ref, "Ông ta da ngã.").missed == {2}
    assert qc_asr.look(ref, "Ông ta da ngã.", "Bắc").clean
    assert qc_asr.look(ref, "Ông ta ra ngả.", "Bắc").missed == {3}
    assert qc_asr.look(ref, "Ông ta ra ngả.", "Nam").clean


def test_signal_faults():
    ipa = " ".join(["mˈaː"] * 10)
    rate = qc_asr.Rate([(n, 1) for n in range(3, 20)], [0.2 * n + 0.1 for n in range(3, 20)])
    good = np.concatenate([_silence(0.05), _speech(2.1, 0.14), _silence(0.1)])
    assert qc_asr.signal_faults(good, ipa, rate) == []
    assert qc_asr.signal_faults(0.01 * good, ipa, rate) == ["silence"]
    assert "clipping" in qc_asr.signal_faults(np.clip(20 * good, -1, 1), ipa, rate)
    broken = np.concatenate([_speech(1.0, 0.14), _silence(1.2), _speech(1.1, 0.14)])
    assert qc_asr.signal_faults(broken, ipa, rate) == ["pause"]
    assert qc_asr.signal_faults(_speech(4.0, 0.14), ipa, rate) == ["rate"]
    assert qc_asr.signal_faults(_speech(0.8, 0.14), ipa, rate) == ["rate"]


def test_qc_run(tmp_path, monkeypatch):
    pytest.importorskip("sea_g2p")
    sf = pytest.importorskip("soundfile")
    good, wrong, name = "ˈoŋ ˈan kˈəːm.", "ˈoŋ ˈan kˈaː.", "t̪ˈoj ɣˈa6p mˈɛɹi."
    ipas = [good, wrong, name] * 4
    rows = [{"id": f"va-{i}", "voice": "va", "ipa": ipa, "audio_path": f"{i}.wav",
             "duration_s": 0.85} for i, ipa in enumerate(ipas)]
    for r in rows:
        x = np.concatenate([_silence(0.05), _speech(0.8, 0.14)])
        sf.write(str(tmp_path / r["audio_path"]), x, sv.SR)
    (tmp_path / "voices.json").write_text('[{"name": "va", "region": "Nam"}]', encoding="utf-8")
    sv.write_jsonl(tmp_path / "metadata.jsonl", rows)
    heard = {"first": {good: "Ông ăn cơm.", wrong: "Ông ăn cơm.", name: "tôi gặp me ri"},
             "second": {wrong: "Ông ăn cam."}}
    listened = []

    class FakeTranscriber:
        def __init__(self, model, **kwargs):
            self.model = model

        def packed(self, wavs, refs, batch_size):
            listened.extend((self.model, r) for r in refs)
            return [heard[self.model][r] for r in refs]

    monkeypatch.setattr(qc_asr, "Transcriber", FakeTranscriber)
    args = ["--audio", str(tmp_path), "--voices", str(tmp_path / "voices.json"),
            "--first", "first", "--second", "second"]

    assert qc_asr.main([*args, "--limit", "5"]) == 0
    listened.clear()
    assert qc_asr.main(args) == 0
    assert sorted(set(listened)) == sorted({("first", i) for i in ipas} | {("second", wrong)})
    assert len(listened) == 7 + 2  # only the clips that the first run left out
    qc = {r["id"]: r for r in sv.read_jsonl(tmp_path / "qc.jsonl")}
    assert set(qc) == {r["id"] for r in rows}
    rejected = {i for i, r in qc.items() if not r["ok"]}
    assert rejected == {r["id"] for r in rows if r["ipa"] == wrong}
    assert (qc["va-1"]["reason"], qc["va-1"]["missed"]) == ("words", [2])
    assert qc["va-0"]["per"] == 0
    assert not (tmp_path / "qc_first.jsonl").exists()

    # The next take misses the same word again: the recognizers do not know it.
    assert set(sv.set_failed_aside(tmp_path)) == rejected
    sv.write_jsonl(tmp_path / "metadata.jsonl", rows)
    assert qc_asr.main(args) == 0
    assert all(r["ok"] for r in sv.read_jsonl(tmp_path / "qc.jsonl"))
