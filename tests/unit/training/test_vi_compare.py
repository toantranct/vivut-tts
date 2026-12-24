from __future__ import annotations

import bz2
import json
import types

import numpy as np
import pytest
import torch

from training.vi import compare


def test_unseen_texts_use_corpus_words_only(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus.jsonl"
    seen = ["Hôm nay trời rất đẹp, tôi đi học.", "Mẹ mua cá ở chợ."]
    corpus.write_text("\n".join(json.dumps({"text": t, "norm": t}) for t in seen), encoding="utf-8")
    texts = tmp_path / "t.tsv.bz2"
    lines = [
        "1\tvie\tHôm nay trời rất đẹp, tôi đi học.",  # in the corpus
        "2\tvie\tHôm nay mẹ đi chợ mua cá.",  # new, known words
        "3\tvie\tHom nay me di cho mua ca.",  # no diacritics: unknown words
        "4\tvie\tMẹ đi chợ.",  # too short
    ]
    with bz2.open(texts, "wt", encoding="utf-8") as f:
        f.write("\n".join(lines))
    pool = compare.unseen_texts(texts, corpus)
    assert pool == ["Hôm nay mẹ đi chợ mua cá."]
    monkeypatch.setattr(compare, "normalize_vi", lambda t: t)
    monkeypatch.setattr(compare, "phonemize_vi", lambda t: "tˈɛst" if "Tom" in t else "mˈɛ6")
    found = compare.readable(["Tom đi chợ.", *pool], 10, "new", {"m": 1, "<nang>": 2, "ɛ": 3})
    assert [(r["sid"], r["text"], r["ids"]) for r in found] == [("new-000", pool[0], [0, 1, 2, 3, 0])]


def test_clauses_become_sentences():
    texts = ["Nếu trời mưa, tôi ở nhà đọc sách, vâng.", "Không có dấu phẩy ở đây cả."]
    assert compare.clauses(texts) == ["Nếu trời mưa.", "Tôi ở nhà đọc sách."]


def test_score_separates_the_first_syllable(monkeypatch):
    def heard(syllable, role, ok):
        return {"syllable": syllable, "role": role, "pred": "a", "target": "a" if ok else "b", "p": 0.5}

    monkeypatch.setattr(compare, "score_segments", lambda *a: [
        heard(0, "onset", True), heard(0, "tone", False), heard(1, "onset", True), heard(1, "tone", True),
        heard(2, "tone", True),
    ])
    calls = []

    class Fake:
        def packed(self, wavs, refs):
            calls.append(len(wavs))
            return ["m"] * len(wavs)

    monkeypatch.setattr(compare, "count_errors", lambda ref, text: {"per": (1, 4), "ser": (1, 2), "ter": (0, 1)})
    rows = [{"sid": s, "voice": 0, "ids": [], "ipa": ""} for s in ("new-000", "clause-000")]
    out = compare.score(rows, [(np.zeros(300), np.ones(1))] * 2, None, Fake(), ["Nam"])
    assert out["tone_first"] == [[1, 1]] * 2 and out["tone_later"] == [[0, 2]] * 2
    assert out["onset_first"] == [[0, 1]] * 2 and out["tone"] == [[1, 3]] * 2
    assert out["per"] == [[1, 4], [0, 0]] and calls == [1]  # clauses are not transcribed


def test_sounds_that_the_accent_merges_are_no_errors():
    def wrong(pred, target, region):
        return compare.misheard({"pred": pred, "target": target}, region)

    assert not wrong("hoi", "nga", "Nam") and not wrong("-ŋ", "-n", "Nam") and not wrong("ɹ", "z", "Bắc")
    assert wrong("hoi", "nga", "Bắc") and wrong("-ŋ", "-n", "Bắc") and wrong("-n", "-t", "Nam")
    assert not wrong("sac", "sac", "Bắc")
    region = {v["name"]: v["region"] for v in json.loads(compare.VOICES.read_text(encoding="utf-8"))}
    assert region["vm_adam"] == "Nam" and region["vm_duc_tri"] == "Bắc"


def _scores(rng, n, rate):
    return {k: [[int(x), 10] for x in rng.binomial(10, rate, n)] for k in (*compare.RATES, *compare.PLACES)}


def test_report_ranks_and_marks_clear_differences(tmp_path):
    # 40 sentences by two voices each: half of them validation sentences, half unseen.
    sids = [f"s{i % 40}" if i % 40 < 20 else f"new-{i % 40}" for i in range(160)]
    voices = [i // 40 % 2 for i in range(160)]
    validation = {k: 1.0 for k in ("f0", "f0_spread", "mel", "mcd", "dur_mae", "tf_f0", "tf_mel")}
    results = {
        name: {"sids": sids, "voices": voices, "scores": _scores(np.random.default_rng(i), 160, rate),
               "validation": validation, "steps_per_s": 5.0}
        for i, (name, rate) in enumerate((("base", 0.30), ("same", 0.30), ("better", 0.10)))
    }
    read = [i for i in range(80) if not sids[i].startswith("new-")]
    results = {"teacher": {
        "sids": [sids[i] for i in read], "voices": [voices[i] for i in read],
        "scores": _scores(np.random.default_rng(9), len(read), 0.05),
    }, **results}
    compare.write_report(tmp_path, results, ["vf_x", "vm_y"], 20)
    text = (tmp_path / "COMPARE.md").read_text(encoding="utf-8")
    assert "Lowest total: `better`" in text
    _, better, _, first = (line for line in text.splitlines() if line.startswith("| better |"))
    assert first.count(" to ") == len(compare.PLACES)
    assert better.count("**-") == len(compare.RATES) + 1
    _, same, _, _ = (line for line in text.splitlines() if line.startswith("| same |"))
    assert not same.split(" | ")[1].startswith("**")  # equal variants have no clear difference in total
    by_voice = [line for line in text[text.index("## Per voice") :].splitlines() if line.startswith("| vm_y, ")]
    assert [line.split(" | ")[0] for line in by_voice[:4]] == [f"| vm_y, {n}" for n in ("teacher", "base", "same", "better")]
    assert len(by_voice) == 4 + 3  # the teacher has not read the unseen sentences
    assert "**" not in by_voice[0] and by_voice[1].count("**") == 2 * 5  # 30% against 5% is clear


def test_a_difference_within_the_seed_noise_is_not_clear(tmp_path):
    sids = [f"new-{i}" for i in range(200)]

    def result(errors):  # the same number of errors in every sentence: intervals of width 0
        scores = {k: [[errors, 100]] * 200 for k in (*compare.RATES, *compare.PLACES)}
        return {"sids": sids, "voices": [0] * 200, "scores": scores,
                "validation": {}, "steps_per_s": 5.0}

    teacher = {**result(1), "sids": ["s0"] * 200}
    runs = {"teacher": teacher, "base": result(20), "small": result(18), "large": result(12)}

    def bold(results):
        compare.write_report(tmp_path, results, ["vf_x"], 200)
        lines = (tmp_path / "COMPARE.md").read_text(encoding="utf-8").splitlines()
        return {n: "**" in [x for x in lines if x.startswith(f"| {n} |")][1] for n in results if n not in ("teacher", "base")}

    assert bold(runs) == {"small": True, "large": True}
    # Two equal runs are 3 points apart: 2 points mean nothing, 8 do.
    assert bold({**runs, "base_seed1": result(23)}) == {"small": False, "large": True, "base_seed1": False}
    text = (tmp_path / "COMPARE.md").read_text(encoding="utf-8")
    assert "at least 3.0" in text and "Ranking: large, small, base." in text


def test_total_weighs_judge_and_transcriber_equally():
    zero, one = [[0, 10]] * 4, [[10, 10]] * 4
    judge = {**{k: one for k in compare.ROLES}, "per": zero}
    heard = {**{k: zero for k in compare.ROLES}, "per": one}
    for scores in (judge, heard):
        errors, whole = np.sum(compare.total(scores), axis=0)
        assert errors / whole == pytest.approx(0.5)


def test_variants_share_everything_but_their_option(tmp_path, monkeypatch):
    calls = []

    def run(cmd, stdout, stderr, check):
        calls.append(cmd)
        out = tmp_path / ("base" if len(calls) == 1 else "phon03")
        (out / "checkpoints").mkdir(parents=True)
        (out / "checkpoints/e2e_step30.pt").touch()
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(compare.subprocess, "run", run)
    args = types.SimpleNamespace(out=tmp_path, pack="p", init="i.pt", phonetic="loss.pt", steps=30, train_args="--seed 3")
    for name in ("base", "phon03", "base"):  # the third call finds the finished run
        assert compare.train_variant(args, name).exists()
    assert len(calls) == 2 and "--keep-alive" in calls[0] and calls[0][-2:] == ["--seed", "3"]
    strip = [a for a in calls[1] if a not in ("--phonetic", "loss.pt", "--w-phon", "0.3")]
    assert [a.replace("phon03", "base") for a in strip] == calls[0]


def test_validation_belongs_to_the_step_of_the_checkpoint(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    ckpt = tmp_path / "checkpoints/e2e_step200.pt"
    torch.save({"step": 200}, ckpt)
    evals = [{"step": k, "all": {"f0": k / 100}} for k in (0, 100, 200, 300)]
    (tmp_path / "eval_log.jsonl").write_text("\n".join(map(json.dumps, evals)), encoding="utf-8")
    logs = [{"step": 0, "event": "start"}, {"step": 200, "steps_per_s": 6.5}, {"step": 200, "event": "resume"}]
    (tmp_path / "train_log.jsonl").write_text("\n".join(map(json.dumps, logs)), encoding="utf-8")
    assert compare.validation(ckpt) == {"validation": {"f0": 2.0}, "steps_per_s": 6.5}


def test_world_control_keeps_length_level_and_timing():
    pytest.importorskip("pyworld")
    n = 80  # one second: a burst of a 150 Hz pulse train in the middle, silence around it
    lf0 = np.full(n, np.log(150.0))
    voiced = (np.arange(n) >= 20) & (np.arange(n) < 60)
    t = np.arange(n * 300) / 24000
    wav = 0.1 * sum(np.sin(2 * np.pi * 150 * h * t) / h for h in range(1, 20)) * np.repeat(voiced, 300)
    feats = np.zeros((n, 56), dtype=np.float32)
    feats[:, 53], feats[:, 54] = lf0, voiced
    pack = types.SimpleNamespace(
        feats=feats, audio=(wav * 32767).astype(np.int16).reshape(n, 300), durs=np.array([n]),
        frame_off=[0], n_frames=[n], tok_off=[0], n_tok=[1],
    )
    (out, durs), = compare.world_audio(pack, [{"clip": 0}])
    assert len(out) == n * 300 and durs.sum() == n
    level = lambda x: np.sqrt((x.reshape(n, 300) ** 2).mean(1))
    middle = slice(25, 55)
    assert np.allclose(level(out)[middle], level(wav)[middle], rtol=0.3)
    assert level(out)[:15].max() < 0.1 * level(wav)[middle].mean()
    assert np.corrcoef(level(out), level(wav))[0, 1] > 0.95
