"""Invented speakers: who they are, what they read, how their clips are made, heard, aligned and packed."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from data.vi import clone_align as A
from data.vi import clone_qc as Q
from data.vi import clone_takes as T
from data.vi import clone_text as X
from data.vi import speakers as S
from data.vi.synthesize_vieneu import TEACHER_SR, read_jsonl, write_jsonl


def row(name: str, ipa: str, n: int = 6, source: str = "wikipedia", split: str = "train") -> dict:
    return {"id": name, "text": name, "norm": name, "ipa": ipa, "n_syll": n, "source": source, "split": split}


# -- speakers


def test_an_invented_person_is_always_the_same():
    lines = [row(f"l{i}", "mˈaː2.") for i in range(9)]
    few, many = S.design_jobs(lines, 5), S.design_jobs(lines, 40)
    assert many[:5] == few and many[7:9] == S.design_jobs(lines, 2, first=7)
    assert len({j["seed"] for j in many}) == len({j["id"] for j in many}) == 40
    for j in many:
        assert j["text"].startswith(f"({j['description']})") and j["wav"] == ""
        assert "(" not in j["description"] and S.REGIONS[j["region"]] in j["description"]


def test_all_kinds_of_people_are_invented():
    jobs = S.design_jobs([row("l", "mˈaː2.")], 600)
    kinds = Counter((j["gender"], j["age"]) for j in jobs)
    assert len(kinds) == 12 and min(kinds.values()) >= 10
    assert 0.4 < np.mean([j["region"] == "Nam" for j in jobs]) < 0.6
    assert {j["timbre"] for j in jobs} == {t for kinds in S.TIMBRES.values() for t in kinds}


def test_a_voice_between_others_is_as_far_from_the_middle_as_they_are():
    rng = np.random.default_rng(0)
    middle = S.unit(rng.normal(size=192)) * 0.5
    x = S.unit(middle + S.unit(rng.normal(size=(60, 192))) * 0.85)
    away = lambda v: np.linalg.norm(S.unit(v) - middle, axis=-1)  # noqa: E731
    new = np.array([m["vector"] for m in S.mixtures({f"v{i}": v * 13 for i, v in enumerate(x)}, 40, middle)])
    assert np.allclose(np.linalg.norm(new, axis=1), S.LENGTH, rtol=1e-5)
    assert abs(away(new).mean() - away(x).mean()) < 0.02
    assert away(S.unit((x[::2] + x[1::2]) / 2)).mean() < away(x).mean() - 0.05  # what the plain mean would do


def test_mixtures_stay_the_same_and_are_no_copies():
    x = {f"v{i}": v for i, v in enumerate(np.eye(192)[:8] * 13)}
    few, many = S.mixtures(x, 4, np.zeros(192)), S.mixtures(x, 30, np.zeros(192))
    assert all(a["parts"] == b["parts"] and np.array_equal(a["vector"], b["vector"]) for a, b in zip(few, many))
    assert [len(m["parts"]) for m in many[:8]] == [2, 2, 2, 3, 2, 2, 2, 3]
    near = max(float(S.unit(m["vector"]) @ S.unit(x[w])) for m in many for w in m["parts"])
    assert near < 0.99


def test_the_next_speaker_is_the_one_least_like_the_others():
    x = S.unit(np.array([[1, 0], [1, 0.1], [0, 1], [-1, 0], [1, 1]], float))
    assert S.farthest_first(x, 2, [0]) == [3, 2]
    assert S.farthest_first(x, 5, [0], np.array([1, 1, 0, 1, 1], bool)) == [3, 4, 1]


def test_held_out_speakers_do_not_depend_on_the_others():
    assert S.held_out("preset", "Trúc Ly") == "test" and S.held_out("preset", "Mai Anh") == ""
    share = Counter(S.held_out("design", f"d{i:04d}") for i in range(4000))
    assert abs(share["test"] / 4000 - S.HELD_SHARE["design"][0]) < 0.015
    assert abs(share["val"] / 4000 - S.HELD_SHARE["design"][1]) < 0.01


# -- lines


def test_rimes_of_a_line():
    assert X.rimes("hwˈaː2ŋ, mˈa.") == [("<huyen>", "aː", "-ŋ"), ("h",), ("<ngang>", "a", ""), ("m",)]


def test_a_speaker_reads_lines_that_complete_each_other():
    sounds = ["mˈaː2.", "mˈaːɜ.", "mˈi4.", "mˈu5."]
    corpus = [row(f"r{i}", sounds[i % 4], 8) for i in range(40)]
    lines = X.Lines(corpus)
    first = lines.draw("s1")
    assert len({r["ipa"] for r in first[:4]}) == 4  # one of each before anything comes twice
    assert first == X.Lines(corpus).draw("s1")
    second = lines.draw("s2")
    assert not {r["id"] for r in first} & {r["id"] for r in second}


def test_short_lines_come_from_conversations_and_foreign_words_from_nowhere():
    corpus = [row("a", "mˈaː2 mˈaː2.", 2), row("b", "mˈaː2 mˈi2.", 2, "talk"), row("c", "hɛlˈoʊ.", 2, "talk")]
    lines = X.Lines(corpus)
    assert [r["id"] for r in lines.rows] == ["a", "b"]
    assert {r["id"] for r in lines.draw("s")} == {"b"}


# -- takes


class Teacher:
    """Writes down who reads what, and makes a tone."""

    temperature = 0.6

    def __init__(self):
        self.batches = []

    def read(self, ipas, refs, seed):
        self.batches.append((list(ipas), [(float(e[0]), c) for e, c in refs], seed))
        t = np.arange(TEACHER_SR) / TEACHER_SR
        return [0.3 * np.sin(2 * np.pi * 200 * t).astype(np.float32) for _ in ipas]


def make_lines(n: int = 5) -> list[dict]:
    rows = [row(f"r{i}", "mˈaː2 " * (i + 1), i + 1) for i in range(n)]
    return [x for v in ("s1", "s2") for x in X.lines_of(v, rows, "train", 1)]


def test_the_teacher_gets_nothing_but_the_vector(tmp_path):
    teacher, vectors = Teacher(), {"s1": np.full(192, 1.0), "s2": np.full(192, 2.0)}
    takes = T.plan_takes(make_lines())
    assert T.make(takes, vectors, tmp_path, teacher, batch_size=4) == 0
    rows = read_jsonl(tmp_path / "metadata.jsonl")
    assert len(rows) == 10 and {r["split"] for r in rows} == {"train"}
    assert all((tmp_path / r["audio_path"]).exists() and r["duration_s"] > 0.9 for r in rows)
    voices = {r["id"]: r["voice"] for r in rows}
    flat = [who for _, refs, _ in teacher.batches for who in refs]
    assert flat == [({"s1": 1.0, "s2": 2.0}[voices[t["id"]]], None) for t in takes]


def test_a_run_that_was_stopped_makes_the_same_batches_again(tmp_path):
    vectors, takes = {"s1": np.ones(192), "s2": np.ones(192)}, T.plan_takes(make_lines())
    whole, second = Teacher(), Teacher()
    T.make(takes, vectors, tmp_path / "a", whole, batch_size=4)
    T.make(takes, vectors, tmp_path / "b", Teacher(), batch_size=4)
    kept = read_jsonl(tmp_path / "b/metadata.jsonl")[:6]  # one batch and a half
    write_jsonl(tmp_path / "b/metadata.jsonl", kept)
    T.make(takes, vectors, tmp_path / "b", second, batch_size=4)
    assert second.batches == whole.batches[1:]
    ids = [r["id"] for r in read_jsonl(tmp_path / "b/metadata.jsonl")]
    assert len(ids) == len(set(ids)) == 10


def test_further_takes_count_on():
    more = T.plan_takes(make_lines(2), {"s1-r0": 1}, 2)
    assert [t["id"] for t in more] == ["s1-r0.1", "s1-r0.2"]


def test_speakers_must_fit_their_vectors(tmp_path):
    np.save(tmp_path / "speakers.npy", np.zeros((2, 192), np.float32))
    write_jsonl(tmp_path / "speakers.jsonl", [{"name": "s1", "row": 0}])
    with pytest.raises(ValueError, match="does not fit"):
        T.read_speakers(tmp_path)


# -- alignment


def test_whole_speakers_go_through_the_aligner_together():
    rows = [{"id": f"{v}-{i}", "voice": v} for v in "abcd" for i in range(5)]
    parts = A.parts_of(rows, 10)
    assert [len(p) for p in parts] == [10, 10] and {r["voice"] for r in parts[0]} == {"a", "b"}
    few = A.spread_out(rows, 8, 2)
    assert Counter(r["voice"] for r in few) == dict.fromkeys("abcd", 2)


def test_every_speaker_is_normalized_and_then_forgotten():
    import torch

    x = {"a": torch.randn(50, 4) * 3 + 7, "b": torch.randn(50, 4) - 2}
    clips = A.level([{"voice": v, "x": x[v].half()} for v in "ab"])
    for c, v in zip(clips, "ab"):
        assert c["voice"] == A.ANY and c["speaker"] == v
        assert abs(c["x"].float().mean()) < 0.02 and abs(c["x"].float().std() - 1) < 0.05


# -- listening


def test_windows_hold_whole_clips():
    seconds = [10.0, 9.0, 8.0, 7.0, 3.0]
    windows = Q.windows_of(seconds, 28.0, 0.5)
    assert sorted(i for w in windows for i in w) == list(range(5))
    assert all(sum(seconds[i] + 0.5 for i in w) <= 28.0 for w in windows)
    assert len(windows) == 2


def fake_take(what: list[tuple[int, str, str]], p: list[dict[str, float]], **more) -> dict:
    """``what``: (syllable, role, target); ``p``: probabilities of the classes, the same for both recognizers."""
    from training.vi.recognizer import N_SEG

    table = np.full((len(what), N_SEG), 1e-6, np.float32)
    for k, ((_, role, _), one) in enumerate(zip(what, p)):
        for name, value in one.items():
            table[k, Q.class_id(role, name)] = value
    rows = np.array([(s, Q.ROLES.index(role), Q.class_id(role, name)) for s, role, name in what])
    return {"what": rows, "p": [table, table], "voice": np.eye(4)[0], "level_db": -20.0, "pause": 0.0, "speech": 1.0,
            "clipped": 0.0, "noise_db": -60.0, **more}


def test_accents_are_heard():
    south = fake_take([(0, "tone", "nga"), (0, "coda", "-n"), (0, "onset", "ɹ")],
                      [{"hoi": 0.9, "nga": 0.1}, {"-ŋ": 0.8, "-n": 0.2}, {"ɹ": 1.0}])
    assert Q.accents([south]) == {"nga_as_hoi": 0.9, "n_as_ng": 0.8, "r_as_z": 0.0}
    assert Q.accents([fake_take([(0, "tone", "sac")], [{"sac": 1.0}])]) == dict.fromkeys(Q.MERGERS, -1.0)


def test_what_the_accent_merges_is_no_fault():
    take = fake_take([(0, "tone", "nga"), (0, "coda", "-n"), (1, "tone", "sac")],
                     [{"hoi": 0.9, "nga": 0.1}, {"-ŋ": 0.8, "-n": 0.2}, {"huyen": 0.9, "sac": 0.1}])
    north = Q.margins(take, Q.same_sounds({"nga_as_hoi": 0.0, "n_as_ng": 0.0}))
    south = Q.margins(take, Q.same_sounds({"nga_as_hoi": 0.9, "n_as_ng": 0.9}))
    assert np.allclose(north, [np.log(9), np.log(4), np.log(9)], atol=1e-3)
    assert south[0] < 0 and south[1] < 0 and south[2] == pytest.approx(np.log(9), abs=1e-3)


def test_a_wrong_tone_a_missing_word_and_a_stranger_are_found():
    rows, takes = [], []
    for i in range(8):
        rows.append({"id": f"t{i}", "voice": "s1", "clip": f"c{i}", "ipa": "mˈaːɜ mˈaːɜ.", "n_syll": 2})
        takes.append(fake_take([(s, r, n) for s in (0, 1) for r, n in (("onset", "m"), ("nucleus", "aː"), ("tone", "sac"))],
                               [{"m": 1.0}, {"aː": 1.0}, {"sac": 1.0}] * 2))
    aligned = {r["id"]: {"durs": [4, 5, 1, 10, 5, 1, 10, 4, 2], "pauses": {"stray": False}} for r in rows}
    said = {r["id"]: "má má" for r in rows}
    takes[1]["p"] = [t.copy() for t in takes[1]["p"]]
    for t in takes[1]["p"]:
        t[2, Q.class_id("tone", "sac")], t[2, Q.class_id("tone", "nang")] = 0.02, 0.98
    said["t2"] = "má"
    takes[3]["voice"] = np.eye(4)[1]
    takes[4]["speech"] = 2.0
    faults, about = Q.judge_speaker(rows, takes, said, aligned)
    assert faults == [[], ["tone"], ["words"], ["another voice"], ["length"], [], [], []]
    assert about["right"] == 0.5 and about["wrong_tone"] == pytest.approx(1 / 16, abs=1e-3)
    assert about["words_missed"] == pytest.approx(1 / 16, abs=1e-3)


def test_judge_pt_never_chooses(tmp_path):
    with pytest.raises(SystemExit):
        Q.main(["listen", "--work", str(tmp_path), "--ears", "runs/vi/recognizer/judge.pt"])
