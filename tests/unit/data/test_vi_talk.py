"""The second round: its text, several takes of a line, the choice among them, the longer pack."""
from __future__ import annotations

import importlib.util
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sea_g2p")
pytest.importorskip("rapidfuzz")

from vivut.text.textnorm_vi import build_vi_vocab, normalize_vi
from data.vi import build_talk as B
from data.vi import extend_pack as E
from data.vi import pick_takes as P
from data.vi import splice_lists as L
from data.vi import synth_takes as S
from data.vi.build_corpus import RUDE, bare_words
from data.vi.build_pack import N_FEAT
from data.vi.synthesize_vieneu import read_jsonl, write_jsonl

ROOT = Path(__file__).resolve().parents[3]
SYMBOLS = " ;:,.!?—…abdefhijklmnopstuvwxyzæŋɔəɛɣʧʤɡɹɪʊʌɑɜˈˌθðʃʒAIOWY"
VOCAB = build_vi_vocab({t: i for i, t in enumerate(SYMBOLS, start=101)})
VOICES = json.loads((ROOT / "data/vi/voices.json").read_text(encoding="utf-8"))
ALL = [v["name"] for v in VOICES]


# -- text


def test_endings_are_spread():
    assert B.spread_endings("Xong rồi [.?!]") == ["Xong rồi.", "Xong rồi?", "Xong rồi!"]
    assert B.spread_endings("Dạ, có ngay ạ.") == ["Dạ, có ngay ạ."]


def test_short_lines_keep_their_marks_and_a_repeated_line_gets_more_voices():
    rows = B.Rows(VOCAB, [])
    assert rows.add("Hả?", "talk", "ask", ALL[:2]) and rows.add("Hả!", "talk", "ask", ALL[:2])
    assert rows.add("Hả?", "talk", "short", ALL)
    question, shout = rows.rows.values()
    assert (question["ipa"][-1], shout["ipa"][-1]) == ("?", "!")
    assert sorted(question["voices"]) == sorted(ALL) and shout["voices"] == ALL[:2]
    assert question["takes"] == B.TAKES_MARKED and question["id"] != shout["id"]


def test_held_out_lines_stay_out():
    rows = B.Rows(VOCAB, ["Bỏ, bõ, bọ.", "Bạn muốn đi trước hay đợi mọi người?"])
    assert not rows.add("Bọ, bỏ, bõ.", "tones", "tones", ALL)
    assert not rows.add("Bó, bọ, bỏ, bõ.", "tones", "tones", ALL)
    assert not rows.add("Bạn muốn đi trước hay là đợi mọi người?", "talk", "ask", ALL)
    assert rows.add("Bỏ đi.", "talk", "short", ALL)


def test_single_words_cover_every_rime_and_differ_between_voices():
    words = "ma ba la má bá lá mã bã lã mạng bạng lạng".split()
    taken: Counter = Counter()
    first = B.choose_singles(words, 1, taken, random.Random(0))
    second = B.choose_singles(words, 1, taken, random.Random(1))
    rimes = {B.syllable(w)[1:] for w in words}
    for chosen in (first, second):
        assert {B.syllable(w)[1:] for w in chosen} == rimes and len(chosen) == len(rimes) == 4
    assert not set(first) & set(second)
    onsets = Counter(B.syllable(w)[0] for w in B.choose_singles(words, 3, Counter(), random.Random(0)))
    assert set(onsets.values()) == {4}


def test_lists_have_three_to_six_words_and_series_keep_their_order():
    words = "một hai ba bốn năm sáu bảy".split()
    for seed in range(20):
        some = B.make_list(words, random.Random(seed), keep_order=True)
        assert 3 <= len(some) <= 6 and some == [w for w in words if w in some]


@pytest.fixture(scope="module")
def corpus():
    return B.build(VOCAB, VOICES)[0]


def test_the_corpus_is_what_was_ordered(corpus):
    talk = [r for r in corpus if r["source"] == "talk"]
    assert len(talk) >= 2500 and all(1 <= r["n_syll"] <= 20 for r in talk)
    assert len({r["id"] for r in corpus}) == len(corpus) == len({r["norm"] for r in corpus})
    assert all(r["ipa"][-1] == r["text"][-1] for r in corpus)
    assert not any(RUDE & set(bare_words(r["norm"])) for r in corpus)
    held_out = {normalize_vi(json.loads(x)["text"]).rstrip(".?!")
                for x in B.HELD_OUT_TALK.read_text(encoding="utf-8").splitlines()}
    assert not held_out & {r["norm"].rstrip(".?!") for r in corpus}
    for name in ALL:
        alone = Counter(B.syllable(r["norm"].rstrip("."))[4] for r in corpus
                        if r["source"] == "single" and name in r["voices"])
        assert len(alone) == 8 and alone["<nga>"] >= (100 if name in B.DOUBLE else 60)
    count = Counter((r["source"], v) for r in corpus for v in r["voices"])
    for source in ("word", "tones", "finals"):
        assert count[source, "vm_adam"] > 1.8 * count[source, "vf_mai_anh"]
    # Every word of a list is also read on its own by the same voice.
    single = {(v, r["ipa"]) for r in corpus if r["n_syll"] == 1 for v in r["voices"]}
    lists = [(v, x + ".") for r in corpus if r["source"] in L.SPLICED for v in r["voices"]
             for x in r["ipa"].rstrip(".").split(", ")]
    assert len(set(lists) - single) < 0.02 * len(set(lists)) and all(
        r["takes"] == 0 for r in corpus if r["source"] in L.SPLICED)


# -- takes


def test_every_take_has_its_own_seed_and_id():
    rows = [{"id": f"talk_{i}", "voices": ALL[:2], "takes": 3 + (i == 0), "ipa": "mˈaː" * (i + 1)}
            for i in range(5)]
    clips = S.plan_clips(rows, VOICES)
    assert len(clips) == 10 and clips[0]["teacher"] == VOICES[0]["teacher"]
    batches = S.plan_batches(clips, {c["id"]: c["takes"] - 1 for c in clips}, 4, 0)
    takes = [S.take_id(c["id"], take) for take, _, batch in batches for c in batch]
    assert len(takes) == len(set(takes)) == 2 * (5 * 3 + 1)
    assert len({seed for _, seed, _ in batches}) == len(batches)


def _take(clip: str, take: int, ipa: str = "mˈaː.", margin: float = -5.0, end: float = 0.0,
          **change) -> tuple[dict, dict]:
    row = {"id": f"{clip}.{take}", "clip": clip, "voice": clip.split("-")[0], "ipa": ipa, "n_syll": 1,
           "source": "ending", "attempt": take}
    score = {"id": row["id"], "clip": clip, "level_db": -20.0, "noise_db": -70.0, "pause": 0.0, "speech": 0.3, "clipped": 0.0,
             "edges": [4, 10], "stray": False, "voice_mean": end, "end_mean": end, "end": end,
             "end_tone": "<ngang>", "said": ipa,
             "segments": [[0, 0, "m", "n", -5.0, 0.99], [0, 3, "ngang", "huyen", margin, 0.9]]}
    return row, {**score, **change}


def _choose(takes: list[tuple[dict, dict]], verdicts: dict | None = None):
    return P.choose([r for r, _ in takes], {s["id"]: s for _, s in takes}, verdicts or {})


def test_lists_are_put_together_from_clear_single_words(tmp_path):
    sf = pytest.importorskip("soundfile")
    (tmp_path / "vm_adam").mkdir()
    t = np.arange(12000) / 24000
    picked = []
    for i, ipa in enumerate(("mˈaː4.", "mˈaː5.", "mˈaː6.")):
        x = np.pad(0.3 * np.sin(2 * np.pi * 150 * t).astype(np.float32), (1200, 2400))
        sf.write(str(tmp_path / f"vm_adam/{i}.wav"), x, 24000)
        picked.append({"id": str(i), "voice": "vm_adam", "ipa": ipa, "n_syll": 1, "clear": i != 2,
                       "audio_path": f"vm_adam/{i}.wav"})
    row = {"id": "tones_1", "text": "Mả, mã, mạ.", "ipa": "mˈaː4, mˈaː5, mˈaː6.", "n_syll": 3, "source": "tones",
           "kind": "tones", "round": 2, "split": "train", "voices": ["vm_adam"], "takes": 0}
    write_jsonl(tmp_path / "corpus.jsonl", [row])
    run = ["--corpus", str(tmp_path / "corpus.jsonl"), "--takes", str(tmp_path)]
    write_jsonl(tmp_path / "picked.jsonl", picked)
    L.main(run)
    assert read_jsonl(tmp_path / "metadata.jsonl") == []  # one word has no clear take yet
    write_jsonl(tmp_path / "picked.jsonl", [{**r, "clear": True} for r in picked])
    L.main(run)
    L.main(run)
    [made] = read_jsonl(tmp_path / "metadata.jsonl")
    assert made["id"] == "vm_adam-tones_1.0" and made["words"] == ["0", "1", "2"]
    assert 1.5 + 2 * 0.17 < made["duration_s"] < 1.5 + 2 * 0.41 + 0.2
    assert S.plan_batches([{**row, "voice": "vm_adam"}], {"tones_1": row["takes"] - 1}, 4, 0) == []


def test_the_clearest_take_without_a_fault_wins():
    best, again, _ = _choose([
        _take("v-a", 0, margin=2.0), _take("v-a", 1, margin=-1.0), _take("v-a", 2, margin=-4.0),
        _take("v-b", 0, margin=2.0), _take("v-b", 1, edges=[4, 60]), _take("v-b", 2, clipped=0.01),
        _take("v-c", 0), _take("v-c", 1, speech=0.9), _take("v-c", 2, stray=True),
    ])
    assert {r["id"] for r in best} == {"v-a.2", "v-c.0"}
    assert again == [{"clip": "v-b", "takes": 3}]


def test_a_doubtful_take_is_only_good_enough_for_a_sentence():
    takes = [_take("v-a", i, margin=1.0) for i in range(3)] + [_take("v-b", i, margin=1.0) for i in range(3)]
    for row, _ in takes[3:]:
        row["source"] = "single"
    best, again, _ = _choose(takes)
    assert [(r["clip"], r["clear"]) for r in best] == [("v-a", False)]
    assert again == [{"clip": "v-a", "takes": 3}, {"clip": "v-b", "takes": 3}]


def test_the_melody_decides_about_marks():
    ends = (-1.0, 3.0, 0.5)
    takes = [_take(f"v-{name}", i, f"mˈaː{mark}", end=x) for name, mark in (("q", "?"), ("s", "."))
             for i, x in enumerate(ends)]
    # Statements without a question of the same words do not care.
    takes += [_take(f"v-n{k}", i, "ɓˈaː.", end=x) for k in range(4) for i, x in enumerate(ends)]
    best = {r["clip"]: r["attempt"] for r in _choose(takes)[0]}
    assert best["v-q"] == 1 and best["v-s"] == 0


def test_transcripts_send_the_choice_to_the_next_take():
    takes = [_take("v-a", 0, margin=-5.0), _take("v-a", 1, margin=-3.0)]
    bad = {"ok": False, "reason": "words", "missed": [0], "extra": 0}
    assert _choose(takes, {"v-a.0": bad})[0][0]["id"] == "v-a.1"
    other = {**bad, "missed": [1]}
    assert _choose(takes, {"v-a.0": bad, "v-a.1": other})[1] == [{"clip": "v-a", "takes": 2}]
    # The same word missed in every take: the recognizer does not know it.
    assert _choose(takes, {"v-a.0": bad, "v-a.1": bad})[0][0]["id"] == "v-a.0"
    assert _choose(takes, {"v-a.0": {**bad, "missed": [0, 1]}, "v-a.1": bad})[0][0]["id"] == "v-a.1"
    assert _choose(takes, {"v-a.0": {**bad, "extra": 1}, "v-a.1": bad})[0][0]["id"] == "v-a.1"


# -- pack


def _pack(root: Path, ids: list[str], seed: int, mean: float, std: float) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    root.mkdir()
    n = [int(x) for x in rng.integers(5, 9, len(ids))]
    arrays = {
        "tokens": np.concatenate([[0, 1, 0]] * len(ids)).astype(np.int16),
        "durs": np.concatenate([[1, k - 2, 1] for k in n]).astype(np.int16),
        "feats": rng.normal(size=(sum(n), N_FEAT)).astype(np.float32),
        "audio": rng.integers(-99, 99, sum(n) * 300).astype(np.int16),
    }
    for name, x in arrays.items():
        np.save(root / f"{name}.npy", x)
    at = np.cumsum([0, *n])
    write_jsonl(root / "clips.jsonl", [
        {"id": c, "voice": "vm_adam", "spk_id": 3, "split": "val" if i == 0 else "train", "tok_off": 3 * i,
         "n_tok": 3, "frame_off": int(at[i]), "n_frames": n[i]} for i, c in enumerate(ids)])
    (root / "meta.json").write_text(json.dumps({
        "format": 1, "sample_rate": 24000, "hop": 300, "voices": ALL, "energy_norm": {"mean": mean, "std": std},
        "lf0_mean": mean, "n_clips": len(ids), "n_frames": sum(n), "hours": 0.0}), encoding="utf-8")
    return arrays


def test_the_old_clips_stay_as_they_are_and_the_new_ones_get_their_scale(tmp_path):
    a = _pack(tmp_path / "old", ["vm_adam-wiki_1", "vm_adam-conv_2"], 0, mean=-3.0, std=2.0)
    b = _pack(tmp_path / "new", ["vm_adam-talk_3"], 1, mean=-1.0, std=0.5)
    (tmp_path / "old/first_syllables.jsonl").write_text('{"id": "vm_adam-wiki_1"}\n', encoding="utf-8")
    out = tmp_path / "pack"
    meta = E.merge(tmp_path / "old", tmp_path / "new", out, {"vm_adam-talk_3": {"round": 2, "source": "talk"}})
    for name in a:
        both = np.load(out / f"{name}.npy")
        np.testing.assert_array_equal(both[: len(a[name])], a[name])
        if name != "feats":
            np.testing.assert_array_equal(both[len(a[name]) :], b[name])
    new = np.load(out / "feats.npy")[len(a["feats"]) :]
    np.testing.assert_array_equal(new[:, :-1], b["feats"][:, :-1])
    np.testing.assert_allclose(new[:, -1] * 2.0 - 3.0, b["feats"][:, -1] * 0.5 - 1.0, atol=1e-5)

    rows = read_jsonl(out / "clips.jsonl")
    assert [(r["round"], r["source"], r["split"]) for r in rows] == [
        (1, "wikipedia", "val"), (1, "conversation", "train"), (2, "talk", "val")]
    assert rows[2]["frame_off"] == len(a["feats"]) and rows[2]["tok_off"] == 6
    assert meta["energy_norm"] == {"mean": -3.0, "std": 2.0} and meta["lf0_mean"] == -3.0
    assert meta["n_frames"] == len(np.load(out / "feats.npy")) and (out / "first_syllables.jsonl").exists()


def test_a_list_of_wrong_syllables_brings_rejected_clips_back(tmp_path):
    ids = ["vm_adam-wiki_1", "vm_adam-wiki_2", "vm_adam-wiki_3"]
    _pack(tmp_path / "old", ids, 0, mean=-3.0, std=2.0)
    rows = read_jsonl(tmp_path / "old/clips.jsonl")
    write_jsonl(tmp_path / "old/clips.jsonl", [{**r, "split": s} for r, s in zip(rows, ("val", "rejected", "rejected"))])
    _pack(tmp_path / "new", ["vm_adam-talk_3"], 1, mean=-1.0, std=0.5)
    (tmp_path / "old/first_syllables.jsonl").write_text("{}\n", encoding="utf-8")
    wrong = tmp_path / "wrong.jsonl"
    wrong.write_text('{"id": "vm_adam-wiki_2"}\n', encoding="utf-8")
    E.merge(tmp_path / "old", tmp_path / "new", tmp_path / "pack", {"vm_adam-talk_3": {"round": 2}}, wrong,
            {"vm_adam-wiki_1", "vm_adam-wiki_2"})
    assert [r["split"] for r in read_jsonl(tmp_path / "pack/clips.jsonl")[:3]] == ["val", "train", "rejected"]
    assert (tmp_path / "pack/wrong_syllables.jsonl").read_bytes() == wrong.read_bytes()
    assert not (tmp_path / "pack/first_syllables.jsonl").exists()


def test_a_further_round_keeps_the_list_of_wrong_syllables_and_names_the_moods(tmp_path):
    _pack(tmp_path / "old", ["vm_adam-wiki_1"], 0, mean=-3.0, std=2.0)
    (tmp_path / "old/wrong_syllables.jsonl").write_text('{"id": "vm_adam-wiki_1"}\n', encoding="utf-8")
    _pack(tmp_path / "new", ["vm_adam-vui_3"], 1, mean=-1.0, std=0.5)
    clip = {"round": 3, "source": "talk", "kind": "life", "attempt": 4, "mood": "vui", "mood_score": 2.5}
    E.merge(tmp_path / "old", tmp_path / "new", tmp_path / "pack", {"vm_adam-vui_3": E.fields(clip)})
    old, new = read_jsonl(tmp_path / "pack/clips.jsonl")
    assert (new["mood"], new["mood_score"], new["take"], new["round"]) == ("vui", 2.5, 4, 3) and "mood" not in old
    assert (tmp_path / "pack/wrong_syllables.jsonl").exists()
    calm = E.fields({**clip, "mood": "neutral", "system": "vieneu"})
    assert (calm["mood"], calm["system"], calm["round"]) == ("neutral", "vieneu", 3)
    assert E.fields({k: v for k, v in clip.items() if "mood" not in k}) == {
        "round": 3, "source": "talk", "kind": "life", "take": 4}


# -- the runner


def test_the_runner_never_writes_to_the_first_round():
    spec = importlib.util.spec_from_file_location("run_round2", ROOT / "scripts" / "run_round2.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    first, work = Path("first"), Path("work")
    for commands in runner.plan(first, work, first / "pack").values():
        for cmd in commands:
            outputs = [cmd[i + 1] for i, a in enumerate(cmd) if a in ("--out", "--takes", "--audio", "--meta")]
            assert all(Path(p).parts[0] == "work" for p in outputs), cmd
