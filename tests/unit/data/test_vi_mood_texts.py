"""The lines that teach the moods: moods.txt and build_moods."""
from __future__ import annotations

import json
import unicodedata
from collections import Counter
from pathlib import Path

import pytest

pytest.importorskip("sea_g2p")
fuzz = pytest.importorskip("rapidfuzz").fuzz

from vivut.text.textnorm_vi import TONE_TOKENS, build_vi_vocab, tokenize_ipa
from data.vi import build_moods as M
from data.vi.build_corpus import RUDE, bare_words, parse_word

ROOT = Path(__file__).resolve().parents[3]
SYMBOLS = " ;:,.!?—…abdefhijklmnopstuvwxyzæŋɲɔəɛɣʧʤɡɹɪʊʌɑɜˈˌθðʃʒAIOWY"
BASE = {t: i for i, t in enumerate(SYMBOLS, start=101)}
VOCAB = build_vi_vocab(BASE)
VOICES = json.loads((ROOT / "data/vi/voices.json").read_text(encoding="utf-8"))
EVERY_MOOD = (M.NEUTRAL, *M.MOODS)


@pytest.fixture(scope="module")
def built():
    return M.build(VOCAB, VOICES)


def test_every_line_is_one_readable_sentence(built):
    train, held, dropped = built
    assert not dropped  # nothing unreadable, repeated or like a held-out line
    for r in (*train, *held):
        text = r["text"]
        assert text == " ".join(text.split()) and unicodedata.is_normalized("NFC", text)
        assert text[0].isupper() and text[-1] in ".?!" and r["ipa"][-1] == text[-1], text
        assert 2 <= r["n_syll"] <= 20, text
        assert not RUDE & set(bare_words(r["norm"])), text


def test_rows_are_like_those_of_the_second_round_with_a_mood(built):
    train, held, _ = built
    fields = ["id", "text", "norm", "ipa", "n_syll", "source", "kind", "round", "split", "voices",
              "takes", "mood"]
    assert all(list(r) == fields and r["source"] == "talk" and r["takes"] == 3 for r in train)
    assert len({r["id"] for r in (*train, *held)}) == len(train) + len(held)
    assert {r["split"] for r in train} == {"train"} and {r["split"] for r in held} == {"heldout"}
    assert list(dict.fromkeys(r["mood"] for r in train)) == list(EVERY_MOOD)


def test_every_voice_has_enough_of_every_mood(built):
    for mood in M.MOODS:
        rows = [r for r in built[0] if r["mood"] == mood]
        for v in VOICES:
            assert 440 <= sum(v["name"] in r["voices"] for r in rows) <= 480
        kinds = Counter(r["kind"] for r in rows)
        assert 0.45 <= kinds["assistant"] / (kinds["assistant"] + kinds["life"]) <= 0.55


def test_the_shared_lines_are_the_same_in_every_mood_and_voice(built):
    shared = {mood: {r["norm"] for r in built[0] if r["mood"] == mood and r["kind"] == "shared"}
              for mood in EVERY_MOOD}
    assert len(shared[M.NEUTRAL]) >= 150 and len(set(map(frozenset, shared.values()))) == 1
    neutral = [r for r in built[0] if r["mood"] == M.NEUTRAL]
    assert {r["norm"] for r in neutral} == shared[M.NEUTRAL]
    assert all(len(r["voices"]) == len(VOICES) for r in built[0] if r["kind"] == "shared")
    assert not any("!" in r["text"] for r in neutral)


def test_regional_wording_is_read_by_that_region_only(built):
    region = {v["name"]: v["region"] for v in VOICES}
    for r in built[0]:
        words, regions = set(bare_words(r["norm"])), {region[v] for v in r["voices"]}
        if words & {"tui", "hông", "nghen", "hổng", "vầy"}:
            assert regions == {"Nam"}, r["text"]
        if words & {"giời", "u", "bu"}:
            assert regions == {"Bắc"}, r["text"]


def test_every_mood_of_every_voice_has_all_tones_and_sounds(built):
    def parts(rows):
        found = [parse_word(p)[0] for r in rows for p in r["ipa"].split()]
        return [Counter(s[i] for s in found if s) for i in range(5)]

    everything = parts(built[0])
    for mood in M.MOODS:
        for v in VOICES:
            rows = [r for r in built[0] if r["mood"] == mood and v["name"] in r["voices"]]
            tones = Counter(t for r in rows for t in tokenize_ipa(r["ipa"]))
            assert min(tones[t] for t in TONE_TOKENS) >= 100
            for unit, (all_of_them, mine) in enumerate(zip(everything, parts(rows))):
                rare = {x for x in all_of_them if mine[x] < 8} - {"p"}  # p: loan words only
                assert not rare, (mood, v["name"], unit, rare)


def test_held_out_lines_are_not_trained_on_nor_lines_like_them(built):
    train, held, _ = built
    assert Counter(r["mood"] for r in held) == dict.fromkeys(EVERY_MOOD, 20)
    texts = {" ".join(bare_words(r["norm"])) for r in train}
    for r in held:
        text = " ".join(bare_words(r["norm"]))
        assert max(fuzz.ratio(text, t) for t in texts) < 70, text


def test_a_line_like_a_held_out_one_is_left_out(tmp_path, monkeypatch):
    lines = tmp_path / "moods.txt"
    lines.write_text("## neutral shared all\nCái ghế gỗ kê sát cửa sổ phòng khách.\n"
                     "## vui life nam\nTrời ơi, đã quá, nước mát lạnh luôn nè!\nVui quá hà!\n"
                     "## vui heldout nam\nTrời ơi, đã ghê, nước mát lạnh luôn nè!\n", encoding="utf-8")
    monkeypatch.setattr(M, "LINES", lines)
    train, held, dropped = M.build(VOCAB, VOICES)
    assert dropped == {"held out": 1} and [r["mood"] for r in held] == ["vui"]
    assert [r["text"] for r in train if r["mood"] == "vui"] == [
        "Cái ghế gỗ kê sát cửa sổ phòng khách.", "Vui quá hà!"]
    assert [len(r["voices"]) for r in train if r["mood"] == "vui"] == [4, 2]
    lines.write_text("## happy life all\nVui quá!\n", encoding="utf-8")
    with pytest.raises(ValueError, match="happy"):
        M.build(VOCAB, VOICES)


def test_the_files_are_written(tmp_path):
    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps(BASE, ensure_ascii=False), encoding="utf-8")
    assert M.main(["--out", str(tmp_path), "--vocab", str(vocab)]) == 0
    rows, held = ([json.loads(x) for x in (tmp_path / f"corpus/{name}.jsonl").read_text(
        encoding="utf-8").splitlines()] for name in ("corpus", "heldout"))
    stats = json.loads((tmp_path / "corpus/corpus_stats.json").read_text(encoding="utf-8"))
    assert stats["rows"] == len(rows) and len(held) == 140 == sum(stats["heldout"].values())
    assert stats["takes"] == 3 * sum(len(r["voices"]) for r in rows)
    assert list(stats["moods"]) == list(EVERY_MOOD)
