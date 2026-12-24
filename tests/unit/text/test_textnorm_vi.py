from __future__ import annotations

import itertools
import json
import os
import random
import warnings

import pytest

from vivut.text import split as textnorm
from vivut.text.split import (
    CONTEXT_TOKENS,
    LOOKAHEAD_TOKENS,
    MAX_CHARS,
    MAX_TOKENS,
    PARAGRAPH_PAUSE,
    SENTENCE_PAUSE,
    load_vocab,
    split_vi_text,
    text_to_phoneme_ids,
)
from vivut.text.textnorm_vi import (
    VI_TOKEN_IDS,
    build_vi_vocab,
    embedding_warm_start,
    is_vietnamese_voice,
    phonemize_vi,
    tokenize_ipa,
    tokens_to_ids,
)

# The symbols of the English vocabulary, on ids that the Vietnamese tokens leave free.
BASE = dict(
    zip(
        " ;:,.!?—…ˈˌAIOTWYabcdefhijklmnopstuvwxyzæðŋɑɔəɛɜɡɣɪɲɹʃʊʌʒʤʧθᵊ",
        (i for i in range(1, 178) if i not in VI_TOKEN_IDS.values()),
    )
)
LONG = (
    "Khi trời vừa hửng sáng, những người dân trong làng đã thức dậy, chuẩn bị đồ ăn cho gia đình, "
    "rồi cùng nhau ra đồng gặt lúa, vì năm nay thời tiết thuận lợi nên ai cũng mong có một vụ mùa "
    "bội thu, đủ để trả hết nợ, sửa lại mái nhà đã cũ, và cho các con được tiếp tục đi học ở "
    "trường trên huyện."
)


@pytest.fixture()
def vocab_path(tmp_path, monkeypatch):
    pytest.importorskip("sea_g2p")
    monkeypatch.setattr(textnorm, "_warned", set())
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps(build_vi_vocab(BASE)), encoding="utf-8")
    return path


# -- tokens ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("ipa", "tokens"),
    [
        ("t̪wˈaː2n", ["t̪", "w", "<huyen>", "aː", "-n"]),  # toàn
        ("mˈaːɜt̪", ["m", "<sac_nhap>", "aː", "-t"]),  # mát
        ("mˈaː6t̪", ["m", "<nang_nhap>", "aː", "-t"]),  # mạt
        ("ˈy2, ˈaː6.", ["<huyen>", "y", ",", "<nang>", "aː", "."]),  # ừ, ạ.
    ],
)
def test_syllable_tokens(ipa, tokens):
    assert tokenize_ipa(ipa) == tokens


def test_the_six_tones_reach_the_model():
    vocab = build_vi_vocab(BASE)
    syllables = [f"mˈaː{mark}" for mark in ("", "2", "ɜ", "4", "5", "6")]  # ma mà má mả mã mạ
    assert len({tuple(tokens_to_ids(tokenize_ipa(s), vocab)[0]) for s in syllables}) == 6


def test_vi_vocab_uses_free_rows_of_the_embedding():
    vocab = build_vi_vocab(BASE)
    assert len(set(vocab.values())) == len(vocab)
    assert all(0 < i < 178 for i in VI_TOKEN_IDS.values())  # 0 is BOS/EOS, 178 is PAD
    assert set(VI_TOKEN_IDS.values()) <= set(embedding_warm_start(BASE))
    with pytest.raises(ValueError, match="already used"):
        build_vi_vocab({**BASE, "q": VI_TOKEN_IDS["<sac>"]})


# -- routing ---------------------------------------------------------------


def test_vietnamese_voices_use_the_vietnamese_frontend(vocab_path, monkeypatch):
    assert is_vietnamese_voice("vf_mai_anh") and is_vietnamese_voice("vm_hai_dang")
    assert not is_vietnamese_voice("af_bella")

    def no_english(british):
        raise AssertionError("the English phonemizer was used")

    monkeypatch.setattr(textnorm, "_get_g2p", no_english, raising=False)
    ids = text_to_phoneme_ids("mạ", vocab_path, "vf_mai_anh")
    vocab = load_vocab(vocab_path)
    assert ids == [0, vocab["m"], vocab["<nang>"], vocab["aː"], vocab["."], 0]
    with pytest.raises(ValueError, match="empty"):
        text_to_phoneme_ids(" \n ", vocab_path, "vf_mai_anh")


def test_english_vocabulary_is_rejected(vocab_path):
    vocab_path.write_text(json.dumps(BASE), encoding="utf-8")
    with pytest.raises(ValueError, match="no Vietnamese tokens"):
        text_to_phoneme_ids("xin chào", vocab_path, "vf_mai_anh")


def test_unknown_tokens_are_reported_once(vocab_path):
    vocab = build_vi_vocab(BASE)
    del vocab["-ŋ"]
    vocab_path.write_text(json.dumps(vocab), encoding="utf-8")
    with pytest.warns(UserWarning, match="-ŋ"):
        text_to_phoneme_ids("không", vocab_path, "vf_mai_anh")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        text_to_phoneme_ids("trong", vocab_path, "vf_mai_anh")


def test_vocab_is_read_again_when_the_file_changes(tmp_path):
    path = tmp_path / "vocab.json"
    path.write_text('{"a": 1}', encoding="utf-8")
    first = load_vocab(path)
    assert load_vocab(path) is first
    path.write_text('{"a": 2}', encoding="utf-8")
    os.utime(path, ns=(1, 1))
    assert load_vocab(path) == {"a": 2}


# -- splitting -------------------------------------------------------------


def _spoken(parts):
    return [i for p in parts for i in p.ids[p.start : p.stop]]


def test_sentences_and_paragraphs_get_pauses(vocab_path):
    text = "Hôm nay trời đẹp quá trời.\nTôi muốn đi chơi với bạn. Bạn có muốn đi không?\n\n👍\n"
    parts = list(split_vi_text(text, vocab_path))
    assert [p.pause for p in parts] == [0.0, PARAGRAPH_PAUSE, SENTENCE_PAUSE]
    assert all((p.start, p.stop) == (0, len(p.ids)) and p.ids[0] == p.ids[-1] == 0 for p in parts)


@pytest.mark.parametrize(
    "text", ["", "  \t", "\n\n", "...", "?!", "—", "👍🎉", "中文", "\ud83d", "\x00\u200b"]
)
def test_nothing_to_read(vocab_path, text):
    assert list(split_vi_text(text, vocab_path)) == []


@pytest.mark.parametrize("text", ["Ừ.", "Vâng ạ!", "Hả?", "5", "ok nhé 😂", "Xin \ud83dchào"])
def test_short_replies_are_one_part(vocab_path, text):
    (part,) = split_vi_text(text, vocab_path)
    assert (part.start, part.stop) == (0, len(part.ids))


def test_line_break_inside_a_sentence_is_not_a_pause(vocab_path):
    wrapped = "Đây là một câu dài bị ngắt dòng ở giữa vì\nkhung chữ quá hẹp cho cả câu."
    (part,) = split_vi_text(wrapped, vocab_path)
    assert part.ids == text_to_phoneme_ids(wrapped, vocab_path, "vf_mai_anh")
    assert len(list(split_vi_text("Mục một\nmục hai", vocab_path))) == 2


@pytest.mark.parametrize("text", [LONG, LONG.replace(",", "")])
def test_long_sentences_are_cut_with_context(vocab_path, text):
    ids = text_to_phoneme_ids(text, vocab_path, "vf_mai_anh")
    assert len(ids) > 2 * MAX_TOKENS
    vocab = load_vocab(vocab_path)
    parts = list(split_vi_text(text, vocab_path))
    assert len(parts) > 1 and _spoken(parts) == ids  # every token is spoken once
    spoken = 0
    for p in parts:
        assert len(p.ids) <= MAX_TOKENS + LOOKAHEAD_TOKENS + 1 and p.ids[0] == 0 and p.pause == 0.0
        assert p.start == 0 or p.start > CONTEXT_TOKENS
        spoken += p.stop - p.start
        if spoken < len(ids):
            assert p.ids[p.stop :] == ids[spoken : spoken + LOOKAHEAD_TOKENS]
            assert p.ids[p.stop - 1] == vocab["," if "," in text else " "]


def test_cutting_always_advances():
    """Also without a comma or a space in the right place, for example in a very long word."""
    rng = random.Random(0)
    for _ in range(600):
        weights = [rng.choice([0, 0.003, 0.02, 0.2]), rng.choice([0, 0.003, 0.02, 0.2]), 1]
        ids = [0, *rng.choices([16, 3, 50], weights, k=rng.randint(100, 900)), 0]  # " ", ",", sounds
        parts = list(itertools.islice(textnorm._cut_long(ids, {" ": 16, ",": 3}, 0.0), len(ids)))
        assert _spoken(parts) == ids
        assert all(0 <= p.start < p.stop <= len(p.ids) for p in parts)
        assert len(parts) <= 2 + len(ids) // 40


def test_long_lines_are_normalized_in_pieces():
    line = "Tiến sĩ TS. Lan đã đến đây từ hôm qua. " * 40
    pieces = list(textnorm._pieces(line))
    assert "".join(pieces) == line and all(len(p) <= MAX_CHARS for p in pieces)
    assert all(p.endswith("hôm qua. ") for p in pieces)  # never after "TS."
    assert [len(p) for p in textnorm._pieces("a" * (MAX_CHARS + 1))] == [MAX_CHARS, 1]


def test_a_panic_of_the_normalizer_is_survived(monkeypatch):
    class PanicException(BaseException):
        pass

    def normalize(text):
        if len(text) > 10:
            raise PanicException
        return text

    monkeypatch.setattr(textnorm, "normalize_vi", normalize)
    assert textnorm._normalize("1.1.1.1.1.1.").replace(" ", "") == "1.1.1.1.1.1."
    monkeypatch.setattr(textnorm, "normalize_vi", lambda text: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        textnorm._normalize("abc")


@pytest.mark.parametrize("text", [
    "Mình là Qwen, một mô hình ngôn ngữ lớn do Alibaba phát triển.",  # sea-g2p makes two words of "qwen"
    "ChatGPT do OpenAI làm ra.", "Video này do YouTube đề xuất.", "Do Alibaba.",
])
def test_do_next_to_foreign_names_is_vietnamese(text):
    ipa = phonemize_vi(text)
    assert "zˈɔ" in ipa and "dˈuː" not in ipa


def test_english_phrases_stay_english():
    assert "ˈɪn" in phonemize_vi("Hàng made in China.")
    for text in ("Khẩu hiệu Just do it của Nike.", "What do you want?", "Do Apple products last?"):
        assert "dˈuː" in phonemize_vi(text)


@pytest.mark.parametrize("template", [
    "Mình là {} do {} phát triển.", "Chuyển từ {} sang {} có khó không?", "{} so với {} thì sao, may ra ai biết?",
])
def test_vietnamese_words_do_not_depend_on_the_foreign_names(template):
    def around(first, second):
        """What is read before, between and after the names."""
        ipa = phonemize_vi(template.format(first, second))
        for name in (first, second):
            ipa = ipa.replace(phonemize_vi(name).strip("."), "|")
        return ipa

    assert {around(*names) for names in (("Qwen", "Google"), ("Windows", "Techcombank"))} == {around("Lan", "Lan")}
