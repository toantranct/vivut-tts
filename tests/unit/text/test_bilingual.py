"""Every word of a mixed text gets a language and its sounds, also while the text is still being written."""
from __future__ import annotations

import json

import pytest

pytest.importorskip("sea_g2p")

from vivut import normalize  # noqa: E402
from vivut.text import bilingual  # noqa: E402
from vivut.text.bilingual import (  # noqa: E402
    are_english,
    certain_mixed,
    english_clauses,
    normalize_mixed,
    phonemize_words,
    split_mixed,
)
from vivut.text.textnorm_vi import _READINGS, _vietnamese_reading, normalize_vi, phonemize_vi  # noqa: E402


def english(text: str) -> list[str]:
    return [w.text.strip(".,?!") for w in phonemize_words(text) if w.english]


@pytest.mark.parametrize(("text", "expected"), [
    ("Hôm nay trời đẹp quá, mình đi chơi nhé!", ""),
    ("Mai Lan đi chợ mua cam, me và xoài.", ""),
    ("Nước giếng trong veo, mát lạnh.", ""),
    ("Truyện thần Kim Qui thì ai cũng biết.", ""),
    ("I am completely worn out.", "i am completely worn out"),
    ("Could I have the bill, please?", "could i have the bill please"),
    ("Chiều nay team mình có meeting về deadline của project mới.", "team meeting deadline project"),
    ("Từ này nghĩa là mệt lử, ví dụ: I am completely worn out.", "i am completely worn out"),
    ("Anh do dự mãi, just do it đi!", "just do it"),
])
def test_words_that_are_english(text, expected):
    assert english(text) == expected.split()


def test_words_depend_on_those_around_them():
    assert are_english(["do", "anh", "làm"]) == [False] * 3
    assert are_english(["just", "do", "it"]) == [True] * 3
    assert are_english([]) == []


def test_vietnamese_text_is_read_as_before():
    for text in ("Hôm nay trời đẹp quá, mình đi chơi nhé!", "Bà ngoại dậy sớm, nấu xôi cho cả nhà ăn sáng."):
        assert " ".join(w.sounds for w in phonemize_words(text)) == phonemize_vi(text)


def test_marks_letters_and_nothing():
    text = "Bộ KPI quý này hơi căng, nhỉ?"
    norm = normalize_vi(text)
    assert "<en>" in norm  # around the letters
    words = phonemize_words(text)
    assert " ".join(w.text for w in words) == norm.replace("<en>", "").replace("</en>", "")
    assert [w.text for w in words if w.english] == ["k", "p", "i"] and words == phonemize_words(norm, normalized=True)
    assert words[-1].sounds.endswith("?") and words[-2].sounds.endswith(",")
    assert phonemize_words("") == [] and phonemize_words("...") == []


@pytest.mark.parametrize(("text", "expected"), [
    ("Chapter 7 starts on page 142.", "<en>Chapter seven starts on page one hundred forty two</en>."),
    ("Khách nói: I need 2 tickets for 8 pm, please.", "khách nói, <en>I need two tickets for eight P M, please</en>."),
    ("Tôi nói I love you 3 lần rồi đó.", "tôi nói i love you ba lần rồi đó."),
    ("Gửi file PDF qua email trước 5h nhé.", "gửi file pê đê ép qua email trước năm giờ nhé."),
    ("iPhone 15 Pro Max giá 30 triệu.", "i phone mười lăm pro max giá ba mươi triệu."),
    ("Are you coming at 5? Xe chỉ còn 1 chỗ.", "<en>Are you coming at five</en>? xe chỉ còn một chỗ."),
    ("It costs $5.", "<en>It costs five dollars</en>."),
])
def test_numbers_are_said_in_the_language_of_their_clause(text, expected):
    assert normalize_mixed(text) == expected


def test_text_without_english_clauses_is_normalized_as_before():
    for text in ("Đơn hàng 1.250.000đ giao lúc 9h30 ngày 5/3.", "Meeting lúc 3pm ở phòng A2.", "TS. Lan khám lúc 3h.", ""):
        assert english_clauses(text) == [] and normalize_mixed(text) == normalize_vi(text)


def test_normalize_knows_both_editions():
    text = "**Họp** lúc 3h.\nI need 2 tickets for 8 pm."
    assert normalize(text, "pro") == "họp lúc ba giờ.\nI need two tickets for eight P M."
    assert normalize(text, edition="light") == normalize(text) != normalize(text, "pro")
    with pytest.raises(ValueError, match="Unknown edition 'max'"):
        normalize(text, "max")


def test_sentences_of_both_languages():
    assert split_mixed("Xong rồi. Let's go home at 5. Mai gặp lại nhé!\nVâng") == [
        "xong rồi.", "<en>Let's go home at five</en>.", "mai gặp lại nhé!", "vâng."]
    assert split_mixed("1." * 5000) and split_mixed("") == []


def test_the_table_has_only_words_that_need_it():
    """All others have their language by their letters."""
    table = json.loads(bilingual.WORDS.read_text(encoding="utf-8"))
    words = {*table["vi"], *table["en"]}
    assert 400 < len(words) and all(w.isascii() and "'" not in w and (len(w) > 1 or w in "ai") and (_vietnamese_reading(w) or w in _READINGS) for w in words)


# A text that is still being written


@pytest.mark.parametrize(("text", "sure"), [
    ("Chào bạn", "Chào"),  # "bạn" may go on
    ("Chào bạn, ", "Chào bạn"), ("Giá là 25.000 đồng ", "Giá là"), ("Giá là 25.000 đồng một ", "Giá là 25.000 đồng một"),
    ("Mình ở TP. HCM nhé ", "Mình ở"), ("Tốt. Do ", "Tốt"), ("Do ", ""), ("Do you ", "Do you"), ("Do bạn ", "Do bạn"),
    ("Cô ơi, may ", "Cô ơi"),  # "may mắn", or "may I borrow it?"
    ("Cô ơi, may mắn ", "Cô ơi, may mắn"), ("Hẹn lúc 3 giờ nhé ", "Hẹn lúc 3 giờ nhé"),
    ("Khách nói: I need 2 tickets ", "Khách nói"),  # three English words are a clause, and then it is "two"
    ("Khách nói: I need 2 tickets for ", "Khách nói: I need 2 tickets for"), ("This is Ms. ", "This is"), ("", ""), ("5 + 3 = 8", ""),
])
def test_certain_text(text, sure):
    assert text[: certain_mixed(text)] == sure


@pytest.mark.parametrize("text", [
    "Chiều nay team mình có meeting về deadline của project mới, see you there nhé. Khách nói: I need 2 tickets for 8 pm, please.",
    "Could I have the bill, please? Do anh ấy bận nên just do it đi! He said it costs $5, mắc quá trời.",
    "Từ 8:30 đến 14h30, thứ 2 - 6, gọi 0912 345 678 nhé bạn. Năm năm trước, GS. Lan (45 tuổi) ở Q. 3 mua 2,95 tỷ đồng cổ phiếu Apple.",
    "Nghe điện thoại thì đừng nói \"who are you\", nói \"may I ask who's calling\" cho nhã nhặn.",
])
def test_what_is_certain_is_never_read_in_another_way(text):
    """Letter by letter: the words of the certain part begin those of the whole text."""
    def words(part):
        return [w[1].strip(",.!?;:") for s in split_mixed(part) for w in phonemize_words(s, normalized=True) if w.sounds.strip(",.!?;:")]

    whole, most = words(text), 0
    for n in range(len(text)):
        end = certain_mixed(text[:n])
        if end > most:
            most, own = end, words(text[:end])
            assert own == whole[: len(own)], text[:end]
    assert most > 0.8 * len(text)
