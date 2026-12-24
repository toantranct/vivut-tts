from __future__ import annotations

import re

import numpy as np
import pytest

from vivut.text import phrasing
from vivut.text.phrasing import (
    LIGHT_COMMA, add_pauses, belong_together, find_pauses, light_commas, load_model, spelling,
)

VOICES = ["vf_mai_anh", "vm_duc_tri", "vf_kim_thanh", "vm_adam"]
SENTENCES = [
    "tôi gọi cho anh ấy ba lần nhưng không ai nghe máy.",
    "nếu bạn muốn ngủ ngon hơn thì nên tắt điện thoại trước khi đi ngủ khoảng một tiếng và đọc vài trang sách.",
    "tổng tiền là một triệu hai trăm năm mươi nghìn đồng, nếu anh chuyển khoản hôm nay thì bên em giảm thêm năm phần trăm.",
    "các bạn học sinh ở thành phố hồ chí minh được nghỉ học vì trời mưa to và nhiều con đường bị ngập nước.",
    "bạn có thể giải thích cho mình vì sao mặt trăng lúc nào cũng chỉ quay một mặt về phía chúng ta không?",
    "đi chợ nhớ mua giúp mẹ hai ký thịt, một bó rau muống, mười quả trứng và chai nước mắm loại ngon nhé con.",
]


def bare(text: str) -> str:
    return text.replace(",", "")


@pytest.mark.parametrize("voice", VOICES)
@pytest.mark.parametrize("sentence", SENTENCES)
def test_only_commas_are_added(sentence, voice):
    before = sentence.split()
    for strength in (None, 0.25, 0.5, 1.0):
        after = add_pauses(sentence, voice, strength).split()
        assert len(after) == len(before)
        assert all(b == a or b == a + "," for a, b in zip(before, after))


def test_a_long_sentence_gets_a_pause_before_the_connective():
    assert add_pauses(SENTENCES[0], "vm_duc_tri", 1.0) == "tôi gọi cho anh ấy ba lần, nhưng không ai nghe máy."


def test_strength_zero_and_unknown_voices_leave_the_text_as_it_is():
    for sentence in SENTENCES:
        for voice, strength in (("vm_duc_tri", 0.0), ("vf_nobody", 1.0), ("vf_nobody", None)):
            assert add_pauses(sentence, voice, strength) == sentence
            assert add_pauses(sentence, voice, strength, final=False) == sentence[:-1]


def test_a_higher_strength_adds_more_pauses():
    for voice in VOICES:
        n = [sum(add_pauses(s, voice, x).count(",") for s in SENTENCES) for x in (0, 0.25, 0.5, 0.75, 1)]
        assert n == sorted(n)
    assert n[0] < sum(add_pauses(s, "vm_duc_tri", 1).count(",") for s in SENTENCES)


@pytest.mark.parametrize("words", ["học sinh", "hồ chí", "chí minh", "thành phố", "phố hồ", "việt nam",
                                   "điện thoại", "Quần Áo", "nghìn chín", "mươi lăm", "trăm bảy"])
def test_words_names_and_numbers_belong_together(words):
    assert belong_together(*words.split())


def test_other_neighbours_do_not_belong_together():
    for words in ("lần nhưng", "máy và", "hơn so", "nước vì", "trứng và"):
        assert not belong_together(*words.split())


def test_no_pause_inside_words_and_numbers_at_any_limit():
    for sentence in SENTENCES:
        words = sentence.split()
        for i in find_pauses(words, 1, -99.0)[0]:
            assert not belong_together(words[i], words[i + 1])


def test_an_english_phrase_stays_whole():
    words = "mình hay dùng <en>google drive for desktop</en> để lưu ảnh và <en>g p u</en> để học máy".split()
    inside = {3, 4, 5, 11, 12}
    assert inside.isdisjoint(find_pauses(words, 1, -99.0)[0])
    # An open tag would be read as a sign, so the settled words never end inside of it.
    for n in range(1, len(words) + 1):
        part = add_pauses(" ".join(words[:n]), "vm_duc_tri", 1.0, final=False).split()
        assert len(part) == n or len(part) - 1 not in inside


def test_our_pauses_keep_their_distance():
    for sentence in SENTENCES:
        words = sentence.split()
        ours, _ = find_pauses(words, 1, -99.0)
        marks = [i for i, w in enumerate(words) if w[-1] in ",.?"]
        for i in ours:
            others = {-1, *marks, *ours} - {i}
            assert min(abs(i - j) for j in others) >= phrasing.SHORTEST


@pytest.mark.parametrize("voice", VOICES)
@pytest.mark.parametrize("strength", [None, 1.0])
def test_text_that_is_still_arriving_gives_the_same_pauses(voice, strength):
    for sentence in SENTENCES:
        words, whole = sentence.split(), add_pauses(sentence, voice, strength)
        longest = ""
        for n in range(1, len(words) + 1):
            # The mark after the last word has not arrived yet.
            part = add_pauses(" ".join(words[:n]).rstrip(",.?"), voice, strength, final=False)
            assert whole.startswith(part) and part.startswith(longest)
            assert n - len(part.split()) < phrasing.AFTER
            longest = part


def test_most_words_need_not_wait_for_the_fourth_word_after_them():
    waiting = [n - len(add_pauses(" ".join(s.split()[:n]), "vm_duc_tri", 0.5, final=False).split())
               for s in SENTENCES for n in range(1, len(s.split()))]
    assert np.mean(waiting) < 1


def test_the_spelling_of_the_tone_does_not_matter():
    assert spelling("hoá") == spelling("hóa") != spelling("hòa")
    assert spelling("Thuỷ") == spelling("thủy")


@pytest.mark.parametrize("text", ["", "dạ.", "dạ", ", .", "a b", "à, ừ, ờ.", "foo bar baz qux quux corge"])
def test_odd_texts(text):
    assert bare(add_pauses(text, "vm_duc_tri", 1.0)).split() == bare(text).split()
    assert bare(text).startswith(bare(add_pauses(text, "vm_duc_tri", 1.0, final=False)))


def test_the_model_is_small_and_complete():
    assert phrasing.MODEL.stat().st_size < 100_000
    m = load_model()
    assert m.voices == VOICES
    assert m.limits.shape == (len(VOICES), len(phrasing.STRENGTHS))
    assert (np.diff(m.limits) < 0).all()  # more pauses need a lower limit
    assert ((0 < m.default) & (m.default <= 1)).all()
    assert len(m.rows) + phrasing.OTHER + 1 == len(m.vectors)
    assert not any(re.search(r"\s|[,.]", w) for w in m.rows)


def test_the_library_decides_like_the_network_of_the_trainer(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from training.vi import phrasing as trainer

    monkeypatch.setattr(phrasing, "MODEL", phrasing.MODEL)  # ``use`` changes it
    torch.manual_seed(0)
    known = sorted({spelling(w.strip(",.?")) for s in SENTENCES for w in s.split()})
    words = ["", "", "", *known]
    net = trainer.Net(40, 8, 24, phrasing.BEFORE, phrasing.AFTER, len(VOICES))  # some have no vector
    for table in (net.last, net.next):
        torch.nn.init.normal_(table.weight)
    pair = words.index(spelling("điện")), words.index(spelling("thoại"))
    trainer.export(net, words, [pair], VOICES, tmp_path / "model.npz")
    trainer.use(tmp_path / "model.npz")
    text = trainer.Text([s.split() for s in SENTENCES], {w: i for i, w in enumerate(words) if i > 2})

    def score(gap: int, since: int, first: bool, known: int | None) -> float:
        row = np.full(len(text.gap), min(since, phrasing.FAR) - 1 + phrasing.FAR * first)
        with torch.no_grad():
            return float(net(text, np.array([gap]), row, known and np.array([known]))[0, 1])

    try:
        gap, found = 0, 0
        for sentence in SENTENCES:
            split = sentence.split()
            plain = [w.strip(",.?") for w in split]
            marks, expected, since, first = [w[-1] in ",.?" for w in split], [], 0, True
            for i in range(len(split) - 1):
                since += 1
                if not marks[i]:
                    near = marks[i + 1 : i + phrasing.SHORTEST]
                    if (since < phrasing.SHORTEST or any(near) or belong_together(plain[i], plain[i + 1])
                            or score(gap + i, since, first, 1) < -phrasing.SURELY_NOT
                            or score(gap + i, since, first, None) < 0):
                        continue
                    expected.append(i)
                since, first = 0, False
            assert find_pauses(split, 1, 0.0)[0] == expected
            gap, found = gap + len(split) - 1, found + len(expected)
        assert found > 3
    finally:
        load_model.cache_clear()
        belong_together.cache_clear()


# Commas that a voice reads through. The words are made of letters here, one token each.

NUMBERS = {tuple("một"), tuple("hai"), tuple("mười")}
SIGNS = {c: i for i, c in enumerate(" ,.?!;:—…" + LIGHT_COMMA, 200)}


@pytest.fixture()
def commas(monkeypatch):
    """The sentence as ``voice`` reads it, with light commas in it; unfinished, what is settled."""
    monkeypatch.setattr(phrasing, "_numerals", lambda: tuple(NUMBERS))

    def read(sentence, voice="vf_mai_anh", final=True, knows=True):
        vocab = SIGNS | {c: ord(c) for c in sentence if c not in SIGNS}
        vocab |= {c: ord(c) for word in NUMBERS for c in word}
        if not knows:
            del vocab[LIGHT_COMMA]
        ids = [0, *(vocab[c] for c in re.sub(r"(?<=[,.?!;:—…]) ", "", sentence)), 0][: None if final else -1]
        out, end = light_commas(ids, vocab, voice, final)
        assert len(out) == len(ids) and (end == len(ids) or not final)
        letters = {i: c for c, i in vocab.items()} | {0: ""}
        return re.sub(rf"([,.?!;:—…{LIGHT_COMMA}])(?=.)", r"\1 ", "".join(letters[i] for i in out[:end]))

    return read


@pytest.mark.parametrize(("sentence", "expected"), [
    ("dạ, em chào anh ạ.", "dạ‿ em chào anh ạ."),
    ("trời vẫn rất nóng, anh ạ.", "trời vẫn rất nóng‿ anh ạ."),
    ("đã là tháng chín, tuy nhiên, trời vẫn nóng.", "đã là tháng chín‿ tuy nhiên‿ trời vẫn nóng."),
    ("nhà có cam, táo, ổi, và một con mèo.", "nhà có cam‿ táo‿ ổi‿ và một con mèo."),
    ("tôi gọi ba lần, nhưng không ai nghe.", "tôi gọi ba lần, nhưng không ai nghe."),  # two whole phrases
    ("bán mười, hai mươi cái.", "bán mười, hai mươi cái."),  # else it is twelve
    ("bán hai, ba cái.", "bán hai‿ ba cái."),
    ("dạ; em chào anh ạ.", "dạ; em chào anh ạ."),
    ("a, b, c, d, e, f, g, h, i, k, l, m, n, o.", "a‿ b‿ c‿ d‿ e‿ f‿ g‿ h‿ i‿ k‿ l‿ m, n‿ o."),  # and a breath
    ("dạ.", "dạ."), ("dạ,", "dạ,"), (", dạ, vâng", ", dạ‿ vâng"), ("", ""),
])
def test_commas_beside_a_short_phrase_are_light(commas, sentence, expected):
    assert commas(sentence) == commas(sentence, "vm_adam") == expected
    # The others pause at every comma, and an older model has no light one.
    assert commas(sentence, "vm_duc_tri") == commas(sentence, "vf_kim_thanh") == sentence
    assert commas(sentence, knows=False) == sentence


@pytest.mark.parametrize("sentence", [
    "dạ, em chào anh ạ.", "đã là tháng chín, tuy nhiên, trời vẫn nóng.", "bán mười, hai mươi cái, thật đấy.",
    "đi chợ nhớ mua giúp mẹ hai ký thịt, một bó rau muống, ổi, và chai nước mắm loại ngon nhé con, nghe chưa.",
])
def test_commas_of_a_sentence_that_is_still_arriving(commas, sentence):
    whole, words, longest = commas(sentence), sentence.split(), ""
    for n in range(1, len(words) + 1):
        part = commas(" ".join(words[:n]).rstrip(",."), final=False)
        assert whole.startswith(part) and part.startswith(longest)
        assert n - len(part.split()) <= phrasing.SHORT  # nothing waits for more than two words
        longest = part


def test_numbers_are_known_by_their_sounds():
    pytest.importorskip("sea_g2p")
    from vivut.text.textnorm_vi import build_vi_vocab, text_to_vi_ids

    letters = " ;:,.!?—…ˈˌAIOTWYabcdefhijklmnopstuvwxyzæðŋɑɔəɛɜɡɣɪɲɹʃʊʌʒʤʧθᵊ"
    vocab = build_vi_vocab({c: 200 + i for i, c in enumerate(letters)}) | {LIGHT_COMMA: 104}

    def light(sentence):
        return light_commas(text_to_vi_ids(sentence, vocab)[0], vocab, "vm_adam")[0].count(104)

    assert light("Bán mười, hai mươi cái.") == light("Số năm, sáu, bảy.") == 0
    assert light("Bán cam, táo, ổi.") == 2 and light("Dạ, hai mươi cái ạ.") == 1
