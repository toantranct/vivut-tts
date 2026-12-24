"""The Vietnamese corpus builder on made-up text. Only the last test uses the phonemizer."""
from __future__ import annotations

import random
import re
from collections import Counter

import pytest

from vivut.text.textnorm_vi import build_vi_vocab
from data.vi import build_corpus as bc
from data.vi.practical import TEMPLATES, read_int, render, spell_numbers

SYMBOLS = " ,.!?abdefhijklmnopstuvwxyzæðŋɐɑɔəɛɡɣɪɲɹʃʊʌʒʤʧθˈˌAIOWYᵊᵻ"
VOCAB = build_vi_vocab({c: 200 + i for i, c in enumerate(SYMBOLS)})


def _line(syllables, source="wikipedia", text="Câu này."):
    return bc.Line(text, source, "", "câu này.", "", syllables, 0)


@pytest.mark.parametrize(
    ("n", "words"),
    [(0, "không"), (10, "mười"), (15, "mười lăm"), (21, "hai mươi mốt"), (24, "hai mươi bốn"),
     (25, "hai mươi lăm"), (105, "một trăm lẻ năm"), (110, "một trăm mười"),
     (1005, "một nghìn không trăm lẻ năm"), (1050, "một nghìn không trăm năm mươi"),
     (12500, "mười hai nghìn năm trăm"), (1250000, "một triệu hai trăm năm mươi nghìn"),
     (2050000, "hai triệu không trăm năm mươi nghìn")],
)
def test_read_int(n, words):
    assert read_int(n) == words


@pytest.mark.parametrize(
    ("written", "spoken"),
    [("Tăng 3,5% so với tháng 4.", "Tăng ba phẩy năm phần trăm so với tháng tư."),
     ("Có 1.250 người, đứng thứ 4.", "Có một nghìn hai trăm năm mươi người, đứng thứ tư."),
     ("Lần thứ 1 vào năm 2010.", "Lần thứ nhất vào năm hai nghìn không trăm mười.")],
)
def test_spell_numbers(written, spoken):
    assert spell_numbers(written) == spoken


@pytest.mark.parametrize("seed", range(5))
def test_every_template_gives_a_written_and_a_spoken_sentence(seed):
    rng = random.Random(seed)
    for template in TEMPLATES:
        written, spoken = render(template, rng)
        for text in (written, spoken):
            assert not re.search(r"[{}\[\]|]|\s\s", text), text
            assert text[0].isupper() and text[-1] in ".!?", text
        assert not re.search(r"\d", spoken), spoken


@pytest.mark.parametrize(
    ("text", "ok"),
    [
        ("Hôm nay trời đẹp quá, mình đi chơi nhé!", True),
        ("Thời tiết ở New York thế nào?", True),
        ("Dân số năm 2013 là 1.250 người, tăng 3,5%.", True),
        ("Nếu  là chính tắc thì  là một phép nhúng.", False),  # a formula was deleted
        ("Tàu có chiều dài , mạn thuyền rộng và sâu.", False),
        ("Ông sinh tại Huế (Việt Nam).", False),
        ("Các yếu tố lợi ích được phân loại như sau: 1.", False),
        ("Chi phí của UBND đã tăng lên.", False),  # acronyms belong to the practical sentences
        ("Theo J. Smith thì điều đó không đúng.", False),
        ("Vương Diên Hy giết Chu Văn Tiến ở Kiến Châu.", False),  # mostly names
        ("Có cam, táo, nho, xoài, chuối, vải.", False),
        ("Hom nay troi rat dep.", False),
        ("Xem thêm tại www.example.com nhé.", False),
        ("Gọi cho tôi theo số 0912 345 678.", True),  # the reading of numbers is checked later
        ("câu này không viết hoa.", False),
        ("Câu này không có dấu chấm", False),
    ],
)
def test_is_prose(text, ok):
    assert bc.is_prose(text) is ok


@pytest.mark.parametrize(
    ("title", "ok"),
    [("Trứng vịt muối", True), ("Huế", True), ("Cầu Trường Tiền (Huế)", True),
     ("Harold Kroto", False), ("Naka (tàu tuần dương Nhật)", False), ("Kraków", False)],
)
def test_foreign_titles_are_skipped(title, ok):
    assert bc.has_vietnamese_name(title) is ok


def test_article_sentences_keep_only_whole_sentences_of_paragraphs():
    text = "\n".join([
        "Huế là thành phố ở miền Trung. Nơi đây có nhiều chùa cổ. Mùa mưa kéo dài đến tháng chạp.",
        "Lịch sử",
        " Một mục trong danh sách dài hơn tám mươi ký tự cũng không phải là văn xuôi, nên bỏ đi.",
        "Ông làm việc tại TP. Huế trong nhiều năm liền. Sau đó ông chuyển ra ngoài Bắc sinh sống.",
        "Tham khảo",
        "Đoạn văn này nằm sau phần tham khảo nên không được đọc, dù nó dài và có đủ dấu chấm câu.",
    ])
    assert list(bc.article_sentences(text)) == [
        "Huế là thành phố ở miền Trung.",
        "Nơi đây có nhiều chùa cổ.",
        "Mùa mưa kéo dài đến tháng chạp.",
        "Sau đó ông chuyển ra ngoài Bắc sinh sống.",
    ]


def test_templated_sentences_do_not_flood():
    places = ["Xuân", "Hạ", "Thu", "Đông", "An", "Bình", "Hòa", "Lộc"]
    bot = [("w", f"{p} là một xã thuộc huyện {q}.") for p in places for q in places]
    human = [("w", "Người dân ở đây sống bằng nghề đánh cá.")]
    assert bc.drop_templates(bot + human) == [bot[0], bot[1], human[0]]


def test_typos_and_odd_wording_are_found_by_their_neighbours():
    counts = bc.Counts()
    counts.add("", ["Tốc độ của xe rất lớn.", "Xe có tốc độ của gió."] * 60)
    counts.add("", ["Mẹ là cô giáo."] * 9)
    counts.add("", ["Tốc dộ của xe rất lớn.", "Mẹ là có giáo."])
    counts.finish()
    assert counts.has_typo("Tốc dộ của xe rất lớn.")
    assert not counts.has_typo("Tốc độ của xe rất lớn.")
    assert not counts.has_typo("Mẹ là có giáo.")  # too little evidence
    assert counts.weakest_link("Tốc độ của xe rất lớn.") >= 59
    assert counts.weakest_link("Tốc dộ của xe rất lớn.") == 0


@pytest.mark.parametrize(
    ("phones", "parsed"),
    [
        ("t̪wˈaː2n,", (("t̪", "w", "aː", "-n", "<huyen>"), 0)),
        ("ˈe-ɜc", (("", "", "ĕ", "-c", "<sac_nhap>"), 0)),
        ("bˈaː.", (("b", "", "aː", "", "<ngang>"), 0)),
        ("fˈeɪsbʊk", (None, 2)),
        ("t̪ˈoj4x", (None, 0)),  # neither Vietnamese nor foreign
    ],
)
def test_parse_word(phones, parsed):
    assert bc.parse_word(phones) == parsed


def test_analyse_accepts_clean_lines_and_names_the_fault_of_others():
    def check(norm, ipa, docs=None):
        result = bc.analyse(("tatoeba", "", "Câu.", "Câu."), norm, ipa, VOCAB, docs)
        return result if isinstance(result, str) else result.n_syll

    assert check("tôi đi học.", "t̪ˈoj ɗˈi hˈɔ6k.") == 3
    assert check("tôi, , đi học.", "t̪ˈoj, , ɗˈi hˈɔ6k.") == "malformed text"
    assert check("tôi đi học", "t̪ˈoj ɗˈi hˈɔ6k") == "malformed text"
    assert check("tôi học đựơc.", "t̪ˈoj hˈɔ6k ɗˈy6 ˈəːsˈe.") == "word unknown to the phonemizer"
    assert check("tôi đi đăk.", "t̪ˈoj ɗˈi đˈaːk.") == "unknown token"
    assert check("facebook của tôi.", "fˈeɪsbʊk kˌuə4 t̪ˈoj.") == "too foreign"
    mixed = ("tôi dùng facebook mỗi ngày nhé.", "t̪ˈoj zˈu2ŋ fˈeɪsbʊk mˌo5j ŋˈa2j ɲˈɛɜ.")
    assert check(*mixed) == 7
    assert check(*mixed, Counter()) == "rare foreign word"
    assert check("đi học.", "ɗˈi hˈɔ6k.") == "length"


def _pool(rng, n=3000):
    """Lines of common syllables; one syllable occurs in three lines only."""
    tones = ["<ngang>", "<huyen>", "<sac>", "<nang>", "<hoi>", "<nga>"]
    common = [(o, "", v, "", t) for o in "bmlt" for v in ("aː", "i", "u") for t in tones]
    pool = []
    for i in range(n):
        source = "tatoeba" if i % 2 else "wikipedia"
        low, high = (3, 28) if i % 2 else (8, 28)
        pool.append(_line(rng.choices(common, k=rng.randint(low, high)), source))
    for i in (5, 505, 1505):
        pool[i].syllables[0] = ("x", "w", "i", "-w", "<hoi>")
    return pool


def test_selection_fills_every_length_and_takes_rare_syllables():
    counts = {"tatoeba": 300, "wikipedia": 500}

    def select(seed):
        rng = random.Random(seed)
        pool = _pool(random.Random(0))
        room = bc.make_room(counts)
        assert sum(room.values()) == 800
        wanted = Counter(room)
        lines = bc.cover(pool, room, rng)
        taken = {id(x) for x in lines}
        lines += bc.fill([x for x in pool if id(x) not in taken], room, rng)
        assert len({id(x) for x in lines}) == len(lines)
        assert Counter(bc.stratum(x) for x in lines) == wanted
        return pool, lines

    pool, lines = select(1)
    rare = ("x", "w", "i", "-w", "<hoi>")
    assert sum(rare in x.syllables for x in lines) == 3
    index = {id(x): i for i, x in enumerate(pool)}
    pool2, lines2 = select(1)
    index2 = {id(x): i for i, x in enumerate(pool2)}
    assert [index[id(x)] for x in lines] == [index2[id(x)] for x in lines2]


def test_rare_tones_are_preferred():
    dull = _line([("b", "", "aː", "", "<ngang>")] * 10)
    good = _line([("b", "", "aː", "", "<nga>")] * 2 + [("b", "", "aː", "", "<ngang>")] * 8)
    assert bc.weight(good) > bc.weight(dull)


def test_word_table_knows_only_vietnamese_words():
    line = _line([])
    line.norm, line.ipa = "xe đẹp, op facebook.", "sˈɛ ɗˈɛ6p, ˈoɜp fˈeɪsbʊk."
    assert list(bc.word_table([line], Counter({"xe": 2, "đẹp": 1}))) == ["xe", "đẹp"]


def test_contrasts_are_sentences_with_two_or_three_similar_words():
    tones = {"ma": "ngang", "má": "sac", "mà": "huyen", "mả": "hoi", "mã": "nga", "mạ": "nang"}
    table = {w: ("m", "", "aː", "", f"<{t}>") for w, t in tones.items()}
    for word, coda, tone in (("mát", "-t", "sac"), ("mạt", "-t", "nang"), ("mác", "-c", "sac")):
        table[word] = ("m", "", "aː", coda, f"<{tone}_nhap>")
    table["bà"] = ("b", "", "aː", "", "<huyen>")
    lines = bc.contrast_sentences(table, random.Random(0))
    used = [[w for w in re.findall(r"\w+", x) if w in table] for x in lines]
    assert len(lines) == 3  # two for the tones, one for the final consonants
    assert sorted(used[0] + used[1]) == sorted(tones)
    assert sorted(used[2]) == ["mác", "mát", "mạt"]
    assert all(re.search(r"\w[.?!]$", x) for x in lines)


def test_phrase_lists_use_every_phrase():
    phrases = [f"từ {c}" for c in "abcdefgh"]
    lines = bc.lists_of_four(phrases, 6, random.Random(0))
    assert len(lines) == 6
    assert all(re.fullmatch(r"Từ \w(, từ \w){3}\.", x) for x in lines)
    assert set(Counter(re.findall(r"ừ (\w)", " ".join(lines))).values()) == {3}


def test_order_is_balanced_for_every_prefix_and_voice():
    rng = random.Random(0)
    lines = _pool(rng, 4000)
    for x in rng.sample(lines, 200):
        x.source = "coverage"
    ordered = bc.balanced_order(lines, rng, 4)
    assert Counter(map(id, ordered)) == Counter(map(id, lines))

    def mix(part):
        n = len(part)
        return [sum(x.source == s for x in part) / n for s in ("tatoeba", "coverage")] + [
            sum(x.n_syll <= 10 for x in part) / n]

    whole = mix(ordered)
    voices = [ordered[k::4] for k in range(4)]
    for part in (ordered[:1000], ordered[:2000], *voices, voices[1][:250]):
        assert mix(part) == pytest.approx(whole, abs=0.02)


def test_every_voice_gets_its_share_of_a_rare_syllable():
    rare = ("x", "w", "i", "-w", "<nang>")
    for n in (2000, 2001, 2003):  # any remainder
        lines = [_line([("b", "", "aː", "", "<ngang>")] * 26) for _ in range(n)]
        for x in random.Random(1).sample(lines, 8):
            x.syllables[3] = rare
        ordered = bc.balanced_order(lines, random.Random(0), 4)
        assert Counter(map(id, ordered)) == Counter(map(id, lines))
        assert [sum(rare in x.syllables for x in ordered[k::4]) for k in range(4)] == [2, 2, 2, 2]


def test_near_duplicates_of_the_test_set_leave_the_pool():
    pytest.importorskip("rapidfuzz")
    held_out = [_line([])]
    held_out[0].norm = "hôm nay trời đẹp quá, mình đi chơi nhé."
    pool = [_line([]) for _ in range(3)]
    pool[0].norm = "hôm nay trời đẹp quá, mình đi bơi nhé."
    pool[1].norm = "hôm nay trời đẹp quá mình đi chơi nhé!"
    pool[2].norm = "con mèo đang ngủ trên mái nhà."
    assert bc.without_near_duplicates(pool, held_out) == [pool[2]]


def test_held_out_sentences():
    splits = bc.read_held_out()
    rows = splits["val"] + splits["test"]
    sources = {k: Counter(row[0] for row in v) for k, v in splits.items()}
    assert sources == {"val": {"tatoeba": 12, "wikipedia": 12},
                       "test": {"tatoeba": 25, "wikipedia": 25, "practical": 10}}
    assert len({row[2] for row in rows}) == len(rows)
    for source, _, text, spoken in rows:
        assert not re.search(r"\d", spoken), spoken
        assert source == "practical" or (bc.is_prose(text) and text == spoken), text


def test_read_aloud_checks_numbers_and_the_teacher():
    pytest.importorskip("sea_g2p")
    pytest.importorskip("vieneu_utils")
    norm, ipa, reason = bc.read_aloud(("Họp lúc 7h30 nhé.", "Họp lúc bảy giờ ba mươi phút nhé."))
    assert (norm, reason) == ("họp lúc bảy giờ ba mươi phút nhé.", "") and ipa.endswith("ɲˈɛɜ.")
    assert bc.read_aloud(("Họp lúc 7h30 nhé.", "Họp lúc tám giờ nhé."))[2] == "number misread"
    # The teacher reads "do" as English before a foreign name, the frontend does not.
    film = "Phim do Charlie đạo diễn."
    assert bc.read_aloud((film, film))[2] == "teacher sees other phonemes"


def test_held_out_sentences_are_read_as_written_down():
    pytest.importorskip("sea_g2p")
    pytest.importorskip("vieneu_utils")
    for rows in bc.read_held_out().values():
        for row in rows:
            assert bc.read_aloud(row[2:])[2] == "", row[2]


def test_conversation_replies_are_read_by_every_voice():
    from data.vi.build_corpus import CONVERSATION, conversation_rows

    rows = conversation_rows(4)
    texts = [t for t in CONVERSATION.read_text(encoding="utf-8").split("\n") if t]
    assert [r["text"] for r in rows[::4]] == texts
    assert len({r["id"] for r in rows}) == len(rows) == 4 * len(texts)
    assert all(r["split"] == "train" and r["n_syll"] >= 1 for r in rows)
