"""ViVút Pro speaks a text while it is being written, here with a toy that looks ahead as far as the real one needs."""
from __future__ import annotations

import json
import queue
import random
import re

import numpy as np
import pytest

pytest.importorskip("sea_g2p")

from vivut.engine import breath, style  # noqa: E402
from vivut.engine import reader as reader_module  # noqa: E402
from vivut.engine.live import plain  # noqa: E402
from vivut.engine.live_reader import LEAD, NEXT_PARAGRAPH, NEXT_SENTENCE, USUAL, LiveReader  # noqa: E402
from vivut.engine.reader import BOUNDARY, LEAST_PAUSE, VOICED, Alphabet, Wish  # noqa: E402
from vivut.engine.style import FRAME_RATE, Style, VoiceFiles  # noqa: E402
from vivut.text.bilingual import split_mixed  # noqa: E402
from vivut.text.textnorm_vi import VI_TOKEN_IDS, build_vi_vocab  # noqa: E402

VOCAB = build_vi_vocab(dict(zip(
    " ;:,.!?—…ˈˌAIOTWYabcdefhijklmnopstuvwxyzæðŋɑɔəɛɜɡɣɪɲɹʃʊʌʒʤʧθᵊ", (i for i in range(1, 178) if i not in VI_TOKEN_IDS.values()))))
ANSWER = (
    "Chào bạn. Giá vàng hôm nay là 85,5 triệu đồng một lượng, tăng 2% so với ngày 25/12! Ở TP. HCM thì "
    "mình chưa rõ (nghe nói cũng vậy).\n\n- **Vàng nhẫn**: 84 triệu\n- Vàng miếng: 1/2 lượng cũng bán 😊\n\n"
    "Bạn muốn mình xem thêm gì không?"
)
MIXED = (
    "Chiều nay team mình có meeting về deadline của project mới, see you there nhé. Khách nói: I need 2 tickets for 8 pm, please. "
    "Could I have the bill, please? Do anh ấy bận nên just do it đi!"
)
LONG = (
    "Khi trời vừa hửng sáng, những người dân trong làng đã thức dậy, chuẩn bị đồ ăn cho gia đình rồi cùng nhau ra đồng gặt lúa vì "
    "năm nay thời tiết thuận lợi nên ai cũng mong có một vụ mùa bội thu, đủ để trả hết nợ, sửa lại mái nhà đã cũ, và cho các con "
    "được tiếp tục đi học ở trường trên huyện"
)
ACTED = (
    "[vui] Chào bạn! [cười] Lâu quá rồi mình mới gặp nhau, bạn khoẻ không? [bình thường] Mình thì vẫn vậy thôi. [thở dài] Dạo này nhiều "
    "việc quá, nên chưa đi đâu được. Thôi nhé [buồn] mình phải về đây.\n\n[buồn][thở dài] Hẹn gặp [vui] lại vào tuần sau nhé."
)
INSIDE = "Dạo này [cười] nhiều việc quá [nghỉ 1s] nên mình chưa đi đâu [thở dài] được, [cười] bạn ạ."
RATE = 160  # two samples per frame
LAUGH, SIGH, BREATH = (np.full(n, x, np.float32) for n, x in ((40, 0.9), (60, 0.95), (50, 0.99)))  # speech is below 0.6


class ToyDrawer:
    """Draws from a row and from all that was drawn before."""

    def __init__(self, toy: Toy, room: int):
        self.toy, self.room, self.state, self.next = toy, room, 0, 0

    def draw(self, at, rows, kinds, noise):
        assert at == self.next < self.room
        self.next += 1
        self.state = hash((self.state, int(rows[0]), float(noise[0, 0])))
        luck, kind = self.state % 1000 / 1000, kinds[0]
        length = (0 if luck < 0.7 else 5 + self.state % 20) if kind == BOUNDARY else 1 + self.state % 6
        points = np.array([self.state % 77 / 9 - 4 + j / 8 for j in range(min(length, 6))] if kind == VOICED else [], np.float32)
        self.toy.drawn.append((at, length))
        return length, points

    def quiet(self, at, rows, kinds, noise, share):
        length, none = self.draw(at, rows[:1], kinds[:1], noise[:1])
        return [(length if noise[0, 1] < share else 0, none)]

    def pause(self, at, rows, kinds, noise):
        return max(self.draw(at, rows, kinds, noise)[0], LEAST_PAUSE)


class Toy:
    """In the place of the three networks. The row of a unit depends on its word, on the ``USUAL`` words after it and on
    the end of the sentence, if that is among them. The sound of a frame depends on all before it, on the pitch of the 17 frames after
    it, and on the 8 tokens after these."""

    sample_rate, voice_dim, english, reach, noise = RATE, 4, 179, (17, 8), 4

    def __init__(self, vocab_path):
        self.vocab_path, self.alphabet = vocab_path, Alphabet(VOCAB, [VOCAB[t] for t in ("t̪", "t", "k", "-t", "-k", "s")])
        vector = np.zeros((1, 4), np.float32)
        takes = {"cuoi": [LAUGH], "tho_dai": [SIGH], "hit_tho": [BREATH]}
        self.voices = {"lan": VoiceFiles("lan", vector, {"vui": vector, "buon": vector}, vector, {}, takes)}
        self.drawn, self.asked = [], []

    def wish(self, voice, pace, liveliness, pitch, mood, strength):
        return Wish((pace, liveliness, len(mood) * strength), higher=pitch, colour=np.full((1, 6), len(mood) * strength, np.float32))

    def silence(self):
        return {"past": 0}

    def encode(self, units, words, voice, knobs):
        self.asked.append((len(units.tok), list(words), tuple(knobs)))
        word, rows, closed = units.word.tolist(), [], units.word[-1] < 0
        word = [w if w >= 0 or i == 0 else max(word) + 1 for i, w in enumerate(word)]
        seen = list(zip(units.tok.tolist(), units.tone.tolist(), units.role.tolist(), word, units.kind.tolist()))
        for w in word:
            far = w + USUAL
            rows.append(hash((*knobs, *(u for u in seen if w <= u[3] <= far and (u[3] < far or u[4] != BOUNDARY))))
                        + (closed and max(word) <= far))
        return np.array(rows), None

    def drawer(self, no_pause, room):
        return ToyDrawer(self, room)

    def sound(self, chunk, states, voice, colour):
        frames = [q for q, n in enumerate(chunk.lengths) for _ in range(n)][: len(chunk.pitch)]
        pitch, past, out = [hash(row.tobytes()) for row in chunk.pitch], states["past"], []
        for f in range(sum(chunk.lengths[: chunk.spoken])):
            last = frames[min(f + 17, len(frames) - 1)]
            after = tuple(chunk.tokens[last + 1 : last + 9])
            past = hash((past, chunk.tokens[frames[f]], float(colour[0, 0])))
            value = 0.1 + hash((past, *pitch[f : f + 18], after)) % 1000 / 2000
            out += [value, value / 2]
        return np.array(out, np.float32), {"past": past}


class Pieces:
    """A queue whose texts come at given times, on the clock of a listener."""

    def __init__(self, *texts):
        self.texts, self.now, self.end, self.waits, self.first = list(texts), 0.0, 0.0, [], None

    def empty(self):
        return not self.texts or self.texts[0][0] > self.now

    def get(self, timeout=None):
        if self.empty():
            if timeout is not None and self.texts[0][0] > self.now + timeout:
                self.now += timeout + 1e-6
                raise queue.Empty
            self.now = self.texts[0][0]
        return self.texts.pop(0)[1]

    def listen(self, live):
        """The audio of ``follow``. Where it came too late: ``waits``, in (samples, seconds)."""
        def played():
            return live.made - int(max(self.end - self.now, 0) * RATE)

        out = []
        for audio in live.follow(self, played, lambda: self.now):
            self.first = self.now if self.first is None else self.first
            if out and self.now > self.end + 1e-3:
                self.waits.append((sum(map(len, out)), self.now - self.end))
            self.end = max(self.end, self.now) + len(audio) / RATE
            out.append(audio)
        return np.concatenate(out)


class Heard(LiveReader):
    """Writes down the tokens that the voice says, and how long they are."""

    def __init__(self, *args, **options):
        super().__init__(*args, **options)
        self.said: list[tuple[int, int]] = []

    def _give(self, reading, chunk, audio):
        self.said += zip(chunk.tokens[: chunk.spoken], chunk.lengths[: chunk.spoken])
        return super()._give(reading, chunk, audio)

    def spoken(self):
        """The words, as tokens."""
        out = [[]]
        for token, _ in self.said:
            out.append([]) if token in self.backend.alphabet.between else out[-1].append(token)
        return [w for w in out if w]


@pytest.fixture()
def toy(tmp_path):
    (tmp_path / "vocab.json").write_text(json.dumps(VOCAB), encoding="utf-8")
    return Toy(tmp_path / "vocab.json")


def speech(toy, **options):
    return Heard(toy, "lan", **{"seed": 3, **options})


def whole(toy, text, **options):
    live = speech(toy, whole=True, **options)
    return live, np.concatenate([*live.finish(text), np.zeros(0, np.float32)])


def without_marks(text):
    """What is read of a text with tags."""
    return " ".join(re.sub(r"\[[^\]]*\]", " ", plain(text)).split())


@pytest.mark.parametrize("size", [1, 5, 30, 1000])
@pytest.mark.parametrize("text", [ANSWER, MIXED, LONG + ".", LONG + ", " + LONG.lower() + ".", "Vâng", "😊", "", ACTED], ids=range(8))
def test_the_sound_is_that_of_the_whole_text(toy, text, size):
    """Bit for bit: no unit is read before the two words after it are known, and no sound is given away that could still change.
    (Before a laugh in the middle of a sentence, the voice does not wait for these two words.)"""
    live = speech(toy)
    chunks = [a for i in range(0, len(text), size) for a in live.feed(text[i : i + size])]
    early = sum(map(len, chunks))
    chunks += live.finish()
    expected, sound = whole(toy, text)
    if not plain(text):
        assert not chunks and not len(sound)
        return
    np.testing.assert_array_equal(np.concatenate(chunks), sound)
    assert live.said == expected.said and live.made == len(sound) and live.heard(live.made).split() == without_marks(text).split()
    assert early > 0.7 * len(sound) or len(text) < 100
    assert live.words == expected.words and " ".join(w.text for w in live.words).split() == without_marks(text).split()


def test_it_starts_after_five_words(toy):
    live, words = speech(toy), "Mình nghĩ là bạn nên nghỉ ngơi một chút rồi hãy làm tiếp".split()
    n = next(n for n, word in enumerate(words, 1) if list(live.feed(f"{word} ")))
    assert n <= 6


def test_sentences_begin_afresh_and_have_silence_between_them(toy):
    text = "Trời đã tối. Mẹ hỏi: are you home?\n\nSáng hôm sau, trời mưa."
    live, sound = whole(toy, text)
    pieces = [whole(toy, s)[0].said for s in ("Trời đã tối.",)]
    assert live.said[: len(pieces[0])] == pieces[0]
    ends = [i for i, (token, _) in enumerate(live.said) if token == 0]
    assert len(ends) == 6  # three sentences, each with a beginning and an end
    frames = sum(n for _, n in live.said)
    assert len(sound) == 2 * frames + round(NEXT_SENTENCE * RATE) + round(NEXT_PARAGRAPH * RATE)
    slow, _ = whole(toy, text, speed=0.5)
    assert sum(n for _, n in slow.said) > 1.6 * frames


def test_a_long_sentence_is_read_in_parts(toy, monkeypatch):
    monkeypatch.setattr(reader_module, "LONGEST", 60)
    text = LONG + "."
    expected, sound = whole(toy, text)
    units = [n for n, _, _ in toy.asked]
    assert len(units) > 3 and max(units) <= 62
    toy.asked.clear()
    live = speech(toy)
    chunks = [a for word in text.split(" ") for a in live.feed(f"{word} ")] + list(live.finish())
    assert max(n for n, _, _ in toy.asked) <= 62 and live.spoken() == expected.spoken()
    assert live.heard(live.made) == text and abs(sum(map(len, chunks)) - len(sound)) < 0.2 * len(sound)


def test_it_goes_on_after_an_interrupted_generator(toy):
    live, chunks = speech(toy), []
    for _ in range(300):  # one chunk at a time, as if the caller did something else in between
        chunk = next(live.feed(ANSWER if not chunks else ""), None)
        if chunk is None:
            break
        chunks.append(chunk)
    chunks += live.finish()
    np.testing.assert_array_equal(np.concatenate(chunks), whole(toy, ANSWER)[1])


def test_the_text_that_has_been_heard(toy):
    live, _ = whole(toy, ANSWER)
    texts = [live.heard(n) for n in (*range(0, live.made, 25), live.made)]
    assert texts[0] == "" and texts[-1] == plain(ANSWER) and all(b.startswith(a) for a, b in zip(texts, texts[1:]))


# Slow text


def test_the_voice_stays_silent_where_it_pauses_already(toy, monkeypatch):
    """After the comma, although two more words are there."""
    draw = ToyDrawer.draw

    def pausing(self, at, rows, kinds, noise):
        length, points = draw(self, at, rows, kinds, noise)
        return 20 if kinds[0] == BOUNDARY else length, points

    monkeypatch.setattr(ToyDrawer, "draw", pausing)
    live = speech(toy)
    assert [*live.feed("Chào bạn, hôm nay mình"), *live.pause()] and live.heard(live.made) == "Chào bạn,"
    assert [*live.feed(" đi chơi."), *live.finish()] and live.spoken() == whole(toy, "Chào bạn, hôm nay mình đi chơi.")[0].spoken()


def test_a_pause_ends_a_phrase_and_the_voice_goes_on(toy):
    for text, end in [
        ("Chào bạn nhé hôm nay mình", "Chào bạn nhé hôm nay"), ("Hôm nay trời đẹp quá. Mai", "Hôm nay trời đẹp quá."),
        ("Hôm nay trời đẹp quá 25", "Hôm nay trời đẹp quá"), ("Hôm nay ", ""),  # too short for a phrase
    ]:
        live = speech(toy)
        assert bool([*live.feed(text), *live.pause()]) == bool(end) and live.heard(live.made) == end
        assert not list(live.pause())  # there is nothing left to say
        if end:
            token, frames = next(s for s in reversed(live.said) if s[0])
            assert token in toy.alphabet.marks and (frames >= LEAST_PAUSE or end[-1] == ".")  # a comma where there was none
        rest = " nhé mọi người ơi, vui lắm."
        assert [*live.feed(rest), *live.finish()] and live.heard(live.made) == plain(text + rest)
        assert live.spoken() == whole(toy, text + rest)[0].spoken()


@pytest.mark.parametrize("text", [ANSWER, MIXED, LONG + ".", ACTED, INSIDE], ids=range(5))
def test_nothing_is_lost_or_said_twice_after_pauses(toy, text):
    live, sound = speech(toy), []
    for word in text.split(" "):
        sound += [*live.feed(f"{word} "), *live.pause()]
    sound = np.concatenate([*sound, *live.finish()])
    assert live.spoken() == whole(toy, text)[0].spoken() and live.heard(live.made).split() == without_marks(text).split()
    assert [count(sound, take) for take in (LAUGH, SIGH)] == [text.count("[cười]"), text.count("[thở dài]")]


def test_nothing_is_lost_however_the_text_comes(toy):
    """Words that come early, late or in one go, with silences of the language model in between."""
    r = random.Random(7)
    for _ in range(30):
        text, at, times = r.choice([ANSWER, MIXED, LONG + ". " + MIXED, ANSWER + " " + MIXED, ACTED, INSIDE]), 0.0, []
        for word in text.split(" "):
            at += r.choice([0.0, 0.01, 0.05, 0.05, 0.3, 0.3, 1.0 if r.random() < 0.2 else 0.05])
            times.append((at, f"{word} "))
        live, pieces = speech(toy, seed=r.randrange(100)), Pieces(*times, (at, None))
        sound = pieces.listen(live)
        assert live.spoken() == whole(toy, text)[0].spoken(), text
        assert live.heard(live.made).split() == without_marks(text).split()
        assert [count(sound, take) for take in (LAUGH, SIGH)] == [text.count("[cười]"), text.count("[thở dài]")]


def test_fast_text_is_followed_without_a_pause(toy):
    live, pieces = speech(toy), Pieces(*((0.01 * i, w + " ") for i, w in enumerate(ANSWER.split(" "))), (0.5, None))
    pieces.listen(live)
    assert not pieces.waits and live.spoken() == whole(toy, ANSWER)[0].spoken()


def test_what_is_there_is_said_while_the_text_is_silent(toy):
    """A language model that asks a tool writes nothing for seconds."""
    for text, first in (("Ok. ", 0.5), ("Đang gọi API... ", 0.5), ("Kết quả là 5. ", 0.5), ("Đang gọi API", 1.5), ("Năm 2024.", 5.1)):
        pieces, live = Pieces((0, text), (9, " Rồi, xong rồi nhé."), (9, None)), speech(toy)
        pieces.listen(live)
        assert pieces.first < first and live.spoken() == whole(toy, text)[0].spoken() + whole(toy, "Rồi, xong rồi nhé.")[0].spoken()


def test_when_there_is_plenty_to_hear_the_reader_waits_for_more_words(toy):
    """And it does not look at the sentence again for every word."""
    text = LONG + "."
    slow, fast = (Pieces(*((step * i, w + " ") for i, w in enumerate(text.split(" "))), (99, None)) for step in (0.3, 0.02))
    counts = []
    for pieces in (slow, fast):
        toy.asked.clear()
        pieces.listen(speech(toy))
        counts.append(len(toy.asked))
    assert counts[1] < 0.7 * counts[0]


# Pauses, sounds and moods that the text asks for


def places(sound, take):
    """The samples with which a recording begins. No speech is as loud, and nothing makes it louder."""
    same = np.isclose(sound, take[0])
    return [i for i in np.flatnonzero(np.diff(same.astype(int), prepend=0) == 1) if same[i : i + len(take)].sum() == len(take)]


def count(sound, take):
    return len(places(sound, take))


def silence_around(sound, at, take):
    """Seconds without any sound before and after a recording."""
    quiet = np.append(np.insert(sound == 0, 0, False), False)
    before = next(n for n in range(at + 1) if not quiet[at - n])
    after = next(n for n in range(len(sound)) if not quiet[at + 1 + len(take) + n])
    return before / RATE, after / RATE


@pytest.mark.parametrize("size", [1, 7, 1000])
def test_a_pause_is_as_long_as_it_says(toy, size):
    text = "Hít vào thật sâu [nghỉ 2s] rồi thở ra. [nghỉ 1s] Nhanh nào [nghỉ 100ms] các bạn ơi.\n\n[nghỉ 3s] Xong."
    live = speech(toy)
    chunks = [a for i in range(0, len(text), size) for a in live.feed(text[i : i + size])] + list(live.finish())
    words = {w.text: w for w in live.words}
    gaps = [words["rồi"].start - words["sâu"].end, words["Nhanh"].start - words["ra."].end, words["các"].start - words["nào"].end,
            words["Xong."].start - words["ơi."].end]
    np.testing.assert_allclose(gaps, [2, 1, 0.1, 3], atol=0.09)  # the toy begins a sentence with 1 to 6 frames of silence
    assert sum(map(len, chunks)) == live.made and live.heard(live.made, tags=True).count("[nghỉ") == 4
    assert live.spoken() == whole(toy, text)[0].spoken()
    for text in ("[nghỉ 2s] Chào bạn.", "[nghỉ 1s][nghỉ 1s] Chào bạn."):
        silence = np.flatnonzero(whole(toy, text)[1])[0] / RATE
        assert silence == pytest.approx(2 - LEAD, abs=0.01)  # and the sentence begins with LEAD


def test_sounds_have_silence_around_them(toy):
    """As in style.py, together with what the voice is silent by itself: before a laugh 0.25 seconds, after it 0.2."""
    def own(live, sound, at):
        """What the voice is silent by itself before a sample. The toy hums there."""
        seconds, end = 0.0, (at - round(silence_around(sound, at, LAUGH)[0] * RATE)) / RATE
        said = live.said[: next(n for n in range(1, len(live.said) + 1) if sum(f for _, f in live.said[:n]) >= end * FRAME_RATE - 0.5)]
        while said and said[-1][0] in toy.alphabet.between:
            seconds += said.pop()[1] / FRAME_RATE
        return seconds

    for text, ends, lead in (("Vui quá. [cười] Đi thôi.", 4, LEAD), ("Vui quá [cười] đi thôi.", 2, 0)):  # in the second one the sentence goes on
        live, sound = whole(toy, text)
        (at,) = places(sound, LAUGH)
        before, after = silence_around(sound, at, LAUGH)
        silent = own(live, sound, at)
        assert before + silent == pytest.approx(max(0.25, silent), abs=0.01) and after == pytest.approx(0.2 - lead, abs=0.01)
        assert [t for t, _ in live.said].count(0) == ends and (silent >= LEAST_PAUSE / FRAME_RATE or lead)
    _, sound = whole(toy, "[cười][thở dài][nghỉ 1s] Chào.")
    (laugh,), (sigh,) = places(sound, LAUGH), places(sound, SIGH)
    assert laugh == 0 and sigh - len(LAUGH) == round(0.35 * RATE)
    np.testing.assert_allclose(silence_around(sound, sigh, SIGH)[1], 1 - LEAD, atol=0.01)


def test_the_voice_waits_until_it_has_breathed_in(toy, monkeypatch):
    """Only between sentences, not after a sound, and the words stay as they are."""
    text = "Trời đẹp quá nên mình muốn đi chơi. Bạn có đi không? [cười] Đi thôi nào.\n\nXong rồi nhé."
    monkeypatch.setattr(style, "breathe", lambda voice, pause, *_: breath.Breath(0, 0.03, 1.0) if pause > 0.2 else None)
    (usual, a), (live, b) = (whole(toy, text, style=Style(breaths=breaths)) for breaths in (False, True))
    assert live.said == usual.said and count(b, BREATH) == 2 and count(b, LAUGH) == 1
    first, second = places(b, BREATH)
    after = [w.start for w in live.words if w.text in ("Bạn", "Xong")]
    assert [t - (at + len(BREATH)) / RATE for t, at in zip(after, (first, second))] == pytest.approx([0, 0], abs=0.08)  # the sentence begins
    # The first pause was too short for it. The second one, between two paragraphs, was long enough.
    assert len(b) - len(a) == len(BREATH) - round(NEXT_SENTENCE * RATE)
    assert not count(whole(toy, text, style=Style(breaths=True, sounds=False))[1], LAUGH)
    chunks = speech(toy, style=Style(breaths=True))
    np.testing.assert_array_equal(np.concatenate([a for w in text.split(" ") for a in chunks.feed(f"{w} ")] + list(chunks.finish())), b)


def test_sounds_can_be_turned_off(toy):
    _, sound = whole(toy, "Vui quá. [cười] Đi thôi.", style=Style(sounds=False))
    np.testing.assert_array_equal(sound, whole(toy, "Vui quá. [lạ] Đi thôi.")[1])


def test_without_tags_a_text_is_read_as_it_is(toy):
    text = "[vui] Trời  đẹp\n   quá [cười].\r\n\n[GẤP] Một dòng khá dài bị cắt ở giữa vì nó đến từ một\nbức thư.\u2028Xong \ue005 rồi."
    live, _ = whole(toy, text, tagged=False)
    parts = [part.text for part in live._parts(live._marked())]
    assert parts == ["[vui] Trời  đẹp", "quá [cười].", "[GẤP] Một dòng khá dài bị cắt ở giữa vì nó đến từ một bức thư.", "Xong  rồi."]
    assert live._split("\n".join(parts)) == split_mixed(text.replace("\ue005", "")) and live.heard(live.made).split() == " ".join(parts).split()
    assert {knobs[2] for _, _, knobs in toy.asked} == {0} and not count(np.concatenate([np.zeros(1), whole(toy, text, tagged=False)[1]]), LAUGH)


def test_a_mood_is_for_sentences(toy):
    """It reaches the reader, the pitch and the sound. A tag after the first few words is for the next sentence."""
    def moods(text, **how):
        toy.asked.clear()
        whole(toy, text, **how)
        return [knobs[2] for _, _, knobs in toy.asked]

    assert moods("[vui] Trời đẹp quá. Mình đi thôi. [bình thường] Nghỉ một chút nhé.\n\nXong rồi.") == [3, 3, 0, 0]
    assert moods("Đi thôi [buồn] nào bạn. Rồi hôm nay mình về nhà [vui] sớm nhé. Tạm biệt bạn.") == [4, 4, 3]
    assert moods("Mình đi thôi. [vui] Trời đẹp quá.\n\nXong rồi.", style=Style("buon", 0.5)) == [2, 1.5, 2]
    assert moods("[vui] Trời đẹp quá.", style=Style("buon", 0)) == [0]
    usual, happy = whole(toy, "Đi chơi nhé."), whole(toy, "[vui] Đi chơi nhé.")
    assert usual[0].said != happy[0].said and not np.array_equal(usual[1], happy[1])


@pytest.mark.parametrize("seed", range(6))
def test_a_mood_that_comes_late_changes_the_voice_only_in_silence(toy, seed):
    """A tag after three words is for a sentence that the voice may have begun."""
    text = "Mình đi nhanh [vui] ra ngoài chơi đi, trời đẹp lắm."

    def read(pause):
        toy.asked.clear()
        live = speech(toy, seed=seed)
        sound = [*live.feed(text[:14]), *(live.pause() if pause else ())]
        begun = live.made > 0
        sound += live.finish(text[14:])
        assert live.heard(live.made) == without_marks(text)
        return begun, [knobs[2] for _, _, knobs in toy.asked], np.concatenate(sound)

    begun, asked, sound = read(pause=False)
    assert asked == ([0, 0] if begun else [0, 3])
    if not begun:  # nobody has heard what it had read, so it is as if the tag had been there
        np.testing.assert_array_equal(sound, whole(toy, text, seed=seed)[1])
    begun, asked, _ = read(pause=True)
    assert begun and asked[0] == 0 and asked[-1] == 3


def test_pauses_without_a_mark_can_be_turned_off(toy):
    def stops(**how):
        live, _ = whole(toy, LONG.replace(",", "") + ".", **how)
        return sum(n > 1 for t, n in live.said if t in (VOCAB[" "], VOCAB[","]))

    usual = stops()
    assert stops(phrasing=0) == 0 < stops(phrasing=0.5) < usual == stops(phrasing=1)


def test_what_the_reader_is_asked_for(toy):
    whole(toy, "Chào team nhé.", pace=1.5, liveliness=0)
    whole(toy, "Chào team nhé.")
    assert [more for _, *more in toy.asked] == [[["chào", "team", "nhé"], (1.5, 0, 0)], [["chào", "team", "nhé"], (0, 0, 0)]]


def test_the_seed_decides_how_a_text_is_read(toy):
    (_, a), (_, b), (_, c) = whole(toy, MIXED), whole(toy, MIXED), whole(toy, MIXED, seed=4)
    np.testing.assert_array_equal(a, b)
    d, e = (whole(toy, MIXED, seed=None)[1] for _ in range(2))
    assert not np.array_equal(a, c) and not np.array_equal(d, e)  # two readings can have the same length
    twice, _ = whole(toy, "Đi chơi nhé bạn ơi.\nĐi chơi nhé bạn ơi.")
    half = len(twice.said) // 2
    assert twice.said[:half] != twice.said[half:] and [t for t, _ in twice.said[:half] if t not in toy.alphabet.between] == [
        t for t, _ in twice.said[half:] if t not in toy.alphabet.between]


def test_the_pitch_is_higher_and_everything_else_as_it_was(toy, monkeypatch):
    seen, sound = [], toy.sound
    monkeypatch.setattr(toy, "sound", lambda chunk, *more: seen.append(chunk) or sound(chunk, *more))
    whole(toy, "Chào bạn nhé."), whole(toy, "Chào bạn nhé.", pitch=3)
    (a, b) = seen
    assert a.tokens == b.tokens and a.lengths == b.lengths
    np.testing.assert_allclose(b.pitch[:, 0] - a.pitch[:, 0], 0.5, atol=1e-5)  # 3 semitones, in sixths
