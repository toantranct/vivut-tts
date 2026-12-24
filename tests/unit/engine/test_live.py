"""Speech for a text that is still being written, with a toy model that looks ahead like the real one."""
from __future__ import annotations

import json
import queue
import time

import numpy as np
import pytest

pytest.importorskip("sea_g2p")

from vivut.engine import live as live_module  # noqa: E402
from vivut.engine import style as style_module  # noqa: E402
from vivut.engine.base import EXACT_STREAM, ChunkedBackend  # noqa: E402
from vivut.engine.breath import Breath  # noqa: E402
from vivut.engine.live import LiveSpeech, certain, plain  # noqa: E402
from vivut.engine.style import Style  # noqa: E402
from vivut.text import phrasing
from vivut.text import split as split_module
from vivut.text.phrasing import LIGHT_COMMA
from vivut.text.split import split_vi_text  # noqa: E402
from vivut.text.textnorm_vi import VI_TOKEN_IDS, build_vi_vocab  # noqa: E402

BASE = dict(
    zip(
        " ;:,.!?—…ˈˌAIOTWYabcdefhijklmnopstuvwxyzæðŋɑɔəɛɜɡɣɪɲɹʃʊʌʒʤʧθᵊ",
        (i for i in range(1, 178) if i not in VI_TOKEN_IDS.values()),
    )
)
VOCAB = build_vi_vocab(BASE)
LIGHT = {**VOCAB, LIGHT_COMMA: 104}  # of a model that knows commas without silence
MARKS = {LIGHT[c] for c in " ;:,.!?—…" + LIGHT_COMMA}
ANSWER = (
    "Chào bạn. Giá vàng hôm nay là 85,5 triệu đồng một lượng, tăng 2% so với ngày 25/12! Ở TP. HCM thì "
    "mình chưa rõ (nghe nói cũng vậy).\n\n- **Vàng nhẫn**: 84 triệu\n- Vàng miếng: 1/2 lượng cũng bán 😊\n\n"
    "Bạn muốn mình xem thêm gì không?"
)
LONG = (
    "Khi trời vừa hửng sáng, những người dân trong làng đã thức dậy, chuẩn bị đồ ăn cho gia đình rồi "
    "cùng nhau ra đồng gặt lúa vì năm nay thời tiết thuận lợi nên ai cũng mong có một vụ mùa bội thu, "
    "đủ để trả hết nợ, sửa lại mái nhà đã cũ, và cho các con được tiếp tục đi học ở trường trên huyện."
)


class ToyBackend(ChunkedBackend):
    """A token lasts 1 to 6 frames, which depends on the 8 tokens after it, and the sound of a
    frame depends on the 17 frames after it, on all tokens before and on the last frame. All of it
    depends on the voice."""

    sample_rate = 160  # two samples per frame
    voice_dim = 4

    def __init__(self, vocab_path):
        self.vocab_path = vocab_path

    def synthesize(self, text, voice, *, speed=1.0, vector=0.0, **kwargs):
        chunks = self._run_vi_text(text, np.full((1, 4), vector), speed, EXACT_STREAM, voice)
        return np.concatenate(list(chunks))

    def _voice_input(self, vector, speed):
        return tuple(vector[0].tolist())

    def _init_states(self):
        return {"past": 0, "phase_state": 0.0}

    def _step(self, window, commit, voice, states):
        code = [hash((voice, *window[i : i + 9])) for i in range(len(window))]
        frames = [(c, j) for c in code for j in range(1 + c % 6)]
        past, last, sound, n = states["past"], states["phase_state"], [], 0
        for i, token in enumerate(window[:commit]):
            past = hash((past, token))
            for _ in range(1 + code[i] % 6):
                value = 0.1 + hash((past, *frames[n : n + 18])) % 1000 / 2000
                sound += [value, last]
                last, n = value, n + 1
        return np.array(sound, np.float32), {"past": past, "phase_state": last}


class Pieces:
    """A queue.Queue whose texts come at given times, on the clock of a listener."""

    def __init__(self, *texts):
        self.texts, self.now, self.end = list(texts), 0.0, 0.0
        self.waits = []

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
            return live.made - int(max(self.end - self.now, 0) * 160)

        out = []
        for audio in live.follow(self, played, lambda: self.now):
            if out and self.now > self.end:
                self.waits.append((sum(map(len, out)), self.now - self.end))
            self.end = max(self.end, self.now) + len(audio) / 160
            out.append(audio)
        return np.concatenate(out)


@pytest.fixture(params=[VOCAB, LIGHT], ids=["", "light"])
def backend(tmp_path, request, monkeypatch):
    monkeypatch.setattr(phrasing, "READ_ON", frozenset({"vf_a"}))
    (tmp_path / "vocab.json").write_text(json.dumps(request.param), encoding="utf-8")
    np.zeros(4, np.float32).tofile(tmp_path / "vf_a.bin")
    return ToyBackend(tmp_path / "vocab.json")


def speech(backend, **options):
    return LiveSpeech(backend, "vf_a", voice_path=backend.vocab_path.with_name("vf_a.bin"), **options)


def words(backend, text):
    """The words that are read for a text, as token ids."""
    out = [[]]
    for part in split_vi_text(text, backend.vocab_path, "vf_a"):
        for i in part.ids[part.start : part.stop]:
            out.append([]) if i in MARKS or i == 0 else out[-1].append(i)
    return [w for w in out if w]


# Text


@pytest.mark.parametrize(("text", "expected"), [
    ("**Phở** là _món_ `ngon` ~~lắm~~ nha~ 😊!", "Phở là món ngon lắm nha!"),
    ("Xem [trang này](https://a.vn/b_c) hoặc https://b.vn/x.", "Xem trang này hoặc."),
    ("## Món\n1. Một\n2) Hai\n- [ ] ba\n1️⃣ Bốn", "Món\n\nMột\n\nHai\n\nba\n\nBốn"),
    ("Thử:\n```python\nprint(1)\n```\nXong", "Thử:\n\nXong"),
    ("Thử:\n```python\nprint(", "Thử:\n\n"),
    ("| A | B |\n|---|---|\n| 1 | 2 |", ", A, B,\n\n, 1, 2,"),
    ("5 * 3 và 5*3, khoảng ~5 kg", "5 x 3 và 5 x 3, khoảng ~5 kg"),
    ("Một câu dài hơn bốn mươi chữ cái bị ngắt ở\ngiữa dòng.\nCâu nữa",
     "Một câu dài hơn bốn mươi chữ cái bị ngắt ở giữa dòng.\n\nCâu nữa"),
    ("a\u0300 \u200bừ", "à ừ"),
    ("[vui] **Chào** bạn![cười] Khoẻ[1] không [lạ]?\n- [buồn] Ừ [vu", "Chào bạn! Khoẻ không?\n\nỪ "),
])
def test_plain_text(text, expected):
    assert plain(text) == expected


@pytest.mark.parametrize(("text", "sure"), [
    ("Chào bạn", "Chào"),  # "bạn" may go on
    ("Chào bạn, ", "Chào bạn"),
    ("Giá là 25.000 đồng ", "Giá là"),
    ("Giá là 25.000 đồng một ", "Giá là 25.000 đồng một"),
    ("Mình ở TP. HCM nhé ", "Mình ở"),
    ("Hãng Apple được ", "Hãng Apple được"),
    ("Hãng Apple hay ", "Hãng"),  # "hay" could be an English word next to another
    ("Do ", ""),
    ("Do bạn ", "Do bạn"),
    ("Tốt. Do ", "Tốt"),
    ('Anh nói "vậy" ', 'Anh nói "vậy'),
    ("5 + 3 = 8", ""),
])
def test_certain_text(text, sure):
    assert text[: certain(text)] == sure


@pytest.mark.parametrize("text", [
    ANSWER, LONG, "Bạn khoẻ không? Mình khoẻ. Ừ. Thế à! Vui quá...", "Từ 8:30 đến 14h30, thứ 2 - 6, gọi 0912 345 678 nhé bạn.",
    "Năm năm trước, GS. Lan (45 tuổi) ở Q. 3 mua 2,95 tỷ đồng cổ phiếu Apple và machine learning.",
])
def test_certain_tokens_begin_the_whole_text(backend, text):
    live = speech(backend)
    live._text = text
    whole = list(live._sentences(final=True))
    parts = split_vi_text(plain(text), backend.vocab_path, "vf_a")
    assert [i for s in whole for i in s.ids] == [i for p in parts for i in p.ids[p.start : p.stop]]
    before = 0
    for n in range(len(text) + 1):
        live._text = text[:n]
        part = list(live._sentences())
        for s, w in zip(part, whole):
            assert s.ids == w.ids[: len(s.ids)] and s.ends == w.ends[: len(s.ends)] and s.pause == w.pause
            assert not s.complete or s.ids == w.ids
        assert len(part) <= len(whole)
        before = max(before, sum(len(s.ends) for s in part))
    assert before > 0.7 * sum(len(s.ends) for s in whole)  # it does not just wait for the end


# Audio


@pytest.mark.parametrize("size", [1, 5, 30, 1000])
@pytest.mark.parametrize("text", [ANSWER, LONG, "Vâng", "😊", ""])
def test_the_audio_is_that_of_the_whole_text(backend, text, size):
    live = speech(backend)
    chunks = [a for i in range(0, len(text), size) for a in live.feed(text[i : i + size])]
    early = sum(map(len, chunks))
    chunks += live.finish()
    if not plain(text):
        assert not chunks
        return
    whole = backend.synthesize(plain(text), "vf_a")
    np.testing.assert_array_equal(np.concatenate(chunks), whole)
    assert live.made == len(whole) and live.heard(live.made) == plain(text)
    assert early > 0.7 * len(whole) or len(text) < 100


def test_it_starts_after_a_few_words(backend):
    live, text = speech(backend), "Mình nghĩ là bạn nên nghỉ ngơi một chút rồi hãy làm tiếp"
    n = next(n for n in range(len(text)) if list(live.feed(text[n])))
    assert len(text[:n].split()) <= 8


def test_a_long_sentence_is_read_in_the_same_parts(backend):
    text = LONG[:-1] + ", " + LONG[0].lower() + LONG[1:]
    assert len(list(split_vi_text(text, backend.vocab_path))) > 2
    live = speech(backend, speed=1.25)
    chunks = [a for word in text.split(" ") for a in live.feed(f"{word} ")] + list(live.finish())
    np.testing.assert_array_equal(np.concatenate(chunks), backend.synthesize(text, "vf_a", speed=1.25))


def test_the_rest_of_a_part_is_not_kept_until_the_sentence_ends(backend):
    """It cannot be extended, even if it is shorter than a chunk should be."""
    for value in range(12):  # each of these voices has durations of its own
        np.full(4, value, np.float32).tofile(backend.vocab_path.with_name("vf_a.bin"))
        live = speech(backend)
        early = sum(len(a) for word in LONG.split(" ") for a in live.feed(f"{word} "))
        assert early > 0.7 * len(backend.synthesize(LONG, "vf_a", vector=value))


def test_it_goes_on_after_an_interrupted_generator(backend):
    live, chunks = speech(backend), []
    for _ in range(100):  # one chunk at a time, as if the caller did something else in between
        chunk = next(live.feed(ANSWER if not chunks else ""), None)
        if chunk is None:
            break
        chunks.append(chunk)
    chunks += live.finish()
    np.testing.assert_array_equal(np.concatenate(chunks), backend.synthesize(plain(ANSWER), "vf_a"))


def test_silence_before_the_first_word_can_be_left_out(backend, monkeypatch):
    step = backend._step

    def quiet_start(window, commit, voice, states):
        audio, new = step(window, commit, voice, states)
        return audio * (states["past"] != 0), new  # silent until something has been spoken

    monkeypatch.setattr(backend, "_step", quiet_start)
    whole = np.concatenate(list(speech(backend).feed(LONG)))
    live = speech(backend, trim=True)
    short = np.concatenate(list(live.feed(LONG)))
    assert short[3] != 0 and not whole[: len(whole) - len(short)].any()  # 20 ms are left, 3 samples
    np.testing.assert_array_equal(short, whole[-len(short) :])
    assert live.made == len(short)


def test_the_text_that_has_been_heard(backend):
    live = speech(backend)
    list(live.feed(ANSWER))
    list(live.finish())
    texts = [live.heard(n) for n in (*range(0, live.made, 25), live.made)]
    assert texts[0] == "" and texts[-1] == plain(ANSWER)
    assert all(b.startswith(a) for a, b in zip(texts, texts[1:]))
    assert len(set(texts)) > 0.7 * len(plain(ANSWER).split())
    middle = texts[len(texts) // 2]
    assert 0.3 < len(middle) / len(texts[-1]) < 0.7


# Slow text


def test_a_pause_is_made_at_the_best_place(backend, monkeypatch):
    monkeypatch.setattr(live_module, "belong_together", lambda *pair: pair == ("đẹp", "đẽ"))
    for text, end in [
        ("Chào bạn, hôm nay mình", "Chào bạn,"),
        ("Hôm nay trời đẹp nên mình", "Hôm nay trời đẹp"),
        ("Hôm nay trời đẹp như mơ", "Hôm nay trời đẹp"),
        ("Hôm nay trời đẹp quá của ai", "Hôm nay trời đẹp quá"),
        ("Hôm nay trời đẹp quá. Mai", "Hôm nay trời đẹp quá."),
        ("Hôm nay trời đẹp quá 25", "Hôm nay trời đẹp quá"),
        ("Mình mở app Zalopay cho bạn xem nha mọi", "Mình mở app Zalopay cho bạn xem nha"),
        ("Hôm nay trời rất đẹp đẽ", "Hôm nay trời"),  # not "rất, đẹp đẽ" and not "đẹp, đẽ"
        ("Hôm nay ", ""),  # too short for a phrase
    ]:
        live = speech(backend)
        assert bool([*live.feed(text), *live.pause()]) == bool(end)
        assert live.heard(live.made) == end
        assert not list(live.pause())  # there is nothing left to say
        rest = " nhé mọi người ơi, vui lắm."
        assert [*live.feed(rest), *live.finish()] and live.heard(live.made) == plain(text + rest)


def test_nothing_is_lost_or_said_twice_after_pauses(backend, monkeypatch):
    live, tokens = speech(backend), []
    out = live._out

    def record(audio, n):
        commit, window = live._last[1]
        tokens.extend(window[:commit])
        return out(audio, n)

    monkeypatch.setattr(live, "_out", record)
    for word in ANSWER.split(" "):
        list(live.feed(f"{word} "))
        list(live.pause())
    list(live.finish())
    spoken = [[]]
    for i in tokens:
        spoken.append([]) if i in MARKS or i == 0 else spoken[-1].append(i)
    assert [w for w in spoken if w] == words(backend, plain(ANSWER))
    assert live.heard(live.made) == plain(ANSWER)


def test_fast_text_is_followed_without_a_pause(backend):
    live = speech(backend)
    pieces = Pieces(*((0.01 * i, w + " ") for i, w in enumerate(ANSWER.split(" "))), (0.5, None))
    np.testing.assert_array_equal(pieces.listen(live), backend.synthesize(plain(ANSWER), "vf_a"))
    assert not pieces.waits


def test_a_short_delay_is_bridged_without_a_pause(backend):
    text = [f"{word} " for word in LONG.split(" ")]
    for late, longer in ((0.3, False), (2.0, True)):
        times = [0.01 * i + (late if i > 8 else 0) for i in range(len(text))]
        pieces = Pieces(*zip(times, text), (times[-1], None))
        audio = pieces.listen(speech(backend))
        assert (len(audio) != len(backend.synthesize(LONG, "vf_a"))) == longer == bool(pieces.waits)


def test_an_empty_text_asks_for_what_is_there(backend):
    pieces = Pieces((0.0, "Dạ, "), (0.1, ""), (3.0, "mình nghe đây, bạn nói đi."), (3.0, None))
    live = speech(backend)
    pieces.listen(live)
    (samples, _), = pieces.waits
    assert live.heard(samples) == "Dạ," and live.heard(live.made) == "Dạ, mình nghe đây, bạn nói đi."


def test_slow_text_gives_pauses_between_phrases(backend):
    live, text = speech(backend), LONG + " " + plain(ANSWER)
    pieces = Pieces(*((0.5 * i, w + " ") for i, w in enumerate(text.split(" "))), (0.5 * len(text.split(" ")), None))
    pieces.listen(live)
    assert live.heard(live.made).split() == text.split()
    ends = [live.heard(n).split()[-1] for n, _ in pieces.waits]
    assert ends and not {"của", "những", "và", "là", "TP."} & set(ends)
    assert max(wait for _, wait in pieces.waits) < 4


def test_a_late_sentence_needs_no_extra_silence(backend):
    first, second = "Hôm nay trời đẹp quá.", " Mai mình đi chơi nhé, vui lắm."
    live = speech(backend)
    prompt = Pieces((0.0, first), (0.01, second), (0.02, None)).listen(live)
    late = Pieces((0.0, first), (30.0, second), (30.1, None))
    audio = late.listen(speech(backend))
    assert len(late.waits) == 1 and len(prompt) - len(audio) == round(0.35 * 160)


def test_a_reading_that_changes_after_all_does_no_harm(backend, monkeypatch):
    """Word by word the rule cannot fail here, so take away the rule."""
    monkeypatch.setattr(live_module, "certain", lambda text: len(text.rstrip()))
    live = speech(backend)
    text = "Giá nhà ở TP. HCM là 2,95 tỷ đồng, tăng 5% từ ngày 25/12 đến nay (theo báo chí) phải không bạn?"
    chunks = [a for word in text.split(" ") for a in live.feed(f"{word} ")] + list(live.finish())
    assert chunks and live.heard(live.made) == text


# Moods and sounds

SOUND = 40  # samples: a quarter of a second


@pytest.fixture()
def lively(backend, monkeypatch):
    """The voice has a mood, two sounds, which are louder than all speech, and a breath, which is not."""
    folder = backend.vocab_path.parent
    np.ones(4, np.float32).tofile(folder / "vf_a-vui.bin")
    np.savez(folder / "sounds.npz", **{
        "vf_a/cuoi_1": np.full(SOUND, 32767, np.int16), "vf_a/ho_1": np.full(SOUND, 32767, np.int16),
        "vf_a/hit_tho_1": np.full(SOUND // 2, 3277, np.int16)})
    monkeypatch.setattr(style_module, "breathe", lambda voice, pause, *_: Breath(0, 0.05, 1.0))  # in every pause
    return backend


def sounds_in(audio):
    """Where the sounds begin. After 12 samples of their fade they are louder than speech."""
    loud = np.flatnonzero(audio > 0.6)
    return (loud[np.diff(loud, prepend=-9) > 1] - 12).tolist()


def spoken(live, text, size):
    chunks = [a for i in range(0, len(text), size) for a in live.feed(text[i : i + size])]
    return np.concatenate([*chunks, *live.finish()])


@pytest.mark.parametrize("size", [1, 4, 1000])
def test_a_mood_is_another_vector_from_sentence_to_sentence(lively, size):
    text = "Chào bạn nhé. [vui] Vui quá đi mất thôi! Mình thích lắm.\n[vui vẻ] Đi nào các bạn ơi. [bình thường] Thôi mình về đây."
    live, gap, line = speech(lively), np.zeros(56), np.zeros(88)
    say = lively.synthesize
    expected = [say("Chào bạn nhé.", ""), gap, say("Vui quá đi mất thôi! Mình thích lắm.", "", vector=1), line,
                say("Đi nào các bạn ơi.", "", vector=1), gap, say("Thôi mình về đây.", "")]
    np.testing.assert_array_equal(spoken(live, text, size), np.concatenate(expected))
    assert live.heard(live.made) == plain(text)
    assert live.heard(live.made, tags=True) == text.replace("\n", "\n\n").replace("vui vẻ", "vui")


def test_the_strength_of_a_mood_and_the_mood_of_the_whole_text(lively):
    say, text = lively.synthesize, "Vui quá đi mất thôi!"
    half = speech(lively, style=Style(mood="vui", strength=0.5))
    np.testing.assert_array_equal(spoken(half, text, 9), say(text, "", vector=0.5))
    for style in (Style(mood="vui", strength=0), Style(mood="buồn")):
        np.testing.assert_array_equal(spoken(speech(lively, style=style), f"[vui] {text}" * (not style.strength) or text, 9),
                                      say(text, ""))


def test_a_mood_can_begin_after_a_stop(lively):
    """The app says "Dạ, " when the language model is late, and then comes "[vui] ..."."""
    live = speech(lively)
    first = np.concatenate([*live.feed("Dạ, "), *live.pause()])
    voices, step = [], lively._step
    lively._step = lambda window, commit, voice, states: voices.append(voice[0]) or step(window, commit, voice, states)
    rest = np.concatenate([*live.feed("[vui] chào bạn nhé, mình đây."), *live.finish()])
    assert len(first) and len(rest) and set(voices) == {1.0} and live.heard(live.made) == "Dạ, chào bạn nhé, mình đây."


def test_what_a_voice_cannot_do_changes_nothing(backend):
    text = "Dạ. [vui] Vâng ạ. [cười] Mình thích [hào hứng] lắm, [thở dài] nhưng mà thôi."
    live = speech(backend, style=Style(mood="buồn", breaths=True))
    np.testing.assert_array_equal(spoken(live, text, 3), backend.synthesize(plain(text), "vf_a"))
    assert live.heard(live.made, tags=True) == plain(text)


def test_tags_and_markdown(lively):
    for text, tagged in {
        "[vui] - **Một** nhé\n[lạ] [cười] 2. Hai\n[vui]\n# Ba\n\nBốn": "[vui] Một nhé\n\n[cười] Hai\n\n[vui] Ba\n\nBốn",
        "Xem [này](http://a.vn) [cười] ở `đây`": "Xem này [cười] ở đây",
        "Mảng [ một hai, ba. Bốn": "Mảng một hai, ba. Bốn",  # not a tag that goes on
    }.items():
        live = speech(lively)
        spoken(live, text, 3)
        assert live.heard(live.made, tags=True) == tagged
        assert live.heard(live.made) == plain(text)


@pytest.mark.parametrize("size", [1, 4, 1000])
def test_sounds_are_played_between_the_right_words(lively, size):
    text = "[cười] Chào bạn. [ho] Hôm nay mình mệt quá, [ho] nên nghỉ [cười] ở nhà [cười]. Thế nhé! [cười]"
    live = speech(lively)
    audio = spoken(live, text, size)
    places = sounds_in(audio)
    before = ["", "Chào bạn.", "Chào bạn. Hôm nay mình mệt quá,", "Chào bạn. Hôm nay mình mệt quá, nên nghỉ",
              "Chào bạn. Hôm nay mình mệt quá, nên nghỉ ở nhà.", plain(text).rstrip()]
    assert [live.heard(n + SOUND // 2) for n in places] == [live.heard(n) for n in places] == before
    assert live.heard(live.made) == before[-1] and len(audio) == live.made
    assert len(audio) - SOUND * 6 > 0.9 * len(lively.synthesize(plain(text), "vf_a"))
    assert not audio[places[1] - 32 : places[1]].any() and not audio[places[1] + SOUND :][:29].any()  # 0.2 and 0.18 s
    assert audio[places[2] - 1] and not audio[places[2] + SOUND :][:45].any()  # a phrase has its own pause; 0.28 s
    np.testing.assert_array_equal(audio, spoken(speech(lively), text, 7))


def test_a_sound_inside_a_sentence_ends_a_phrase(lively):
    """The words before it are read as with a comma, and those after it go on from there."""
    tokens, step = [], lively._step
    lively._step = lambda window, commit, *more: tokens.extend(window[:commit]) or step(window, commit, *more)
    spoken(speech(lively), "Hôm nay mình nghỉ [cười] ở nhà.", 1000)
    (part,) = split_vi_text("Hôm nay mình nghỉ, ở nhà.", lively.vocab_path)
    assert tokens == part.ids


def test_a_sound_is_the_best_place_for_a_pause(lively):
    live = speech(lively)
    chunks = [*live.feed("Hôm nay trời đẹp nhưng mình sẽ [ho] "), *live.pause()]
    assert live.heard(live.made) == "Hôm nay trời đẹp nhưng mình sẽ"
    assert sounds_in(np.concatenate(chunks)) == [live.made - SOUND]
    chunks += [*live.feed("đi ngủ sớm thôi."), *live.finish()]
    assert len(sounds_in(np.concatenate(chunks))) == 1
    assert live.heard(live.made) == "Hôm nay trời đẹp nhưng mình sẽ đi ngủ sớm thôi."


def test_sounds_in_slow_text(lively):
    text = "[cười] " + LONG.replace("nợ,", "nợ, [ho]") + " [cười] " + ANSWER
    words_ = text.split(" ")
    pieces = Pieces(*((0.5 * i, w + " ") for i, w in enumerate(words_)), (0.5 * len(words_), None))
    live = speech(lively, style=Style(breaths=True))
    audio = pieces.listen(live)
    assert len(sounds_in(audio)) == 3 and live.heard(live.made).split() == plain(text).split()


def test_breaths_need_no_time(lively):
    text = "Chào bạn nhé. " + LONG + " Thế thôi."
    silent = spoken(speech(lively), text, 5)
    live = speech(lively, style=Style(breaths=True))
    audio = spoken(live, text, 5)
    changed = np.flatnonzero(audio != silent)
    assert len(audio) == len(silent) and not silent[changed].any()  # only in the pauses, and in both of them
    assert np.sum(np.diff(changed) > 1) == 1 and np.abs(audio[changed]).max() == pytest.approx(0.1, abs=1e-3)
    np.testing.assert_array_equal(audio, spoken(speech(lively, style=Style(breaths=True)), text, 1000))


def test_a_style_for_a_whole_text(lively):
    """What ``synthesize`` and ``stream`` of the backends do with it."""
    path, text = lively.vocab_path.with_name("vf_a.bin"), "1. Chào bạn nhé.\n[vui] Vui **quá**!\n\nThôi [cười], về."
    audio = np.concatenate(list(lively._in_style(text, "vf_a", path, 1.0, Style(sounds=False))))
    say, line = lively.synthesize, np.zeros(88)
    parts = say("1. Chào bạn nhé.", "vf_a"), line, say("Vui **quá**!", "vf_a", vector=1), line, say("Thôi, về.", "vf_a")
    np.testing.assert_array_equal(audio, np.concatenate(parts))  # Markdown stays: it is not from a chat
    assert not np.concatenate(list(lively._in_style("[vui]", "vf_a", path, 1.0, None))).any()  # nothing to read


COLOURS = {"vui": [0.01, 0, 0, 0, 0, 0.002], "buon": [0, -0.01, 0, 0, 0, 0], "moc": [0.005, 0, 0.001, 0, 0, 0]}


@pytest.fixture(params=[True, False], ids=["colour", "without"])
def graph(request, tmp_path):
    """An ONNX model that tells what it is given: each sample is the sum of the voice vector and, if it
    has this input, of the colour times 1 to 6."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from vivut.engine.onnx import OnnxBackend

    node, info, kind = onnx.helper.make_node, onnx.helper.make_tensor_value_info, onnx.TensorProto
    inputs = [info("phoneme_chunk", kind.INT64, [1, "L"]), info("voice_vec", kind.FLOAT, [1, 4]),
              info("commit_len", kind.INT64, [1]), info("enc_pos", kind.INT64, [1])]
    constants = {"hop": np.array([300]), "one": np.array([1]), "weights": np.arange(1, 7, dtype=np.float32)[None]}
    nodes = [node("ReduceSum", ["voice_vec"], ["level"], keepdims=0), node("Mul", ["commit_len", "hop"], ["n"]),
             node("Concat", ["one", "n"], ["shape"], axis=0), node("Add", ["enc_pos", "commit_len"], ["new_enc_pos"])]
    if request.param:
        inputs.append(info("colour", kind.FLOAT, [1, 6]))
        constants["colour"] = np.zeros((1, 6), np.float32)  # the default, which makes it optional
        nodes += [node("Mul", ["colour", "weights"], ["weighted"]), node("ReduceSum", ["weighted"], ["more"], keepdims=0),
                  node("Add", ["level", "more"], ["both"])]
    nodes.append(node("Expand", ["both" if request.param else "level", "shape"], ["audio_chunk"]))
    outputs = [info("audio_chunk", kind.FLOAT, [1, "T"]), info("new_enc_pos", kind.INT64, [1])]
    model = onnx.helper.make_model(
        onnx.helper.make_graph(nodes, "g", inputs, outputs, [onnx.numpy_helper.from_array(v, k) for k, v in constants.items()]),
        opset_imports=[onnx.helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, tmp_path / "m.onnx")
    (tmp_path / "vocab.json").write_text(json.dumps(VOCAB), encoding="utf-8")
    index = {"vf_a": {"id": 0}}
    for i, (name, value) in enumerate({"": 0.02, "-vui": 0.1, "-buon": 0.1, "-gap": 0.1, "-moc": 0.05}.items()):
        np.full(4, value, np.float32).tofile(tmp_path / f"vf_a{name}.bin")
        colour = COLOURS.get(name[1:])
        index[f"vf_a{name}"] = {"id": i, **({"colour": colour} if colour else {})}
    (tmp_path / "index.json").write_text(json.dumps(index), encoding="utf-8")
    return OnnxBackend(tmp_path / "m.onnx", tmp_path / "vocab.json"), request.param


@pytest.mark.parametrize("strength", [1.0, 0.5])
@pytest.mark.parametrize("size", [1, 1000])
def test_the_colour_changes_with_the_mood(graph, size, strength):
    """Always neutral + strength * (mood - moc), for the vector and the colour, from sentence to sentence."""
    backend, coloured = graph
    text = ("Chào bạn nhé. [vui] Vui quá đi thôi! [buồn] Buồn quá đi thôi! [gấp] Nhanh lên nào bạn ơi! "
            "[bình thường] Thôi mình về đây.")

    def level(mood):
        change = np.array(COLOURS.get(mood, [0] * 6)) - COLOURS["moc"]
        return 0.08 + strength * (4 * (0.1 - 0.05) + coloured * change @ np.arange(1, 7))

    audio = spoken(speech(backend, style=Style(strength=strength)), text, size)
    changes = np.flatnonzero(np.diff(audio, prepend=0))
    heard = [audio[i] for i in changes if audio[i]]  # between them is silence
    np.testing.assert_allclose(heard, [0.08, level("vui"), level("buon"), level("gap"), 0.08], atol=1e-6)
    path = backend.vocab_path.with_name("vf_a.bin")
    np.testing.assert_allclose(backend.synthesize("Chào bạn nhé.", "vf_a", voice_path=path), 0.08, atol=1e-7)


def test_only_vietnamese_voices(backend):
    with pytest.raises(ValueError, match="Vietnamese voice"):
        LiveSpeech(backend, "af_bella", voice_path="af_bella.bin")
    with pytest.raises(ValueError, match="speed"):
        speech(backend, speed=3)


def test_the_pitch_goes_to_the_model_and_nowhere_else(graph):
    """Only if it is wanted, for every sentence, and the pauses stay as they are."""
    backend, _ = graph
    asked, make = [], backend._voice_input
    backend._voice_input = lambda *args, **more: asked.append(more.pop("pitch", None)) or make(*args, **more)
    path, text = backend.vocab_path.with_name("vf_a.bin"), "Chào bạn nhé. [vui] Vui quá đi thôi!"
    plain_, higher = (np.concatenate(list(backend.stream(text, "vf_a", voice_path=path, pitch=p))) for p in (0.0, 2.5))
    assert asked == [None, None, 2.5, 2.5] and len(plain_) == len(higher)
    backend.synthesize("Chào bạn nhé.", "vf_a", voice_path=path, pitch=-3)
    assert asked[4:] == [-3]


@pytest.mark.parametrize("texts", [
    [(0, "Dạ, ")],  # while an older answer is still heard
    [(0, "Chào bạn nhé. Hôm nay trời đẹp quá, mình đi chơi nhé. "), (0.2, ""), (0.3, "Dạ, ")],  # before the model asks a tool
])
def test_a_few_letters_are_spoken_even_if_nothing_follows(backend, texts):
    """There is much to hear when they come, so nobody looks at them at once. But not only when the text ends."""
    pieces, live = Pieces(*texts, (60, None)), speech(backend)
    pieces.end = 2.0
    pieces.listen(live)
    assert live.heard(live.made).endswith("Dạ,") and pieces.end < 30


@pytest.mark.parametrize(("text", "first"), [
    ("Ok. ", 0.5), ("Đang gọi API... ", 0.5), ("Giá 25.000đ. ", 0.5), ("Xin chao cac ban, hom nay troi dep. ", 0.5), ("Kết quả là 5. ", 0.5), ("Tìm Google\n", 0.5),
    ("Dạ vâng. Theo Google. ", 0.5), ("- Vàng: 84 triệu.\n- Bạc: 2 triệu.", 0.5), ("Mình gọi API: ", 0.5), ("Tổng cộng là 250.000 đồng.", 0.5),
    # More could follow these without a space, as in "2024.5" and "Ok.vn". After another second nobody waits for it.
    ("Năm 2024.", 5.1), ("Giá 1tr", 5.1), ("**Ok.**", 1.5), ("Xem https://a.", 1.5), ("Đang gọi API", 1.5), ("Để mình xem", 1.5),
])
def test_what_is_there_is_said_while_the_text_is_silent(backend, monkeypatch, text, first):
    """A language model that asks a tool writes nothing for seconds. What has been said before is not said again."""
    pieces, live, said = Pieces((0, text), (9, " Rồi, xong rồi nhé."), (9, None)), speech(backend), []
    out = live._out
    monkeypatch.setattr(live, "_out", lambda audio, n: said.append((pieces.now, live._saying[0])) or out(audio, n))
    pieces.listen(live)

    def spoken(before):
        ids = [i for now, tokens in said if now < before for i in tokens]
        return [i for i in ids if i and i not in MARKS]

    wanted = sum(words(backend, plain(text)), [])
    assert said[0][0] < first and spoken(9) == wanted
    assert spoken(99) == wanted + sum(words(backend, "Rồi, xong rồi nhé."), [])


@pytest.mark.parametrize("text", ["Để mình tìm thử nhé", "Mình đang tra cứu đơn hàng", "Để mình xem lịch", "Chờ chút nhé, để mình mở Google"])
def test_the_last_words_of_a_silent_text_follow_without_a_hole(backend, text):
    pieces, live = Pieces((0, text), (30, None)), speech(backend)
    pieces.listen(live)
    assert live.heard(live.made) == text and pieces.end < 10
    assert all(seconds < 0.8 for _, seconds in pieces.waits), pieces.waits


@pytest.mark.parametrize("gap", [0.05, 0.3, 0.5, 0.8, 1.2, 2.5, 4.5])
@pytest.mark.parametrize("tokens", [
    ["Giá", " 1", ".", "250", ".", "000", " đồng", "."], ["Hẹn", " lúc", " 7", ":", "30", " nhé", "."], ["Số", " là", " 3", ".", "14", " đấy", "."],
    ["Dùng", " Qwen", " 2", ".", "5", " nhé", "."], ["Ngày", " 25", "/", "12", "/", "2026", " nhé", "."], ["Giá", " 1", "tr", "5", " thôi", "."],
    ["Hẹn", " 7", "h", "30", " nhé", "."], ["Tăng", " 12", ",", "5", "%", " nhé", "."], ["**", "1", ".", "250", "**", " đồng", "."],
])
def test_a_slow_language_model_never_makes_another_number(backend, monkeypatch, tokens, gap):
    """ "1." is no "một", as long as "250.000" may still come."""
    pieces, live, ids = Pieces(*((i * gap, t) for i, t in enumerate(tokens)), (99, None)), speech(backend), []
    out = live._out
    monkeypatch.setattr(live, "_out", lambda audio, n: ids.extend(live._saying[0]) or out(audio, n))
    pieces.listen(live)
    wanted = sum(words(backend, plain("".join(tokens))), [])
    # After a long silence "Ngày" is said alone, and "25/12" has a "ngày" of its own then: a word twice, but no other number.
    assert [i for i in ids if i and i not in MARKS][-len(wanted) :] == wanted


def test_everything_is_said_when_somebody_says_that_no_more_comes(backend):
    """An empty text says so, also in the middle of a sentence."""
    pieces, live = Pieces((0, "Mình dùng ChatGPT"), (0.1, ""), (60, None)), speech(backend)
    pieces.listen(live)
    assert live.heard(live.made) == "Mình dùng ChatGPT" and pieces.end < 10


# Long texts

SCRAPS = [
    "Chào bạn", "Hôm nay trời đẹp quá", "giá là 25.000 đồng", "TS. Lan", "v.v.", "ở TP. HCM", "ChatGPT do OpenAI làm ra", "Vâng ạ",
    "**rất vui**", "_nhé_", "[xem](https://a.vn/b)", "`mã`", "[vui]", "[cười]", "[ho]", "[nghỉ 1s]", "[lạ]", "😊", "(nghe nói vậy)", "12",
    "<b>rất đậm</b>", "<br/>", "3 < 5", "48 : 6", "vui :D", "gồm :", '<a href="b.vn" title="Ở đây. Kia">đó</a>', "x<y và y>z", "a <b rồi",
    "<https://a.vn/b>", "<lan@a.vn>", "<A href='b.vn'>đó</A>", "<A>",
]
# A line of more than 500 characters is cut at the end of a sentence. Only between such as these the reading does not depend on it.
PLAIN = ["Chào bạn", "Hôm nay trời đẹp quá", "giá là 25.000 đồng", "ChatGPT do OpenAI làm ra", "Vâng ạ", "**rất vui**", "_nhé_", "<b>rất đậm</b>"]
ENDS = [". ", ". ", "! ", "? ", ", ", " ", " ", "... ", "; ", ".\n", "\n", "\n\n", ".\n\n- ", "\n- ", "\n1. ", "\n# ", "\n```\nx = 1\n```\n",
        "\n```\nmã\n", ":\n* ", " \n", "\n[vui]\n", "\n|a|b|\n|---|---|\n", '." ', "\n**", "\n  "]


@pytest.mark.parametrize("seed", range(12))
def test_what_has_been_put_aside_is_not_missed(lively, monkeypatch, seed):
    """The sound is that of the whole text, wherever a long text is cut behind the voice."""
    monkeypatch.setattr(live_module, "SETTLE", 40)
    rng = np.random.default_rng(seed)
    endless = seed % 3 == 0  # a single paragraph
    scraps, ends = (PLAIN, [". ", "! ", "? ", ", ", " "]) if endless else (SCRAPS, ENDS)
    text = "".join(str(rng.choice(scraps)) + str(rng.choice(ends)) for _ in range(150 if endless else 90))
    whole = np.concatenate(list(speech(lively).finish(text)))
    live, chunks, at = speech(lively), [], 0
    while at < len(text):
        size = int(rng.integers(1, 12))
        chunks += live.feed(text[at : at + size])
        at += size
    chunks += live.finish()
    np.testing.assert_array_equal(np.concatenate(chunks), whole)
    said, wanted = ([w for w in t.split() if any(map(str.isalnum, w))] for t in (live.heard(live.made), plain(text)))
    assert said == wanted
    assert endless or live._aside > len(text) / 3 or "```\nmã" in text  # an open block of code hides what follows


def test_the_work_does_not_grow_with_the_text(lively, monkeypatch):
    """How much text is read again for every piece."""
    read = []
    count = live_module._plain
    monkeypatch.setattr(live_module, "_plain", lambda text, *more: read.append(len(text)) or count(text, *more))
    for joint in ("\n\n", " "):  # paragraphs, and only one of them
        live = speech(lively)
        for i in range(200):
            list(live.feed(f"Đây là câu số {i} của bài.{joint}"))
            if i == 100:
                read.clear()
        assert max(read) < 1200 < len(live._text) / 4
        read.clear()


@pytest.mark.parametrize("unit", [
    "\n", " \n", "- ", "-\n", "_", "a_", "!", "!.", "! ", '."', "[vui] ", "[cười] ", "a [cười] ", "a b c d [vui] ", "http://", "](", "[a](", "`", "```\n",
    "> ", "1. ", "|", "\ue000", "[nghỉ 1s] ", "[", "![", "\\(", "<a ", "<http://a", "<",
])
def test_no_text_takes_more_time_than_its_length(lively, unit):
    """A server that reads the texts of strangers must not be stopped by one of them."""
    tags = speech(lively).tags

    def read(length):
        text = "a" + (unit * length)[:length] + "b"
        times = []
        for _ in range(5):
            start = time.perf_counter()
            for paragraph in live_module._plain(tags.mark(text)).split("\n\n"):
                tags.segments(paragraph)
            list(split_module._pieces(text))
            split_module.without_markup(text)
            style_module.drop_marks(tags.mark(text))
            times.append(time.perf_counter() - start)
        return min(times)

    assert read(16_000) < 25 * max(read(2_000), 0.003)  # 8 times as much; 64 times if it took the square of it


def test_letters_that_are_no_text_do_not_pile_up(lively, monkeypatch):
    """20,000 empty lines one by one: what waits is not read again for each of them."""
    read, count = [], live_module._plain
    monkeypatch.setattr(live_module, "_plain", lambda text, *more: read.append(len(text)) or count(text, *more))
    monkeypatch.setattr(live_module, "SILENT", 200)
    for unit in ("\n", "😊", "- "):
        read.clear()
        live = speech(lively)
        list(live.feed("Chào bạn nhé. "))
        for _ in range(3_000):
            list(live.feed(unit))
        assert sum(read) < 3_000 * 500
        assert [*live.finish(" Vâng ạ.")] and "Vâng ạ." in live.heard(live.made)


def test_a_program_in_an_answer_does_not_hold_up_what_follows(lively):
    """However long it is, the text after it is spoken as soon as after any other line."""
    def letters(before):
        live = speech(lively)
        list(live.feed(before))
        made = live.made
        for i, c in enumerate("\nVậy là xong rồi nhé, bạn chạy thử xem sao."):
            list(live.feed(c))
            if live.made > made:
                return i
        raise AssertionError("nothing is said")

    program = "Đây là mã:\n\n```python\n" + "x = [a_b for a_b in range(10)]\n" * 60 + "```\n"
    assert letters(program) <= letters("Đây là mã:\n\n") + len(program) // 100


def test_english_letters_that_are_cut_in_the_middle(lively):
    """Their tag never becomes a word."""
    vocab = lively.vocab_path
    whole, _ = live_module._tokens("chỉ số <en>k p i</en> tăng.", vocab)
    begun, _ = live_module._tokens("chỉ số <en>k p", vocab)
    assert begun[:-2] == whole[: len(begun) - 2]
