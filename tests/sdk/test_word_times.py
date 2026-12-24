"""Where the words are, and subtitles."""
from __future__ import annotations

import pickle

import numpy as np
import pytest

from vivut import Audio, Word
from vivut.audio import subtitles
from vivut.engine.base import Clock
from vivut.text.phrasing import LIGHT_COMMA
from vivut.text.written import spoken_words, written_words


def loud(audio, start, end):
    part = audio.samples[int(start * 24000) : int(end * 24000)]
    return float(np.sqrt(np.mean(part**2))) if len(part) else 0.0


@pytest.mark.parametrize("how", [{}, {"speed": 0.7}, {"breaths": True, "phrasing": 1.0}, {"voice": "adam", "pitch": 3}])
def test_words_are_where_they_are_heard(tts, how):
    text = "Chào bạn! Hẹn 7h30 ngày 15/3 nhé, vé là 25.000 đồng. ChatGPT cũng đi."
    audio = tts.speak(text, **how)
    assert " ".join(w.text for w in audio.words) == text  # as they were written
    times = [t for w in audio.words for t in (w.start, w.end)]
    assert times == sorted(times) and times[0] >= 0 and times[-1] <= audio.duration
    sound = [loud(audio, w.start, w.end) for w in audio.words]
    assert min(sound) > 0.02  # there is a voice in each of them
    (_, _, end), (_, start, _) = audio.words[1:3]
    assert loud(audio, end + 0.05, start - 0.05) < 0.2 * min(sound)  # and none between two sentences
    longest = max(audio.words, key=lambda w: w.end - w.start)
    assert longest.text in ("7h30", "15/3", "25.000", "ChatGPT")


def test_words_of_every_way_to_speak(tts):
    text = "Chào bạn! Hẹn 7h30 ngày 15/3 nhé, vé là 25.000 đồng.\n\nChatGPT cũng đi."
    whole = tts.speak(text).words
    marked = tts.speak([text.replace("7h30", "**7h30**")]).words
    live = tts.live()
    for i in range(0, len(text), 3):
        list(live.feed(text[i : i + 3]))
    assert [w.text for w in live.words] == [w.text for w in whole[: len(live.words)]] and 5 < len(live.words) < len(whole)
    list(live.finish())
    for words in (marked, live.words):
        assert [w.text for w in words] == [w.text for w in whole]
        np.testing.assert_allclose([w[1:] for w in words], [w[1:] for w in whole], atol=0.03)
    laughed = tts.speak("Chào bạn! [cười] Vui quá [nghỉ 1s] đi thôi.").words
    assert [w.text for w in laughed] == ["Chào", "bạn!", "Vui", "quá", "đi", "thôi."]
    assert laughed[4].start - laughed[3].end == pytest.approx(1, abs=0.15)


def test_words_travel_with_the_sound(tts):
    audio = pickle.loads(pickle.dumps(tts.speak("Xin chào bạn!")))
    assert [w.text for w in audio.words] == ["Xin", "chào", "bạn!"] and audio.words[0]._asdict().keys() == {"text", "start", "end"}
    assert Audio(audio.samples).words == [] and tts.speak("...").words == []


@pytest.mark.parametrize(("text", "spoken", "expected"), [
    ("Hẹn 15/3 nhé", "hẹn mười lăm tháng ba nhé.", [("Hẹn", 1), ("15/3", 4), ("nhé", 1)]),
    ("5kg cam - 3 quả", "năm ki lô gam cam, ba quả.", [("5kg", 4), ("cam -", 1), ("3", 1), ("quả", 1)]),
    ("Tôi học 5 năm.", "tôi học năm năm.", [("Tôi", 1), ("học", 1), ("5", 1), ("năm.", 1)]),
    ("Kế hoạch 5 năm 2026", "kế hoạch năm năm hai nghìn không trăm hai mươi sáu.", [("Kế", 1), ("hoạch", 1), ("5", 1), ("năm", 1), ("2026", 7)]),
    ("“Chào” 😊 bạn", "chào bạn.", [("“Chào” 😊", 1), ("bạn", 1)]),
    ("中文 xin chào", "xin chào.", [("xin", 1), ("chào", 1)]),
    ("xin 中文 chào", "xin chào.", [("xin 中文", 1), ("chào", 1)]),
    ("", "", []),
])
def test_what_was_written(text, spoken, expected):
    words = spoken_words(spoken, lambda s: len(s.replace(",", "").split()))
    assert written_words(text, words) == expected


def test_a_name_that_is_said_as_several_words():
    assert spoken_words("còn <en>a i</en> thì", lambda s: len(s.split())) == ["còn", "a", "i", "thì"]
    # "qwen" is four words here and not two as when it stands alone, and "ừm" is none.
    assert spoken_words("dùng qwen ừm nhé", lambda s: sum({"qwen": 4, "ừm": 0}.get(w, 1) for w in s.split())) == ["dùng", *["qwen"] * 4, "nhé"]
    assert spoken_words("...", lambda s: 0) == []


@pytest.mark.parametrize("text", [
    "Ăn & uống ở Hà Nội.", "Anh ấy làm data engineer ở Singapore 5 năm.", "STK 19036666888 tại Techcombank.", "Tên miền .vn mắc hơn .com nhé",
    "HàNội đây, NguyễnVănA nhé.", "C2H5OH là rượu etylic.", "Cao 5'10 nhé bạn.", "Nhấn Ctrl + Shift + T để mở.", "20% & ABC - 5 kg", "Học, học nữa – học mãi",
])
def test_no_word_is_added_to_the_text(tts, text):
    words = tts.speak(text).words
    assert " ".join(w.text for w in words) == text
    assert all(a.start < a.end <= b.start + 1e-6 for a, b in zip(words, words[1:]))
    assert [w.text for w in tts.speak(["Dòng một", "Dòng hai"]).words] == ["Dòng", "mộtDòng", "hai"]


WORDS = [Word("Xin", 0.1, 0.3), Word("chào!", 0.3, 0.61), Word("Khi", 3661.0, 3661.2), Word("trời", 3661.2, 3661.5)]


def test_subtitles():
    assert subtitles(WORDS) == "1\n00:00:00,100 --> 00:00:00,610\nXin chào!\n\n2\n01:01:01,000 --> 01:01:01,500\nKhi trời\n"
    assert subtitles([Word("5<6", 0, 1), Word("&", 1, 2)], "vtt").endswith("5&lt;6 &amp;\n") and subtitles([Word("5<6", 0, 1)]).endswith("5<6\n")
    assert subtitles(WORDS[:2], "vtt") == "WEBVTT\n\n1\n00:00:00.100 --> 00:00:00.610\nXin chào!\n" and subtitles([]) == ""
    long = [Word(w, i / 4, i / 4 + 0.2) for i, w in enumerate(("những người dân trong làng đã thức dậy, " * 6).split())]
    cues = subtitles(long).strip().split("\n\n")
    assert len(cues) == 3 and all(len(line) <= 48 for cue in cues for line in cue.split("\n")[2:]) and all(len(cue.split("\n")) <= 4 for cue in cues)


def test_save_subtitles(tts, tmp_path):
    audio = tts.speak("Xin chào!")
    assert audio.save(tmp_path / "a.srt").read_text("utf-8").startswith("1\n00:00:00,0")
    assert audio.save(tmp_path / "a.vtt").read_text("utf-8").startswith("WEBVTT\n\n1\n00:00:00.0")


def test_a_word_ends_at_any_mark():
    """Also at the comma without silence of newer models, and it may go on in the next chunk."""
    clock = Clock({" ": 16, ",": 3, LIGHT_COMMA: 104})
    assert list(clock.hear([0, 50, 51, 16, 52, 104, 53], [2, 1, 1, 1, 3, 1, 2], 1000, 10)) == [(1020, 1040), (1050, 1080)]
    assert list(clock.hear([54, 3, 0], [1, 5, 5], 1110, 10)) == [(1090, 1120)]
    assert clock.count([0, 50, 16, 52, 104, 53, 3, 0]) == 3 and clock.count([0, 0]) == 0
