"""Names of voices, instructions, SSML, and the JSON of Google: everything that needs no sound."""
from __future__ import annotations

import unicodedata

import pytest

from vivut import Word
from vivut.server import proto
from vivut.server.errors import Refused
from vivut.server.google_common import dialogue, manner_for, our_tags, split_prompt
from vivut.server.manner import understand
from vivut.server.names import GEMINI_VOICES, OPENAI_VOICES, VOICES, Names, is_speech_model
from vivut.server.speaker import check_script, moments_of
from vivut.server.ssml import BadSsml, Line, pause_tag, read_ssml, say_as


@pytest.fixture(scope="module")
def names(tts):
    return Names(tts.voices)


# Names


def test_every_name_has_a_voice_of_its_sex(names):
    assert len(OPENAI_VOICES) == 13 and len(GEMINI_VOICES) == 30
    genders = {v.id: v.gender for v in names.voices}
    for ours, (gender, openai, gemini, cloud) in VOICES.items():
        assert genders[ours] == gender
        for name in (*openai.split(), *gemini.split(), *(f"vi-VN-Chirp3-HD-{n}" for n in gemini.split()), *(f"vi-VN-{n}" for n in cloud.split())):
            assert names.find(name).id == names.find(name.upper()).id == ours


@pytest.mark.parametrize("name", ["mai-anh", "Mai Anh", "vf_mai_anh", "MAI ANH", " mai-anh ", "vi-VN-ViVut-mai-anh"])
def test_spellings(names, name):
    assert names.find(name).id == "mai-anh"


def test_unknown_names(names):
    assert not any(map(names.find, ("", "xyz", "en-US-Wavenet-A", "en-US-Chirp3-HD-Kore", "vi-VN-Wavenet-Z")))


def test_models():
    assert all(map(is_speech_model, ("vivut-1.0", "ViVut-1.0", "tts-1", "tts-1-hd-1106", "gpt-4o-mini-tts-2025-12-15", "gemini-3.8-flash-tts",
                                     "models/gemini-2.5-flash-preview-tts")))
    assert not any(map(is_speech_model, ("", "whisper-1", "gpt-6", "gemini-4-neon", "tts-2", "xtts-1")))


# Instructions


@pytest.mark.parametrize(("words", "mood", "speed"), [
    ("Speak in a cheerful and positive tone.", "vui", 1), ("giọng buồn", "buon", 1), ("Vui lòng đọc chậm", "", 0.85),
    ("Don't be sad, be happy!", "vui", 1), ("not sad", "", 1), ("đừng buồn, hãy vui lên", "vui", 1), ("very slowly, calm", "an-can", 0.7),
    ("đọc rất nhanh, gấp gáp", "gap", 1.4), ("not too fast", "", 1), ("a kind of sad voice", "buon", 1), ("unhappily", "buon", 1),
    ("Talk like a pirate with a British accent", "", 1), ("made of wood", "", 1), ("TỨC GIẬN", "buc", 1), ("tức giận", "buc", 1), ("", "", 1),
])
def test_instructions(words, mood, speed):
    assert understand(words) == (mood, speed)


# SSML


def lines(names, body: str) -> list[Line]:
    return read_ssml(f"<speak>{body}</speak>", names, Line("", names.voices[0]))


def test_the_example_of_google(names):
    text = lines(names, """
      Đây là <say-as interpret-as="characters">SSML</say-as>. Nghỉ <break time="3s"/>.
      Tiếng <audio src="https://example.com/a.mp3"><desc>không đọc</desc>không tải được</audio>.
      Số <say-as interpret-as="cardinal">10</say-as>, thứ <sub alias="Tổ chức Y tế">WHO</sub>.
      <p><s>Câu một</s><s>Câu hai.</s></p>""")
    assert [line.text for line in text] == [
        "Đây là S S M L. Nghỉ [nghỉ 3000ms] . Tiếng không tải được. Số 10, thứ Tổ chức Y tế. Câu một. Câu hai."]


def test_manners_of_ssml(names):
    a, b, c = lines(names, "Một. <prosody rate='slow' pitch='+2st' volume='-6dB'>Hai.</prosody> <voice gender='male'>Ba.</voice>")
    assert (a.speed, a.pitch, a.db, a.voice.gender) == (1, 0, 0, "female")
    assert (b.speed, b.pitch, b.db, b.text) == (0.8, 2, -6, "Hai.")
    assert (c.speed, c.voice.gender) == (1, "male")
    (style,) = lines(names, "<google:style name='lively'>Vui quá!</google:style>")
    assert style.mood == "vui"
    (strong,) = lines(names, "<emphasis level='strong'>Quan trọng!</emphasis>")
    assert strong.speed < 1 and strong.db > 0
    (nested,) = lines(names, "<prosody rate='200%'><prosody rate='+50%'>Nhanh.</prosody></prosody>")
    assert nested.speed == 3
    first, second = lines(names, "Hôm nay <prosody rate='fast'>trời đẹp</prosody>")
    assert not first.joined and second.joined  # it goes on in the same sentence
    (english,) = lines(names, "Từ <lang xml:lang='en-US'>cat</lang> nhé")
    assert english.text == "Từ <en>cat</en> nhé"
    (marked,) = lines(names, "Đi <mark name='a'/>đâu?")
    assert marked.marks == ((3, "a"),) and marked.text == "Đi đâu?"


@pytest.mark.parametrize(("text", "expected"), [
    ("|Một hai.", [5.05]), ("Một |hai.", [5.5]), ("Một| hai.", [5.5]), ("Một hai.|", [5.8]), ("Một |hai|.", [5.5, 5.8]),
    ("Một |[1] hai.", [5.3]), ("Một [1] |hai.", [5.5]), ("Một |[1] |[1] |hai.", [5.3, 6.3, 5.5]),  # beside a pause
    ("|[1]| Một hai.", [4, 5.05]), ("Một hai. [1] | [1] |", [6.8, 7.8]), ("[cười] một |hai", [5.5]), ("một 👍 | hai", [5.5]),
])
def test_when_marks_are_reached(names, text, expected):
    marks, plain = [], ""
    for part in text.replace("[1]", pause_tag(1)).split("|"):
        plain += part
        marks.append((len(plain), str(len(marks))))
    said = [Word("Một" if "Một" in text else "một", 5.05, 5.3), Word("hai.", 5.5, 5.8)]
    for form in ("NFC", "NFD"):  # both ways to write "ộ"
        shift = [(len(unicodedata.normalize(form, plain[:at])), name) for at, name in marks[:-1]]
        line = Line(unicodedata.normalize(form, plain), names.voices[0], marks=tuple(shift))
        assert [m.seconds for m in moments_of(line, said, 4)] == expected


@pytest.mark.parametrize(("text", "kind", "form", "expected"), [
    ("1960-09-10", "date", "yyyymmdd", "ngày 10 tháng 9 năm 1960"), ("19600910", "date", "yyyymmdd", "ngày 10 tháng 9 năm 1960"),
    ("10-9", "date", "dm", "ngày 10 tháng 9"), ("9/1960", "date", "my", "tháng 9 năm 1960"), ("2:30pm", "time", "hms12", "2 giờ 30 phút chiều"),
    ("12:15 am", "time", "hms12", "0 giờ 15 phút sáng"), ("14:05:09", "time", "hms24", "14 giờ 5 phút 9 giây"), ("5:30", "duration", "h:m", "5 tiếng 30 phút"),
    ("4", "ordinal", "", "thứ 4"), ("5+1/2", "fraction", "", "5 và 1 phần 2"), ("0912345678", "telephone", "", "không chín một hai, ba bốn năm, sáu bảy tám"),
    ("+84 912", "telephone", "", "cộng tám bốn, chín một hai"), ("can 10", "characters", "", "C A N, một không"), ("không phải ngày", "date", "dmy", "không phải ngày"),
])
def test_say_as(text, kind, form, expected):
    assert say_as(text, kind, form) == expected


@pytest.mark.parametrize("document", [
    "", "xin chào", "<speak>a", "<speak>a & b</speak>", "<p>a</p>", "<speak><par><media/></par></speak>", "<speak><break time='abc'/></speak>",
    "<speak><break time='61s'/></speak>", "<speak><break strength='huge'/></speak>", "<speak><voice name='en-US-Wavenet-A'>a</voice></speak>",
    "<speak><voice language='en-US'>a</voice></speak>", "<speak><audio src='https://a.vn/a.mp3'/></speak>", "<speak><say-as>a</say-as></speak>",
    "<speak><say-as interpret-as='xyz'>a</say-as></speak>", "<speak><sub>a</sub></speak>", "<speak><prosody rate='abc'>a</prosody></speak>",
    "<speak><prosody pitch='abc'>a</prosody></speak>", "<speak><prosody volume='abc'>a</prosody></speak>", "<speak>" + "<break time='60s'/>" * 6 + "</speak>",
    '<!DOCTYPE a [<!ENTITY b "c">]><speak>&b;</speak>', '<!DOCTYPE a [<!ENTITY b SYSTEM "file:///etc/passwd">]><speak>&b;</speak>',
])
def test_bad_ssml(names, document):
    with pytest.raises(BadSsml):
        read_ssml(document, names, Line("", names.voices[0]))


# Google


def test_reading_messages():
    message = {"audio_config": {"speaking_rate": "number", "audio_encoding": ("NONE", "LINEAR16", None, "MP3"), "ids": ["string"], "on": "boolean", "n": "integer"}}
    read = proto.read({"audioConfig": {"speakingRate": "1.5", "audio_encoding": 3, "ids": "a", "on": True, "n": 5.0}}, message)
    assert read == {"audio_config": {"speaking_rate": 1.5, "audio_encoding": "MP3", "ids": ["a"], "on": True, "n": 5}}
    assert proto.read({"audioConfig": None}, message) == {}
    for wrong in ({"foo": 1}, {"audioConfig": 5}, {"audioConfig": {"speakingRate": "fast"}}, {"audioConfig": {"speakingRate": float("nan")}},
                  {"audioConfig": {"audioEncoding": 2}}, {"audioConfig": {"audioEncoding": "MP9"}}, {"audioConfig": {"n": 1.5}},
                  {"audioConfig": {"on": "yes"}}, {"audioConfig": {"speakingRate": True}}, {"audioConfig": {"ids": [5]}}, []):
        with pytest.raises(Refused):
            proto.read(wrong, message)


def test_tags_of_gemini():
    assert our_tags("Chờ đã... <short pause> nghe không? <sigh>") == "Chờ đã... [nghỉ 400ms] nghe không? [thở dài]"
    assert our_tags("[laughs] Vui quá <gasp> ghê [excited] nhé [pause long] ừ") == "[cười] Vui quá ghê [vui] nhé [nghỉ 1500ms] ừ"
    assert our_tags("a < b, [1] và [ghi chú]") == "a < b, [1] và [ghi chú]"


def test_prompts_of_older_models():
    assert split_prompt("Say cheerfully: Chúc một ngày tốt lành!") == ("Say cheerfully: ", "Chúc một ngày tốt lành!")
    assert split_prompt("Đọc giọng buồn: Tạm biệt.")[1] == "Tạm biệt."
    for text in ("Giờ là: tám giờ", "Say", "Read this:", "Nói chung thì tôi ổn."):
        assert split_prompt(text) == ("", text)


def test_dialogues():
    before, turns = dialogue("Make Joe sound tired and sad, and Jane happy:\nJoe: Chào Jane.\nJane: Chào Joe: khoẻ không?", ["Joe", "Jane"])
    assert turns == [("Joe", "Chào Jane."), ("Jane", "Chào Joe: khoẻ không?")]
    assert manner_for("Joe", before, ["Joe", "Jane"]).mood == "buon" and manner_for("Jane", before, ["Joe", "Jane"]).mood == "vui"
    assert dialogue("Không có ai", ["Joe"]) == ("Không có ai", [])


def test_other_scripts():
    for text in ("Xin chào", "Hello", "123", "👍", "", "Chào 你好 nhé bạn", "x = α"):
        check_script(text)
    for text in ("你好，今天天气很好", "Привет, как дела", "สวัสดี", "안녕하세요 bạn"):
        with pytest.raises(Refused):
            check_script(text)
