"""What the first page of the documentation promises."""
from __future__ import annotations

import copy
import inspect
import pickle
import random
import shutil
import wave

import numpy as np
import pytest

import vivut
from vivut import Audio, ViVut, Voice, Word, normalize
from vivut.text import split


def test_public_names():
    """After 1.0 none of these goes away or changes its meaning without a new major version."""
    assert vivut.__all__ == ["Audio", "ViVut", "Voice", "Word", "__version__", "normalize"]

    def names(thing):
        return [n for n in vars(thing) if not n.startswith("_")]

    assert names(ViVut) == ["voice", "voices", "edition", "sample_rate", "speak", "stream", "astream", "live"]
    assert set(names(Audio)) == {"sample_rate", "join", "duration", "words", "to_bytes", "save", "play"}
    assert [f for f in Voice.__dataclass_fields__ if f[0] != "_"] == ["id", "name", "gender", "region", "moods"]
    assert Word._fields == ("text", "start", "end")
    options = ["voice", "speed", "pitch", "phrasing", "breaths", "mood", "strength", "pace", "liveliness", "seed"]
    for name, first in (("speak", ["text"]), ("stream", ["text"]), ("astream", ["text"]), ("live", [])):
        how = inspect.signature(getattr(ViVut, name))
        assert list(how.parameters)[1:][: len(first) + len(options)] == first + options
        assert all(p.kind is p.KEYWORD_ONLY for p in list(how.parameters.values())[1 + len(first) : 1 + len(first) + len(options)])
    for thing in (ViVut, Audio, Voice, normalize):  # everything has a type and is explained
        for name, part in [("", thing), *((n, getattr(thing, n)) for n in vars(thing) if n[0] != "_" and callable(getattr(thing, n)))]:
            assert inspect.getdoc(part), name
            if not inspect.isclass(part):
                how = inspect.signature(part)
                assert "return" in part.__annotations__ and all(p.annotation is not p.empty for n, p in how.parameters.items() if n != "self"), name


def test_three_lines_make_a_file(tts, tmp_path):
    audio = tts.speak("Xin chào!")
    assert audio.sample_rate == tts.sample_rate == 24000
    assert audio.samples.dtype == np.float32 and audio.duration == len(audio.samples) / 24000 and 0.3 < audio.duration < 2
    with wave.open(str(audio.save(tmp_path / "new" / "chào.wav"))) as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth(), f.getnframes()) == (24000, 1, 2, len(audio.samples))


def test_voices_have_many_names(tts):
    assert [(v.id, v.name, v.gender, v.region) for v in tts.voices] == [
        ("mai-anh", "Mai Anh", "female", "north"), ("duc-tri", "Đức Trí", "male", "north"),
        ("kim-thanh", "Kim Thanh", "female", "south"), ("adam", "Adam", "male", "south")]
    assert tts.voice == tts.voices[0] and f"{tts.voice}" == "mai-anh"
    expected = tts.speak("Chào bạn", voice="duc-tri").samples
    for name in ("Đức Trí", "vm_duc_tri", "DUC TRI", tts.voices[1]):
        np.testing.assert_array_equal(tts.speak("Chào bạn", voice=name).samples, expected)
    np.testing.assert_array_equal(ViVut("duc-tri").speak("Chào bạn").samples, expected)
    tts.voices.clear()
    assert len(tts.voices) == 4


def test_options_change_the_sound(tts):
    text = "Hôm nay trời đẹp quá, mình đi chơi với các bạn cùng lớp nhé."
    usual = tts.speak(text)
    assert tts.speak(text, speed=0.8).duration > 1.15 * usual.duration > 1.3 * tts.speak(text, speed=1.5).duration
    higher = tts.speak(text, pitch=4)
    assert higher.duration == usual.duration and not np.array_equal(higher.samples, usual.samples)
    for mood in tts.voice.moods:
        for name in (mood, f" {mood.replace('-', ' ').upper()} "):
            assert not np.array_equal(tts.speak(text, mood=name).samples, usual.samples)
    np.testing.assert_array_equal(tts.speak(text, mood="neutral").samples, usual.samples)
    assert tts.speak(f"{text} [nghỉ 2s] {text}").duration == pytest.approx(2 * usual.duration + 2, abs=0.3)


def test_long_sentences_get_pauses_unless_they_are_turned_off(tts):
    text = "Hôm qua tôi gọi cho anh ấy ba lần liền nhưng không có ai nghe máy cả"
    for voice in tts.voices:
        usual, without = tts.speak(text, voice=voice), tts.speak(text, voice=voice, phrasing=0)
        gaps = [b.start - a.end for a, b in zip(usual.words, usual.words[1:])]
        assert usual.duration > without.duration + 0.1 and max(gaps) > 0.1
        assert usual.words[gaps.index(max(gaps)) + 1].text == "nhưng"
        np.testing.assert_array_equal(usual.samples, tts.speak(text, voice=voice, phrasing=None).samples)


def test_a_stream_is_the_same_sound(tts):
    text = "Chào bạn! Hôm nay trời đẹp quá, mình đi chơi nhé. Giá vé là 25.000 đồng thôi."
    whole = tts.speak(text).samples
    chunks = list(tts.stream(text))
    assert len(chunks) > 4 and all(isinstance(c, np.ndarray) and c.dtype == np.float32 and c.ndim == 1 and len(c) for c in chunks)
    np.testing.assert_allclose(np.concatenate(chunks), whole, atol=0.02)
    pieces = np.concatenate(list(tts.stream(text[i : i + 4] for i in range(0, len(text), 4))))
    np.testing.assert_allclose(pieces, whole, atol=0.02)
    np.testing.assert_allclose(tts.speak([text[:20], text[20:]]).samples, whole, atol=0.02)


def test_markdown_of_a_language_model_is_not_read(tts):
    marked, bare = "## Món ngon\n- **Phở** rất [ngon](https://a.vn)\n- Bún", "Món ngon\n\nPhở rất ngon\n\nBún"
    assert len(tts.speak([marked]).samples) == len(tts.speak(bare).samples)


@pytest.mark.parametrize(("text", "said", "words"), [
    ("<b>Xin chào</b> bạn", "xin chào bạn.", "Xin chào bạn"), ("**Lưu ý:** uống _nước_", "lưu ý, uống nước.", "Lưu ý: uống nước"),
    ("[Cười] Thôi", "thôi.", "Thôi"), ("Chờ [nghỉ 1s] nhé", "chờ nhé.", "Chờ nhé"), ("Giá < 5 triệu", "giá nhỏ hơn năm triệu.", "Giá < 5 triệu"),
    ("48 : 6 = 8", "bốn mươi tám chia sáu bằng tám.", "48 : 6 = 8"), ("Vui ghê :D", "vui ghê.", "Vui ghê :D"), ("Gồm : phở", "gồm, phở.", "Gồm : phở"),
    ("x<y và y>z", "ích nhỏ hơn y và y lớn hơn dét.", "x<y và y>z"), ('Xem <a href="a.vn">đây</a>', "xem đây.", "Xem đây"),
    ("Gửi <lan@vivut.org> nhé", "gửi lan a còng vi vút chấm org nhé.", "Gửi lan@vivut.org nhé"), ("<A href='x.vn'>Đây</A> nhé", "đây nhé.", "Đây nhé"),
    ("Chọn <A> hay 5 < 6", "chọn nhỏ hơn a lớn hơn hay năm nhỏ hơn sáu.", "Chọn <A> hay 5 < 6"),
    ("- Phở\n- Bún <br> chả", "phở.\nbún chả.", "Phở Bún chả"), ("Xem [ở đây](https://a.vn) nhé", "xem ở đây nhé.", "Xem ở đây nhé"),
])
def test_a_string_is_read_as_normalize_shows_it(tts, text, said, words):
    assert normalize(text) == said
    for sound in (tts.speak(text), tts.speak([text])):  # and so is the answer of a language model
        assert "".join(w.text for w in sound.words).replace(" ", "") == words.replace(" ", "")


def test_long_texts_are_cleaned_in_blocks(monkeypatch):
    """With the same result, and a program is never cut in two."""
    def lines(text):
        return [" ".join(line.split()) for line in text.splitlines() if line.strip()]

    rng = random.Random(3)
    bits = ["Chào", " bạn", ". ", "\n", "\n\n", "- ", "**", "`", "\n```\n", "\n~~~py\n", "|", "<b>", "</b>", "<", "[x](http://a.vn)", "5", " * 3", "---\n", "# "]
    for _ in range(3000):
        text = "\n".join("".join(rng.choices(bits, k=rng.choice([2, 6, 40])))[:55] for _ in range(rng.choice([2, 10])))
        monkeypatch.setattr(split, "BLOCK", 10**6)
        whole = split.without_markup(text)
        monkeypatch.setattr(split, "BLOCK", 60)
        assert lines(split.without_markup(text)) == lines(whole), text


def test_the_files_may_go_while_the_program_runs(tmp_path):
    """Somebody installs another version: what has been loaded goes on as it was."""
    from vivut.engine.files import MODEL

    folder = tmp_path / "model"
    shutil.copytree(MODEL, folder)
    tts = ViVut(model=folder)
    (folder / "vocab.json").write_text("{}", encoding="utf-8")
    shutil.rmtree(folder)
    sound = tts.speak("Câu này chưa ai nghe. [cười] Vâng ạ!")
    assert [w.text for w in sound.words] == "Câu này chưa ai nghe. Vâng ạ!".split() and sound.duration > 2


def test_normalize():
    assert normalize("Hẹn 7h30 ngày 25/12.\nPhòng 3") == "hẹn bảy giờ ba mươi phút ngày hai mươi lăm tháng mười hai.\nphòng ba."
    assert "<" not in normalize("Dùng ChatGPT và machine learning")


def test_another_model_folder(tts, tmp_path):
    from vivut.engine.files import MODEL

    folder = tmp_path / "mô hình của tôi"
    (folder / "voices").mkdir(parents=True)
    for file in [*MODEL.glob("*.*"), *MODEL.glob("voices/*.*")]:
        if "duc_tri" not in file.name:
            (folder / file.relative_to(MODEL)).write_bytes(file.read_bytes())
    index = folder / "voices" / "index.json"
    index.write_text('{"vf_mai_anh": {"id": 0}, "vm_ba_nam": {"id": 1}, "vf_mai_anh-la": {"id": 2}, "vf_mai_anh-moc": {"id": 3}}', "utf-8")
    for name in ("vm_ba_nam", "vf_mai_anh-la"):
        (folder / "voices" / f"{name}.bin").write_bytes((MODEL / "voices" / "vm_adam.bin").read_bytes())
    own = ViVut(model=folder)
    assert [(v.id, v.name, v.gender, v.moods) for v in own.voices] == [
        ("mai-anh", "Mai Anh", "female", ("la",)), ("ba-nam", "Ba Nam", "male", ())]
    np.testing.assert_array_equal(own.speak("Chào", voice="Ba Nam").samples, tts.speak("Chào", voice="adam").samples)
    with pytest.raises(ValueError, match="ba-nam has no mood 'la'. Available: none"):
        own.speak("Chào", voice="ba-nam", mood="la")


@pytest.mark.parametrize(("folder", "told"), [("nowhere", "not a usable model directory"), ("", "not a usable model directory")])
def test_a_wrong_folder_is_told(tmp_path, folder, told):
    with pytest.raises(FileNotFoundError, match=told):
        ViVut(model=tmp_path / folder)
    for threads in (0, -1, "2", 1.5):
        with pytest.raises(ValueError, match="at least 1, not"):
            ViVut(threads=threads)
    with pytest.raises(ValueError, match="Available: mai-anh"):
        ViVut("nobody")


def test_voices_and_sound_can_travel_and_a_vivut_says_what_it_is(tts):
    audio = tts.speak("Chào")
    for travel in (copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x))):
        assert travel(tts.voice) == tts.voice
        np.testing.assert_array_equal(travel(audio).samples, audio.samples)
    other = pickle.loads(pickle.dumps(ViVut("adam", threads=2)))
    assert repr(other) == "ViVut(voice='adam')" and other._arguments == {"model": None, "threads": 2}
