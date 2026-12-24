"""Pauses that the text asks for: [nghỉ], [nghỉ 2s], [nghỉ 300ms], [pause 1.5s]."""
from __future__ import annotations

import numpy as np
import pytest

from vivut import ViVut
from vivut.engine.live import plain
from vivut.engine.style import Tags, has_tags

RATE = 24000


@pytest.mark.parametrize(("tag", "spelled"), [
    ("[nghỉ]", "[nghỉ 0.8s]"), ("[nghỉ 2s]", "[nghỉ 2s]"), ("[Nghỉ 300ms]", "[nghỉ 0.3s]"), ("[nghi 2 giây]", "[nghỉ 2s]"),
    ("[pause 1.5s]", "[nghỉ 1.5s]"), ("[nghỉ 1,25 s]", "[nghỉ 1.25s]"), ("[nghỉ 0s]", "[nghỉ 0s]"), ("[nghỉ 99999s]", "[nghỉ 10s]"),
    ("[nghỉ ngơi]", " "), ("[nghỉ -1s]", "[nghỉ 1s]"), ("[nghỉ 1s", ""), ("[nghỉ 1.", ""), ("[nghỉ 1.5", ""), ("[pau", ""),
])
def test_tags(tag, spelled):
    tags = Tags(pauses=True)
    assert tags.spell(tags.mark(tag)) == spelled


def test_who_knows_pauses():
    assert has_tags("Một [nghỉ 1s] hai") and not has_tags("[NGHỈ] Cần người")
    assert plain("Một [nghỉ 1s] hai") == "Một hai"


@pytest.fixture(scope="module")
def tts():
    return ViVut()


def longest_silence(audio):
    """The seconds of the longest silence between two sounds."""
    loud = np.sqrt(np.square(audio[: len(audio) // 240 * 240].reshape(-1, 240)).mean(1)) > 0.008
    return (np.diff(np.flatnonzero(loud)).max() - 1) / 100


@pytest.mark.parametrize(("text", "expected"), [
    ("Bước một hít một hơi thật sâu [nghỉ 2s] rồi thở ra thật chậm.", 2.0),  # inside a sentence
    ("Hít vào. [nghỉ 1s] Thở ra.", 1.0),  # between two
    ("Hít vào.[nghỉ 1s][nghỉ 1s] Thở ra.", 2.0),
    ("Giá là 25.000 [nghỉ 1s] đồng một cân.", 1.0),
    ("Hít vào.\n\n[nghỉ 3s] Thở ra.", 3.0),
])
def test_a_pause_is_as_long_as_it_says(tts, text, expected):
    for voice in tts.voices:
        audio = tts.speak(text, voice=voice).samples
        assert longest_silence(audio) == pytest.approx(expected, abs=0.12), voice.id


def test_the_sentence_goes_on(tts):
    """Before a pause the voice stays as high as before a comma. At the end of a sentence it falls."""
    def last_pitch(end):
        audio = tts.speak(f"Bước một hít một hơi thật sâu{end}", voice="mai-anh").samples[: int(1.45 * RATE)][-1200:]
        waves = np.correlate(audio, audio, "full")[1199:]
        return RATE / (60 + np.argmax(waves[60:400]))

    comma, pause, stop = map(last_pitch, (", rồi thở ra.", " [nghỉ 1s] rồi thở ra.", "."))
    assert pause == pytest.approx(comma, rel=0.02) and stop < 0.95 * comma


def test_letter_by_letter(tts):
    text = "Một, hai. [nghỉ 1.5s] Ba bốn năm [nghỉ 300ms] sáu bảy tám [nghỉ] chín mười."
    whole = np.concatenate(list(tts.live().finish(text)))
    live = tts.live()
    parts = [chunk for letter in text for chunk in live.feed(letter)] + list(live.finish())
    assert all(len(p) for p in parts) and np.array_equal(np.concatenate(parts), whole)
    assert live.heard(live.made, tags=True) == text.replace("[nghỉ]", "[nghỉ 0.8s]").replace("300ms", "0.3s")
