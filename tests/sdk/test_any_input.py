"""Whatever comes in, sound comes out or a clear error, and nothing on the console."""
from __future__ import annotations

import random
import sys
import time

import numpy as np
import pytest

from vivut import normalize
from vivut.text.split import split_vi_text

WORDS = (
    "xin chào bạn hôm nay trời đẹp không của và những người đi về nhà ChatGPT OpenAI machine learning TP.HCM Q.1 T2 7h30 25/12 1,5tr "
    "25.000đ 3-5kg m² 100% $5 €10 0912345678 a@b.vn https://a.vn/b?c=1&d=2 [vui] [cười] [nghỉ 1s] [ho] [ ] ( ) \" ' ** _ # - * 1. • ``` "
    "| ~ ^ {x:1} <en> </en> <b> &amp; :) =)) ... !!! ??? ?! — – / \\ TS. v.v. XVI iv A B Đ ă ơ đ"
).split()
SAME = ["a", "ă", "đ", "9", ".", "[", "]", "(", " ", "\n", "\u200b", "\u0301", "😊", "\ud800", "\0", "\x1b[0m", "ạ", "1.", "1,", "a.",
        "Đ", "-", "…", "[vui]", "[cười]", "\ue000", "\ue100", "\uf8ff", "\U000f0000", "&", "ng", "中", "ก", "ا"]
OPEN = ["[vui", "[nghỉ 5", "(((", "“Chào", "```\nx", "[a](", "<en>abc", "[[vui]", "**a", "http://", "[/", "[nghỉ 99999999999s]", "[nghỉ -5s]", "]"]


def any_text(r: random.Random, longest: int) -> str:
    """Something that nobody would write, or nearly."""
    def character() -> str:
        low, high = r.choice([(0x20, 0x250), (0x20, 0x250), (0x1EA0, 0x1F00), (0x1EA0, 0x1F00), (0x300, 0x370), (0, 0x20),
                              (0x2000, 0x3000), (0, 0x110000), (0xD800, 0xE000)])
        return chr(r.randrange(low, high))

    def some(make, *lengths: int) -> str:
        return "".join(make() for _ in range(min(r.choice(lengths), longest)))

    return r.choice([
        lambda: some(character, 1, 2, 5, 20, 100, 700),
        lambda: some(lambda: r.choice(".,;:!?…-—–()[]{}\"'“”‘’*_/\\|~`^+=<>@#$%&\n "), 1, 3, 10, 60, 600),
        lambda: some(lambda: r.choice("0123456789" + r.choice(["", ".", ".,", "-/", ":", " ", "%", "e+"])), 1, 5, 20, 100, 900),
        lambda: some(lambda: r.choice(["ă", "đ", "ng", "ế", "xyz", "12", "A.", "中", "ひ", "é"]), 30, 100, 700, 2500),
        lambda: r.choice(SAME) * min(r.choice([1, 7, 100, 1500]), longest),
        lambda: r.choice(OPEN) + " " + " ".join(r.choice(WORDS) for _ in range(r.randrange(6))),
        *[lambda: some(lambda: r.choice(WORDS) + r.choice([" ", " ", " ", "", "\n", ", ", ". ", "\t", "\u00a0", "\r\n"]), 1, 3, 10, 40, 150)] * 6,
    ])()


def is_sound(audio: np.ndarray) -> bool:
    return audio.dtype == np.float32 and audio.ndim == 1 and len(audio) > 0 and bool(np.isfinite(audio).all()) and np.abs(audio).max() <= 1


def jump(chunks: list[np.ndarray]) -> float:
    """How much louder the step from one chunk to the next is than the steps around it: a click."""
    audio, worst = np.concatenate(chunks), 0.0
    steps = np.abs(np.diff(audio))
    for at in np.cumsum([len(c) for c in chunks])[:-1]:
        around = np.concatenate([steps[max(at - 60, 0) : at - 1], steps[at : at + 60]])
        worst = max(worst, float(steps[at - 1] - 2 * around.max(initial=0)))
    return worst


def try_inputs(tts, seed: int, count: int, longest: int) -> None:
    r = random.Random(seed)
    for n in range(count):
        text = any_text(r, longest)
        how = {"voice": r.choice(tts.voices), "speed": r.choice([0.5, 1, 1, 2]), "pitch": r.choice([0, 0, -10, 10]), "breaths": r.random() < 0.2}
        try:
            assert is_sound(tts.speak(text, **how).samples)
            size = r.choice([1, 3, 20, 1000])
            live = tts.live(**how)
            chunks = [c for i in range(0, len(text), size) for c in live.feed(text[i : i + size])] + list(live.finish())
            assert all(map(is_sound, chunks)) and live.made == sum(map(len, chunks))
            assert not chunks or jump(chunks) < 0.05
            assert isinstance(live.heard(live.made // 2, tags=True), str)
            assert isinstance(normalize(text), str)
        except Exception as e:
            raise AssertionError(f"seed {seed}, input {n}: {text[:500]!r}") from e


def test_any_input(tts, capfd):
    try_inputs(tts, seed=2026, count=60, longest=30)
    assert capfd.readouterr() == ("", "")


@pytest.mark.long
@pytest.mark.parametrize("seed", range(8))
def test_any_input_for_long(tts, capfd, seed):
    try_inputs(tts, seed, count=150, longest=2500)
    assert capfd.readouterr() == ("", "")


@pytest.mark.parametrize("text", ["", " \n\t ", "😊😊", "...", "?!", "\0\x07", "\ud800", "()", "中文"])
def test_nothing_to_read_is_a_short_silence(tts, text):
    audio = tts.speak(text)
    assert audio.duration == 0.1 and not audio.samples.any()
    assert sum(map(len, tts.stream(text))) == 2400
    assert not list(tts.stream([text]))  # but an answer without words is no sound at all


@pytest.mark.parametrize("unit", ["a", "ă", "đ", "9", "1.", "1…", "A.", "中", "-", "(", "[", "\u0301", "a-", "Chào bạn. "])
def test_100_000_characters_without_a_space(tts, capfd, unit):
    """The first sound does not wait for the rest, and the rest takes time only for its length."""
    text = unit * (100_000 // len(unit))
    start = time.perf_counter()
    chunks = tts.stream(text)
    assert is_sound(next(chunks))
    if unit[0].isalnum() and unit != "中":  # else all has to be read to find that there is nothing to read
        assert time.perf_counter() - start < 1
    chunks.close()
    times = []
    for n in (2_000, 8_000):
        start = time.perf_counter()
        for _ in split_vi_text(text[:n], tts._engine.vocab_path):
            pass
        times.append(time.perf_counter() - start)
    assert times[1] < 12 * max(times[0], 0.05)
    assert capfd.readouterr() == ("", "")


@pytest.mark.parametrize("speak", ["speak", "stream", "astream", "live"])
@pytest.mark.parametrize(("wrong", "told"), [
    ({"voice": "nobody"}, "Unknown voice 'nobody'. Available: mai-anh, duc-tri"), ({"voice": 7}, "Unknown voice '7'"),
    ({"speed": 3}, "speed must be a number from 0.5 to 2, not 3"), ({"speed": "fast"}, "not 'fast'"), ({"speed": float("nan")}, "not nan"),
    ({"speed": None}, "not None"), ({"pitch": 11}, "pitch must be a number from -10 to 10"), ({"mood": "hungry"}, "no mood 'hungry'. Available"),
    ({"strength": 2}, "strength must be a number from 0 to 1.5"), ({"phrasing": "auto"}, "phrasing must be a number from 0 to 1 or None, not 'auto'"),
])
def test_mistakes_are_told_before_any_sound(tts, speak, wrong, told):
    """At the call, not at the first chunk."""
    with pytest.raises(ValueError) as error:
        getattr(tts, speak)(*([] if speak == "live" else ["Chào"]), **wrong)
    assert told in str(error.value)


@pytest.mark.parametrize("speak", ["speak", "stream", "astream"])
@pytest.mark.parametrize("text", [None, 5, b"Ch\xc3\xa0o", {"text": "Chào"}, object()])
def test_what_is_no_text(tts, speak, text):
    with pytest.raises(TypeError, match="string"):
        getattr(tts, speak)(text)


def test_numbers_of_numpy_are_numbers(tts):
    assert is_sound(tts.speak("Chào", speed=np.float32(1.5), pitch=np.int64(2)).samples)


def test_normalize_takes_a_string():
    with pytest.raises(TypeError, match="not bytes"):
        normalize(b"5kg")
    assert normalize("") == normalize("\ud800") == "" and normalize("**Dòng 1**\n\n- Dòng 2") == "dòng một.\ndòng hai."


def test_the_same_text_gives_the_same_sound(tts):
    text = "Hôm nay mình đi chợ mua 2kg cam. [cười] Vui quá, bạn ơi!"
    for how in ({}, {"breaths": True, "phrasing": None}, {"mood": tts.voice.moods[0]} if tts.voice.moods else {}):
        first, second = (tts.speak(text, **how).samples for _ in range(2))
        assert np.array_equal(first, second)
        streams = [np.concatenate(list(tts.stream(text, **how))) for _ in range(2)]
        assert np.array_equal(*streams) and len(streams[0]) == len(first)


if __name__ == "__main__":  # python tests/sdk/test_any_input.py SEED COUNT: look for trouble
    from vivut import ViVut

    try_inputs(ViVut(), int(sys.argv[1]), int(sys.argv[2]), 2500)
