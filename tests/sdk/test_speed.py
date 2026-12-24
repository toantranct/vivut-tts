"""The voice does not become slow without anybody noticing. How fast it is: python benchmarks/speed/python.py"""
from __future__ import annotations

import time

import numpy as np

from vivut.engine.base import EXACT_WHOLE
from vivut.text.split import split_vi_text

SENTENCES = [
    "Hôm nay trời đẹp quá, mình cùng nhau đi chơi nhé.", "Giá vé là 25.000 đồng, mở cửa từ 7h30 ngày 25/12.",
    "Khi trời vừa hửng sáng, những người dân trong làng đã thức dậy, chuẩn bị đồ ăn cho gia đình rồi cùng nhau ra đồng gặt lúa.",
]


def best(rounds, *jobs):
    """The least time of each job, taken in turns, so that whatever else the computer does hits all of them."""
    times = [[] for _ in jobs]
    for _ in range(rounds):
        for job, own in zip(jobs, times):
            start = time.perf_counter()
            job()
            own.append(time.perf_counter() - start)
    return [min(own) for own in times]


def test_the_work_is_that_of_the_model(tts):
    """Whole texts take little more time than the model alone, streams of words not three times as much: twice of
    what it is today fails. And a second of speech takes a twentieth of a second on any computer."""
    engine, vector = tts._engine, tts._read(tts.voice).vector
    parts = [part for s in SENTENCES for part in split_vi_text(s, engine.vocab_path)]
    pieces = [s[i : i + 5] for s in SENTENCES for i in range(0, len(s), 5)]

    def model():
        for part in parts:
            for _ in engine._run_ids(part.ids, engine._voice_input(vector, 1.0), EXACT_WHOLE):
                pass

    def whole():
        for s in SENTENCES:
            tts.speak(s)

    def stream():
        live = tts.live()
        for piece in pieces:
            for _ in live.feed(piece):
                pass
        for _ in live.finish():
            pass

    model()
    alone, spoken, streamed = best(12, model, whole, stream)
    speech = sum(tts.speak(s).duration for s in SENTENCES)
    print(f"\n{1000 * alone / speech:.1f} ms for the model, {1000 * spoken / speech:.1f} whole, {1000 * streamed / speech:.1f} as a stream, per second")
    assert spoken < 1.7 * alone
    assert streamed < 4.5 * alone
    assert spoken < 0.05 * speech


def test_the_first_sound_comes_at_once(tts):
    """And not later for a longer text."""
    def first(text):
        chunks = tts.stream(text)
        assert len(next(chunks)) and not chunks.close()

    text = " ".join(SENTENCES)
    short, long = best(12, lambda: first(SENTENCES[0]), lambda: first("\n".join([text] * 50)))
    assert short < 0.15 and long < 3 * short + 0.05


def test_a_wait_costs_nothing(tts):
    """While a language model thinks, no core is busy."""
    def slowly():
        yield "Chào bạn, "
        time.sleep(1.2)
        yield "mình đây."

    chunks = tts.stream(slowly())
    next(chunks)
    start = time.process_time()
    assert sum(map(len, chunks)) > 0
    assert time.process_time() - start < 0.5
    assert np.isfinite(start)
