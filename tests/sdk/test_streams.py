"""Streams that end early, fail, stall or come too slowly."""
from __future__ import annotations

import asyncio
import gc
import threading
import time

import numpy as np
import pytest
from around import our_threads, run_python, soon

from vivut.pieces import AHEAD, Reader

TEXT = "Chào bạn, hôm nay trời đẹp quá. Mình đi chơi nhé, rồi mình ăn phở. Sau đó về nhà nghỉ ngơi và đọc sách."


class Lost(Exception):
    """What a client raises when the connection is gone."""


def words(text=TEXT, wait=0.0, then=None):
    for word in text.split(" "):
        time.sleep(wait)
        yield f"{word} "
    if then:
        raise then


class Answer:
    """The answer of a server that stalls after some words until it is closed."""

    def __init__(self, *texts):
        self.texts, self.closed = texts, threading.Event()

    def __iter__(self):
        yield from self.texts
        self.closed.wait(20)

    def close(self):
        self.closed.set()


def test_a_stream_can_be_closed_early(tts):
    answer = Answer(*words())
    chunks = tts.stream(answer)
    next(chunks)
    assert our_threads() and not answer.closed.is_set()
    start = time.monotonic()
    chunks.close()
    assert answer.closed.is_set() and time.monotonic() - start < 0.5 and soon(lambda: not our_threads())
    assert next(chunks, None) is None


def test_a_loop_that_is_left_closes_the_stream(tts):
    answer = Answer(*words())
    for _ in tts.stream(answer):
        break
    gc.collect()
    assert answer.closed.is_set() and soon(lambda: not our_threads())


def test_a_stream_that_nobody_listens_to_reads_nothing(tts):
    read = []
    chunks = tts.stream(read.append(w) or w for w in words())
    time.sleep(0.1)
    assert not read and not our_threads()
    chunks.close()


def test_the_error_of_the_source_comes_after_what_was_said(tts):
    error = Lost("connection reset")
    chunks = []
    with pytest.raises(Lost) as caught:
        for chunk in tts.stream(words(then=error)):
            chunks.append(chunk)
    assert caught.value is error
    np.testing.assert_allclose(np.concatenate(chunks), tts.speak([TEXT]).samples, atol=0.02)
    assert soon(lambda: not our_threads())
    with pytest.raises(Lost):
        tts.speak(words(then=error))


def test_a_source_of_something_else_is_told_at_the_first_chunk(tts):
    with pytest.raises(TypeError, match="no text that ViVut knows in a piece of type int"):
        next(tts.stream([1, 2, 3]))


def test_slow_words_are_spoken_when_they_come(tts):
    """Long before the last of them. On a slow computer the voice may hurry or pause, so it is not always the same sound."""
    start, first, length = time.monotonic(), None, 0
    for chunk in tts.stream(words(wait=0.06)):
        first = first or time.monotonic() - start
        length += len(chunk)
    assert first < (time.monotonic() - start) / 2
    assert abs(length - len(tts.speak([TEXT]).samples)) < 1.5 * tts.sample_rate


def test_a_stalled_source_gets_a_pause_and_then_the_rest(tts):
    def source():
        yield "Chào bạn, mình đang xem "
        time.sleep(1.5)
        yield "lại đơn hàng của bạn."

    times, chunks, start = [], [], time.monotonic()
    for chunk in tts.stream(source()):
        times.append(time.monotonic() - start)
        chunks.append(chunk)
    assert times[0] < 1 < times[-1]  # what is there is said without waiting for more
    assert sum(map(len, chunks)) > 0.9 * len(tts.speak("Chào bạn, mình đang xem lại đơn hàng của bạn.").samples)


def test_closing_while_the_source_stalls(tts):
    """From another thread, as a program does it when its user interrupts."""
    answer, got = Answer("Chào bạn, mình nghe đây. "), []
    live = tts.live()
    chunks = tts.stream(answer)

    def listen():
        got.extend(chunks)

    thread = threading.Thread(target=listen)
    thread.start()
    assert soon(lambda: got)
    answer.close()
    thread.join(2)
    assert not thread.is_alive() and got and soon(lambda: not our_threads())
    assert live.made == 0


def test_many_streams_that_are_left_leave_nothing(tts):
    before = threading.active_count()
    for _ in range(50):
        chunks = tts.stream(words())
        next(chunks)
        del chunks
    assert soon(lambda: threading.active_count() <= before)


# asyncio


async def later(text=TEXT, wait=0.0, then=None, closed=None):
    try:
        for word in text.split(" "):
            await asyncio.sleep(wait)
            yield f"{word} "
        if then:
            raise then
    finally:
        if closed is not None:
            closed.append(True)


def test_astream_is_the_same_sound(tts):
    async def main():
        async def call():  # an asynchronous client without its "await"
            return later()

        whole = tts.speak([TEXT]).samples
        for source in (TEXT, words(), later(), call(), [TEXT]):
            chunks = [c async for c in tts.astream(source)]
            np.testing.assert_allclose(np.concatenate(chunks), whole, atol=0.02)
        assert soon(lambda: not our_threads())

    asyncio.run(main())


def test_astream_does_not_hold_up_the_loop(tts):
    async def main():
        longest, last, running = 0.0, time.perf_counter(), True

        async def heart():
            nonlocal longest, last
            while running:
                await asyncio.sleep(0.001)
                now = time.perf_counter()
                longest, last = max(longest, now - last), now

        beat = asyncio.create_task(heart())
        async for _ in tts.astream(TEXT * 5):
            pass
        running = False
        await beat
        return longest

    assert asyncio.run(main()) < 0.2


def test_astream_can_be_cancelled(tts):
    async def main():
        closed = []

        async def listen():
            async for _ in tts.astream(later(wait=0.1, closed=closed)):
                pass

        task = asyncio.create_task(listen())
        await asyncio.sleep(0.3)
        task.cancel()
        start = time.monotonic()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert closed and time.monotonic() - start < 5
        assert len(asyncio.all_tasks()) == 1

        chunks = tts.astream(later(closed=closed))
        await anext(chunks)
        await chunks.aclose()
        assert len(closed) == 2

    asyncio.run(main())
    assert soon(lambda: not our_threads())


def test_astream_raises_the_error_of_the_source(tts):
    async def main():
        error, n = Lost("connection reset"), 0
        with pytest.raises(Lost) as caught:
            async for chunk in tts.astream(later(then=error)):
                n += len(chunk)
        assert caught.value is error and n > 24000

    asyncio.run(main())


def test_astream_that_is_forgotten_does_not_hang_the_program(tts):
    async def main():
        chunks = tts.astream(later(wait=0.01))
        await anext(chunks)  # and asyncio.run() ends

    start = time.monotonic()
    asyncio.run(main())
    assert time.monotonic() - start < 3 and soon(lambda: not our_threads())


def test_the_listener_can_ask_what_has_been_said(tts):
    live = tts.live()
    audio = np.concatenate([*live.feed(TEXT[:60]), *live.finish(TEXT[60:])])
    assert live.made == len(audio) and live.heard(live.made) == TEXT
    assert TEXT.startswith(live.heard(live.made // 2)) and 20 < len(live.heard(live.made // 2)) < 80


def test_a_program_can_end_in_the_middle_of_a_stream():
    """No thread of ours holds it up, not even one that waits for a text that never comes."""
    code = """
import asyncio, sys, threading, time
from vivut import ViVut
tts = ViVut()
async def never():
    yield "Chào bạn, mình nghe đây. "
    await asyncio.sleep(1000)
async def listen():
    async for chunk in tts.astream(never()): print(len(chunk) > 0, flush=True)
def stuck():
    yield "Chào bạn, mình nghe đây. "
    time.sleep(1000)
loop = asyncio.new_event_loop()
task = loop.create_task(listen())
loop.call_later(1, loop.stop)
loop.run_forever()                       # stopped, with the task still waiting
chunks = tts.stream(stuck()); next(chunks)  # and never closed
"""
    start = time.monotonic()
    done = run_python(code)
    assert "True" in done.stdout and done.returncode == 0 and time.monotonic() - start < 30


# Sources that are faster than the voice


def test_a_source_without_an_end_is_heard_at_once(tts):
    """Such as a program that reads the news. It is read as far as the voice needs it."""
    read = []

    def news():
        while True:
            read.append(1)
            yield "Xin chào các bạn, hôm nay trời đẹp. "

    async def later_news():
        for piece in news():
            yield piece

    most = AHEAD // len(next(news())) + 200
    stream = tts.stream(news())
    for _ in range(50):
        assert len(next(stream)) and len(read) < most
    stream.close()
    assert soon(lambda: not our_threads())

    async def listen(source):
        stream = tts.astream(source)
        for _ in range(20):
            assert len(await stream.__anext__())
        await stream.aclose()

    for source in (news(), later_news()):
        read.clear()
        asyncio.run(asyncio.wait_for(listen(source), 60))
        assert len(read) < most and soon(lambda: not our_threads())


def test_a_book_in_one_piece_is_heard_at_once(tts):
    live, reader = tts.live(), Reader([TEXT * 5000])
    assert len(next(live.follow(reader, lambda: 0))) and len(live._text) < 10_000
    reader.stop()
