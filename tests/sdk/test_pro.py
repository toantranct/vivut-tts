"""ViVút Pro in the hands of a program. A tiny model with random weights babbles here; the last tests want the real one."""
from __future__ import annotations

import asyncio
import inspect
import multiprocessing
import pickle
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as Thing

import numpy as np
import pytest
from around import our_threads, run_python, soon
from test_any_input import any_text, is_sound, jump

from vivut import Audio, ViVut, cli

MOODS = ("vui", "an-can", "buon", "ngac-nhien", "gap", "buc")
TEXT = "Chào bạn, hôm nay trời đẹp quá. Mình đi chơi nhé, see you at the station at 5 pm! Vé là 25.000 đồng thôi."


@pytest.fixture(scope="module")
def pro(tiny_pro):
    return ViVut(model=tiny_pro)


def spoken(audio):
    return " ".join(w.text for w in audio.words)


def words(text=TEXT, wait=0.0, then=None):
    for word in text.split(" "):
        time.sleep(wait)
        yield f"{word} "
    if then:
        raise then


def test_who_it_is(pro, tiny_pro):
    assert pro.edition == "pro" and repr(pro) == "ViVut(voice='bao-trang', edition='pro')" and pro.sample_rate == 24000
    assert [(v.id, v.name, v.gender, v.region, v.moods) for v in pro.voices] == [
        ("bao-trang", "Bảo Trang", "female", "north", MOODS), ("tien-dat", "Tiến Đạt", "male", "north", MOODS)]  # those of the tiny model
    expected = pro.speak("Chào bạn", voice="tien-dat", seed=1).samples
    for name in ("Tiến Đạt", "TIEN DAT", "tiendat", pro.voices[1]):
        np.testing.assert_array_equal(pro.speak("Chào bạn", voice=name, seed=1).samples, expected)
    other = pickle.loads(pickle.dumps(ViVut("tien-dat", model=tiny_pro, threads=2)))
    assert other.voice.id == "tien-dat" and other._arguments == {"model": tiny_pro, "threads": 2}


def test_what_both_editions_take():
    """The same call works with both, and what only one of them can do is told."""
    for name in ("speak", "stream", "astream", "live"):
        options = [n for n, p in inspect.signature(getattr(ViVut, name)).parameters.items() if p.kind is p.KEYWORD_ONLY]
        assert options == ["voice", "speed", "pitch", "phrasing", "breaths", "mood", "strength", "pace", "liveliness", "seed"]


def test_whole_text_and_stream_are_the_same_reading(pro):
    audio = pro.speak(TEXT, seed=5)
    assert is_sound(audio.samples) and spoken(audio) == TEXT
    chunks = list(pro.stream(TEXT, seed=5))
    assert len(chunks) > 5 and all(map(is_sound, chunks))
    np.testing.assert_allclose(np.concatenate(chunks), audio.samples, atol=0.02)
    np.testing.assert_array_equal(pro.speak([TEXT[:30], TEXT[30:]], seed=5).samples, audio.samples)
    np.testing.assert_array_equal(pro.speak(TEXT, seed=np.int64(5)).samples, audio.samples)

    async def main():
        return np.concatenate([c async for c in pro.astream(TEXT, seed=5)])

    np.testing.assert_allclose(asyncio.run(main()), audio.samples, atol=0.02)


def test_every_reading_is_another_one_unless_there_is_a_seed(pro):
    texts = [pro.speak(TEXT).samples.tobytes() for _ in range(3)]
    assert len(set(texts)) == 3 and len({pro.speak(TEXT, seed=1).samples.tobytes() for _ in range(3)}) == 1


def test_options_change_the_reading(pro):
    usual = pro.speak(TEXT, seed=2)
    assert pro.speak(TEXT, seed=2, speed=0.7).duration > 1.2 * usual.duration > 1.3 * pro.speak(TEXT, seed=2, speed=1.6).duration
    assert pro.speak(TEXT, seed=2, pitch=3).duration == usual.duration
    for how in ({"pace": 2}, {"liveliness": -2.5}):
        assert not np.array_equal(pro.speak(TEXT, seed=2, **how).samples, usual.samples)
    assert spoken(pro.speak(TEXT, seed=2, pace=-1, liveliness=1, speed=1.2, phrasing=0)) == TEXT


@pytest.mark.parametrize("speak", ["speak", "stream", "astream", "live"])
@pytest.mark.parametrize(("wrong", "told"), [
    ({"mood": "hungry"}, "The voice bao-trang has no mood 'hungry'. Available: vui, an-can"), ({"strength": 2}, "strength must be a number from 0 to 1.5"),
    ({"pace": 4}, "pace must be a number from -3 to 3"),
    ({"liveliness": "much"}, "liveliness must be a number"), ({"seed": 1.5}, "seed must be a whole number, 0 or more, or None, not 1.5"), ({"seed": -1}, "not -1"),
    ({"voice": "mai-anh"}, "Unknown voice 'mai-anh'. Available: bao-trang, tien-dat"), ({"speed": 3}, "speed must be a number from 0.5 to 2"),
])
def test_mistakes_are_told_before_any_sound(pro, speak, wrong, told):
    with pytest.raises(ValueError) as error:
        getattr(pro, speak)(*([] if speak == "live" else ["Chào"]), **wrong)
    assert told in str(error.value)


def test_what_the_light_edition_says_about_it(tts):
    for option in ("pace", "liveliness"):
        with pytest.raises(ValueError, match=f'Only ViVút Pro has a {option}: ViVut\\(edition="pro"\\)'):
            tts.speak("Chào", **{option: 1})
    with pytest.raises(ValueError, match="'bao-trang'. Available: mai-anh, duc-tri, kim-thanh, adam. That one belongs to ViVút Pro"):
        tts.speak("Chào", voice="bao-trang")
    np.testing.assert_array_equal(tts.speak("Chào", seed=1).samples, tts.speak("Chào", seed=2).samples)  # it has only one reading


def test_moods_as_in_the_light_edition(pro):
    def sound(text="Chào bạn nhé", **how):
        return pro.speak(text, seed=1, **how).samples

    usual, happy = sound(), sound(mood="vui")
    assert len(usual) != len(happy) or np.abs(usual - happy).max() > 0.01
    for same in (sound(mood="VUI"), sound(mood="happy"), sound("[vui] Chào bạn nhé"), sound("[vui] Chào bạn nhé", mood="buồn")):
        np.testing.assert_array_equal(same, happy)
    for same in (sound(mood="neutral"), sound(mood="vui", strength=0), sound("[bình thường] Chào bạn nhé", mood="vui")):
        np.testing.assert_array_equal(same, usual)
    np.testing.assert_allclose(np.concatenate(list(pro.stream("Chào bạn nhé", mood="vui", seed=1))), happy, atol=0.02)
    assert spoken(pro.speak("[gấp] Nhanh lên! [ân cần] Từ từ thôi. [buồn] Tiếc quá.")) == "Nhanh lên! Từ từ thôi. Tiếc quá."


def test_sounds_and_pauses(pro):
    text = "Vui quá! [cười] Đi thôi [nghỉ 1s] nào. [thở dài] Mệt [hắng giọng] rồi."
    audio, without = pro.speak(text, seed=1), pro.speak("Vui quá! Đi thôi nào. Mệt rồi.", seed=1)
    assert spoken(audio) == spoken(without) and audio.duration > without.duration + 1.4
    assert audio.words[4].start - audio.words[3].end == pytest.approx(1, abs=0.03)
    laughs = {pro.speak("[cười]", seed=n).duration for n in range(6)}
    assert len(laughs) == 3  # the takes that are neither slight nor loud, in turn
    assert spoken(pro.speak(iter(["Vui quá! [cư", "ời] Đi", " thôi nào."]), seed=1)) == "Vui quá! Đi thôi nào."


def test_the_voice_breathes_between_sentences(pro):
    """It pauses a little longer there. No word changes, and the same seed gives the same breaths."""
    text = " ".join([TEXT] * 6)
    usual, breathing = pro.speak(text, seed=3), pro.speak(text, seed=3, breaths=True)
    assert usual.duration < breathing.duration < 1.2 * usual.duration and spoken(breathing) == text
    for a, b in zip(usual.words, breathing.words):
        assert a.end - a.start == pytest.approx(b.end - b.start, abs=1e-6)
    np.testing.assert_array_equal(pro.speak(text, seed=3, breaths=True).samples, breathing.samples)


# What stands in square brackets is a tag or it is read, and that is the same question in both editions.
BRACKETS = [
    "[GẤP] Cần bán nhà ở Q.7.", "[A] Đáp án đúng là câu này.", "[Vui] là chính.", "[1] Một nguồn khác.", "[CƯỜI] Truyện ngắn hay.", "[NGHỈ] Cần người làm.",
    "Đi đâu [vui", "[a] Mục thứ nhất", "Xem [trang này](http://a.vn) đi bạn", "Theo tác giả [3], điều đó đúng [sic].", "[Hà Nội] Trời mưa to.\n[TP. HCM] Trời nắng.",
    "[vui] Chào [cười] bạn nhé.", "[Cười] Thôi đi.", "[PAUSE 2s] Ừ nhé.", "[Nghỉ 1s] Rồi đi.", "Chào [cười nhẹ] bạn nhé.", "[ngac_nhien] Ồ hay quá.", "[vui] Chào bạn. [GẤP] Bán nhà.",
    "[lạ] Nhé bạn [cười].", "[cười] [thở dài] Mệt quá.", "", "[GẤP]", "[cười]",
]


@pytest.mark.parametrize("text", BRACKETS)
def test_brackets_are_words_or_tags_as_in_the_light_edition(pro, tts, text):
    def said(voice, *how):
        out = []
        for options in how:
            out.append(spoken(voice.speak(text, **options)))
            out.append(spoken(voice.speak([text], **options)))  # it could still go on
            live = voice.live(**options)
            for i in range(0, len(text), 3):
                list(live.feed(text[i : i + 3]))
            list(live.finish())
            out.append(" ".join(w.text for w in live.words))
        return out

    ways = {}, {"mood": "vui"}, {"breaths": True}
    assert said(pro, *ways) == said(tts, *ways)
    stream, whole = (np.concatenate(list(x)) for x in (pro.stream(text, seed=1), [pro.speak(text, seed=1).samples]))
    np.testing.assert_allclose(stream, whole, atol=0.02)


def test_a_title_is_no_mood(pro):
    title = pro.speak("[GẤP] Cần bán nhà.", seed=1)
    assert spoken(title) == "[GẤP] Cần bán nhà." and title.words[0].end - title.words[0].start > 0.05
    assert len(title.samples) != len(pro.speak("[gấp] Cần bán nhà.", seed=1).samples)
    np.testing.assert_array_equal(title.samples, pro.speak("(GẤP) Cần bán nhà.", seed=1).samples)


def test_words_and_subtitles(pro, tmp_path):
    audio = pro.speak("Hẹn 7h30 ngày 15/3 nhé. I need 2 tickets, ChatGPT cũng đi [nghỉ 1s] luôn.", seed=4)
    assert spoken(audio) == "Hẹn 7h30 ngày 15/3 nhé. I need 2 tickets, ChatGPT cũng đi luôn."
    times = [t for w in audio.words for t in (w.start, w.end)]
    assert times == sorted(times) and times[0] >= 0 and times[-1] <= audio.duration
    assert audio.save(tmp_path / "a.srt").read_text("utf-8").count("-->") >= 2
    travelled = pickle.loads(pickle.dumps(audio))
    assert isinstance(travelled, Audio) and travelled.words == audio.words


def test_nothing_to_read_is_a_short_silence(pro):
    for text in ("", " \n", "...", "😊", "中文"):
        audio = pro.speak(text)
        assert audio.duration == 0.1 and not audio.samples.any() and sum(map(len, pro.stream(text))) == 2400
        assert not list(pro.stream([text]))


# While a language model is writing


def test_words_of_a_language_model_are_spoken_when_they_come(pro):
    start, first, live = time.monotonic(), None, []
    for chunk in pro.stream(words(wait=0.05), seed=1):
        first = first or time.monotonic() - start
        live.append(chunk)
    assert first < 0.75 * (time.monotonic() - start) and is_sound(np.concatenate(live)) and soon(lambda: not our_threads())


def test_the_stream_of_a_client(pro):
    pieces = [Thing(choices=[Thing(delta=Thing(content=w))]) for w in words()] + [Thing(choices=[])]
    assert sum(map(len, pro.stream(pieces, seed=1))) == pytest.approx(len(pro.speak([TEXT], seed=1).samples), rel=0.35)
    answer = Thing(choices=[Thing(message=Thing(content="**Chào** bạn"))])
    assert spoken(pro.speak(answer)) == "Chào bạn"


def test_errors_and_early_ends(pro):
    error = RuntimeError("connection reset")
    with pytest.raises(RuntimeError) as caught:
        list(pro.stream(words(then=error)))
    assert caught.value is error
    chunks = pro.stream(words())
    next(chunks)
    chunks.close()

    async def main():
        async def later():
            for w in words():
                await asyncio.sleep(0)
                yield w

        stream = pro.astream(later())
        assert is_sound(await anext(stream))
        await stream.aclose()

    asyncio.run(main())
    assert soon(lambda: not our_threads())


def test_live_tells_what_has_been_heard(pro):
    live = pro.live(voice="tien-dat", seed=3)
    audio = np.concatenate([*live.feed(TEXT[:60]), *live.pause(), *live.feed(TEXT[60:]), *live.finish()])
    assert live.made == len(audio) and live.heard(live.made) == TEXT and " ".join(w.text for w in live.words) == TEXT
    assert TEXT.startswith(live.heard(live.made // 2)) and 10 < len(live.heard(live.made // 2)) < 95


def test_any_input(pro, capfd):
    import random

    r = random.Random(2026)
    for n in range(60):
        text = any_text(r, 30)
        how = {"voice": r.choice(pro.voices), "speed": r.choice([0.5, 1, 2]), "pitch": r.choice([0, -5, 5]), "pace": r.choice([0, -3, 3]), "seed": n,
               "mood": r.choice(["", *MOODS]), "breaths": r.random() < 0.5}
        try:
            assert is_sound(pro.speak(text, **how).samples)
            live, size = pro.live(**how), r.choice([1, 3, 20, 1000])
            chunks = [c for i in range(0, len(text), size) for c in live.feed(text[i : i + size])] + list(live.finish())
            assert all(map(is_sound, chunks)) and live.made == sum(map(len, chunks)) and isinstance(live.words, list)
            assert not chunks or jump(chunks) < 0.2
            assert isinstance(live.heard(live.made // 2, tags=True), str)
        except Exception as e:
            raise AssertionError(f"input {n}: {text[:500]!r}") from e
    assert capfd.readouterr() == ("", "")


# Many at once


def test_threads_share_one_voice(pro):
    jobs = [(f"{TEXT} Số {i}.", {"voice": pro.voices[i % 2], "seed": i}) for i in range(24)]
    alone = [pro.speak(t, **how).samples for t, how in jobs]
    with ThreadPoolExecutor(12) as pool:
        together = list(pool.map(lambda job: pro.speak(job[0], **job[1]).samples, jobs))
    assert all(map(np.array_equal, alone, together))


def _in_a_child(tts, queue):
    queue.put(tts.speak("Chào bạn.", seed=1).samples)


@pytest.mark.parametrize("way", ["spawn", "fork"])
def test_other_processes(way, tiny_pro):
    if way not in multiprocessing.get_all_start_methods():
        pytest.skip(f"this system has no {way}")
    tts, context = ViVut(model=tiny_pro), multiprocessing.get_context(way)
    queue = context.Queue()
    child = context.Process(target=_in_a_child, args=(tts, queue))
    child.start()
    np.testing.assert_array_equal(queue.get(timeout=60), tts.speak("Chào bạn.", seed=1).samples)
    child.join(10)


def test_a_program_is_left_as_it_was(tiny_pro):
    """Nothing on the console, and no work after the last word."""
    done = run_python(f"""
import threading, time
from vivut import ViVut
tts = ViVut(model={str(tiny_pro)!r})
for chunk in tts.stream(w + " " for w in {TEXT!r}.split()): pass
tts.speak({TEXT!r})
time.sleep(0.2)
assert threading.active_count() == 1, threading.enumerate()
used = time.process_time(); time.sleep(1); assert time.process_time() - used < 0.1
""", "-W", "error")
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")


# The command


def test_the_command(tiny_pro, tmp_path, capsys):
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    for out in (a, b):
        assert cli.main([TEXT, "--model", str(tiny_pro), "-v", "tien-dat", "--seed", "7", "--pace", "0.5", "--liveliness", "1", "-o", str(out)]) == 0
    assert a.read_bytes() == b.read_bytes()
    capsys.readouterr()
    assert cli.main([TEXT, "--model", str(tiny_pro), "--mood", "vui", "-v", "tien-dat", "--seed", "7", "-o", str(a)]) == 0 and a.read_bytes() != b.read_bytes()
    capsys.readouterr()
    assert cli.main(["normalize", "I need 2 tickets", "--edition", "pro"]) == 0 and capsys.readouterr().out == "I need two tickets\n"


# The real model


@pytest.fixture(scope="module")
def real(real_pro):
    return ViVut(model=real_pro)


def test_real_voices(real):
    assert [v.id for v in real.voices] == ["bao-trang", "tien-dat", "kim-oanh", "gia-huy"]
    for voice in real.voices:
        audio = real.speak(TEXT, voice=voice, seed=1)
        assert 5 < audio.duration < 11 and spoken(audio) == TEXT
        loud = [float(np.sqrt(np.mean(audio.samples[int(w.start * 24000) : int(w.end * 24000)] ** 2))) for w in audio.words]
        assert min(loud) > 0.01  # there is a voice in every word


def test_the_pace_is_that_of_the_reader(real):
    """A step is about 4% of the time: with 3 a text takes 12% less, with -3 14% more."""
    def seconds(**how):
        return sum(real.speak(f"{TEXT} Hôm nay là ngày {i}.", seed=i, **how).duration for i in range(1, 9))

    assert seconds(pace=3) < 0.9 * seconds(pace=-3)


def test_the_real_reader_reads_live_text_like_whole_text(real):
    text = f"{TEXT} Chiều nay team mình có meeting về deadline của project mới, bạn nhớ mang theo laptop và bản in nhé."
    for seed in range(4):
        live, whole = real.live(seed=seed), real.live(seed=seed)
        parts = np.concatenate([a for w in text.split(" ") for a in live.feed(f"{w} ")] + list(live.finish()))
        assert len(parts) == pytest.approx(sum(map(len, whole.finish(text))), rel=0.12)
        assert " ".join(w.text for w in live.words) == text


def test_the_first_sound_comes_at_once(real):
    def first(text):
        start = time.perf_counter()
        chunks = real.stream(text)
        next(chunks)
        chunks.close()
        return time.perf_counter() - start

    assert min(first(TEXT) for _ in range(8)) < 0.15 and min(first("\n".join([TEXT] * 50)) for _ in range(5)) < 0.3
    assert not [t for t in threading.enumerate() if t.name.startswith("vivut")]
