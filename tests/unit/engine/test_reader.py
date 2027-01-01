"""The reader and the mouth of ViVút Pro: units, the score that grows, and the networks, here tiny ones with random weights."""
from __future__ import annotations

import json
import threading

import numpy as np
import pytest

pytest.importorskip("sea_g2p")

from vivut.engine import reader as module  # noqa: E402
from vivut.engine.live_reader import LiveReader  # noqa: E402
from vivut.engine.reader import (  # noqa: E402
    BOUNDARY,
    LEAST_PAUSE,
    SHORT_STOP,
    VOICED,
    VOICELESS,
    Alphabet,
    ReaderBackend,
    Reading,
    Score,
    find_graph,
    part_of,
    pitch_features,
    spelled,
    to_units,
    word_rows,
)
from vivut.engine.style import Style  # noqa: E402
from vivut.text.textnorm_vi import VI_TOKEN_IDS, build_vi_vocab  # noqa: E402

VOCAB = build_vi_vocab(dict(zip(
    " ;:,.!?—…ˈˌAIOTWYabcdefhijklmnopstuvwxyzæðŋɑɔəɛɜɡɣɪɲɹʃʊʌʒʤʧθᵊ", (i for i in range(1, 178) if i not in VI_TOKEN_IDS.values()))))
ALPHABET = Alphabet(VOCAB, [VOCAB[t] for t in ("t̪", "t", "k", "-t", "-k", "s")])
NAMES = {i: t for t, i in VOCAB.items()}
REACH = (17, 8)


TOKENS = ("t̪", "w", "<huyen>", "aː", "-n", " ", "ˈ", "t", "i", "m", ",", "ɗ", "<ngang>", "i", " ", "w", "<sac>", "aː", ".")


def ids(*tokens: str, vocab=VOCAB) -> list[int]:
    return [0, *(vocab[t] for t in tokens), 0]


SENTENCE = ids(*TOKENS)


# Units


def test_units_of_a_sentence():
    u = to_units(SENTENCE, ALPHABET)
    assert [NAMES.get(i, "") for i in u.tok] == ["", *"t̪|w|aː|-n| |ˈ|t|i|m|,|ɗ|i| |w|aː|.".split("|"), ""]
    assert u.role.tolist() == [0, 1, 2, 3, 4, 0, 5, 5, 5, 5, 0, 1, 3, 0, 1, 3, 0, 0]  # a first "w" is an onset
    assert u.start.tolist() == [1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1]
    assert u.word.tolist() == [-1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, -1]
    huyen, sac = ALPHABET.tones[VOCAB["<huyen>"]], ALPHABET.tones[VOCAB["<sac>"]]
    assert u.tone[1:5].tolist() == [huyen] * 4 and u.tone[14:16].tolist() == [sac] * 2 and not u.tone[5:11].any()
    assert u.kind.tolist() == [
        VOICELESS, VOICELESS, VOICED, VOICED, VOICED, BOUNDARY, VOICED, VOICELESS, VOICED, VOICED, BOUNDARY,
        VOICED, VOICED, BOUNDARY, VOICED, VOICED, BOUNDARY, VOICELESS,
    ]
    assert u.tones[3] == [VOCAB["<huyen>"]] and sum(map(len, u.tones)) == 3


def test_a_sentence_that_goes_on_has_no_end_yet():
    whole, begun = to_units(SENTENCE, ALPHABET), to_units([*SENTENCE[:15], VOCAB[" "]], ALPHABET, closed=False)
    assert begun.word.max() == 2 and begun.word[-1] == 2 and begun.kind[-1] == BOUNDARY
    for a, b in zip(whole[:6], begun[:6]):
        assert a[: len(b)].tolist() == b.tolist()


def test_long_sentences_are_cut_at_a_mark():
    word, space, comma = [VOCAB[t] for t in ("ɗ", "<ngang>", "i")], VOCAB[" "], VOCAB[","]  # 3 units with its boundary
    line = [0, *[t for i in range(230) for t in (*word, comma if i in (30, 60, 95) else space)][:-1], 0]
    cuts = [0]
    while cuts[-1] < 230:
        cuts.append(part_of(line, ALPHABET, cuts[-1]))
    assert cuts == [0, 96, 196, 230]  # after a comma, after 300 units, the rest
    assert part_of(line, ALPHABET, 0, least=97) == 100  # that comma has been read already
    assert part_of(SENTENCE, ALPHABET) == 4 and part_of([0, comma, 0], ALPHABET) == 0


def test_rows_and_spelling_of_words():
    assert word_rows("a", 16384)[0] == 1 + 0xE40C292C % 16383  # FNV-1a
    rows = {word_rows(w, 50) for w in ("a", "à", "team", "Team")}
    assert len(rows) == 4 and all(0 < x < 50 for r in rows for x in r)
    assert spelled(["Chào", "team,", "“Vâng”", "I'm", "-", "e-mail"]) == ["chào", "team", "vâng", "i'm", "e", "mail"]


# The score


def scored(u, lengths, points, english=0, speed=1.0, higher=0.0, wider=1.0) -> Score:
    score = Score(ALPHABET, english, REACH)
    score.speed, score.higher, score.wider = speed, higher, wider
    score.know(u, True)
    for i, n in enumerate(lengths):
        score.add(int(n), points[i][: min(n, 6) * (u.kind[i] == VOICED)])
    return score


def test_what_the_mouth_gets():
    u, points = to_units(SENTENCE, ALPHABET), np.arange(18 * 6).reshape(18, 6) / 10.0
    lengths = [5, 4, 3, 8, 6, 0, 1, 2, 3, 4, 0, 5, 6, 9, 5, 7, 0, 10]
    s = scored(u, lengths, points)
    want = [*SENTENCE]
    want[11], want[15] = VOCAB[" "], VOCAB[","]  # the voice reads over this comma, and pauses there
    assert s.complete and s.tokens == want and s.frames == sum(s.lengths) == s.ends[-1]
    assert s.lengths[3] == s.lengths[13] == 1 and s.lengths[4] == 8  # a tone lasts for one frame
    assert s.lengths[6] == s.lengths[11] == 1 and s.lengths[15] == 9 and s.lengths[19:] == [1, 10]
    assert s.word_ends == [7, 12, 16, 20]
    # Points in the middle of equal parts of their sound, straight lines between them.
    begin = s.ends[3]
    semitones = np.interp(np.arange(begin + 1, begin + 7) + 0.5, begin + 8 * (np.arange(6) + 0.5) / 6, points[3])
    np.testing.assert_allclose(s.melody(0, s.frames, True)[begin + 1 : begin + 7, 0], semitones / 6, rtol=1e-6)
    # Words without tones have tokens of their own; faster is shorter; higher is 2 semitones more everywhere.
    other = scored(u, lengths, points, english=179)
    assert [b - a for a, b in zip(s.tokens, other.tokens)] == [179 * (7 <= i < 11) for i in range(21)]
    assert scored(u, lengths, points, speed=2.0).frames < 0.7 * s.frames
    np.testing.assert_allclose(scored(u, lengths, points, higher=2, wider=0.5).pitch, np.array(s.pitch) / 2 + 2)
    silent = scored(to_units(ids("s"), ALPHABET), [3, 4, 0, 2], points)
    assert not silent.melody(0, silent.frames, True).any()  # nothing to sing: the middle of the voice


def test_stops_and_pauses():
    """What stands after the words of "a b, c." for the length of a boundary."""
    def said(*lengths, unmarked=False):
        u = to_units(ids("a", " ", "b", ",", "i") if unmarked else ids("a", " ", "b", ",", "i", "."), ALPHABET)
        s = scored(u, [1, 2, lengths[0], 2, lengths[1], 2, lengths[2], 1], np.zeros((8, 6)))
        return [(NAMES[t], n) for t, n in zip(s.tokens, s.lengths) if t and NAMES[t] not in "abi"]

    assert said(0, 0, 0) == [(" ", 1), (" ", 1), (".", 1)]
    assert said(3, 3, 3) == [(" ", 3), (",", 3), (".", 3)]  # a short stop without a mark is no pause
    assert said(SHORT_STOP - 1, 0, 9) == [(" ", SHORT_STOP - 1), (" ", 1), (".", 9)]
    assert said(SHORT_STOP, 9, 0) == [(",", SHORT_STOP), (",", 9), (".", 1)]
    assert said(0, 0, 0, unmarked=True) == [(" ", 1), (" ", 1)] and said(0, 0, 3, unmarked=True) == [(" ", 1), (" ", 1), (",", 3)]


def test_pitch_features():
    semitones = np.array([0, 3, 6, -6, -60, 60, 12, 0.0])
    z = np.array([0, 0.5, 1, -1, -3, 3, 2, 0])
    slope = [0, 0, -3, 3, 1.5, 1.5, 0, 0]  # 1.5 times what comes in four frames, at most 3; none at the ends
    np.testing.assert_allclose(pitch_features(semitones), np.stack([z, z * z / 2, slope], 1))


def test_a_chunk_never_changes_later():
    """However much of the sentence is known, and whether it waits for a whole chunk or takes what is certain."""
    rng = np.random.default_rng(0)
    line = [0, *SENTENCE[1:-2] * 4, *SENTENCE[1:]]
    u, words = to_units(line, ALPHABET), ALPHABET.words(line)
    for turn in range(40):
        n = len(u.tok)
        lengths = np.where(u.kind == BOUNDARY, rng.integers(1, 30, n) * (rng.random(n) < 0.3), rng.integers(1, 20, n))
        points = rng.normal(0, 4, (n, 6))
        whole = scored(u, lengths, points)
        score, early, first, frames = Score(ALPHABET, 0, REACH), 0, 0, int(rng.integers(1, 40))
        known = 0
        for i in range(n):
            if i >= known:  # two or three words more
                w = min(int(u.word[max(i - 1, 0)]) + int(rng.integers(3, 5)), len(words))
                units = u if w == len(words) else to_units([*line[: words[w - 1][1]], VOCAB[" "]], ALPHABET, closed=False)
                score.know(units, w == len(words))
                known = n if w == len(words) else int(np.flatnonzero(u.word == w - 2)[-1]) + 1
            score.add(int(lengths[i]), points[i][: min(lengths[i], 6) * (u.kind[i] == VOICED)])
            while chunk := score.chunk(frames, 5 if turn % 2 else None):
                early += not score.complete
                stop = first + chunk.spoken
                begin, end = whole.ends[first - 1] if first else 0, whole.ends[stop - 1]
                need = min(end + REACH[0], whole.frames)
                assert end - begin >= (min(frames, 5) if turn % 2 else frames) or stop == len(whole.tokens)
                np.testing.assert_array_equal(chunk.pitch, whole.melody(0, whole.frames, True)[begin:need])
                # All tokens up to the frame ``need``, with their lengths, and eight more.
                seen = next(k for k, e in enumerate(whole.ends) if e >= need) + 1
                assert chunk.tokens == whole.tokens[first : seen + REACH[1]] and chunk.lengths[: seen - first] == whole.lengths[first:seen]
                first = stop
        assert first == len(whole.tokens) and early > 2


def test_a_stop_gives_away_all_that_was_read():
    u = to_units(SENTENCE, ALPHABET)
    score = Score(ALPHABET, 0, REACH)
    score.know(u, True)
    for i, n in enumerate([5, 4, 3, 8, 6, 30]):
        score.add(n, np.zeros(n if u.kind[i] == VOICED else 0)[:6], most=12 if i == 5 else None)
    assert score.chunk(1000) is None
    chunk = score.chunk(0, stop=True)
    assert chunk.spoken == len(chunk.tokens) == 7 and chunk.lengths == [5, 4, 3, 1, 8, 6, 12] and len(chunk.pitch) == sum(chunk.lengths)
    assert NAMES[chunk.tokens[-1]] == "," and score.words_spoken == 1 and score.chunk(0, stop=True) is None


# The networks


@pytest.fixture(scope="module")
def backend(tiny_pro):
    return ReaderBackend(tiny_pro)


TEXTS = {
    "word": "Ừ", "short": "Chào bạn!", "sentences": "Trời đẹp quá, mình đi chơi nhé! Bạn có rảnh không?\n\nTám giờ nhé.",
    "mixed": "Chiều nay team mình có meeting, see you there nhé.", "english": "Could I have the bill, please? I am completely worn out.",
    "long": "Khi trời vừa hửng sáng, những người dân trong làng đã thức dậy " * 12 + "rồi.", "endless": "đi mãi " * 150, "no word": "a" * 700,
}


def say(backend, text, voice="tiendat", **how):
    return np.concatenate(list(LiveReader(backend, voice, markdown=False, whole=True, **how).finish(text)))


@pytest.mark.parametrize("text", TEXTS.values(), ids=TEXTS)
def test_a_stream_is_the_whole_sound(backend, text):
    whole = say(backend, text, seed=3)
    pieces = list(backend.stream(text, "tiendat", seed=3))
    assert whole.dtype == np.float32 and np.isfinite(whole).all() and np.abs(whole).max() > 0.01
    assert len(whole) > 0.01 * len(text) * backend.sample_rate and all(len(p) for p in pieces)
    np.testing.assert_allclose(np.concatenate(pieces), whole, atol=0.02)
    if len(text) > 40:
        assert len(pieces) > 3 and len(pieces[0]) < len(whole) / 2


def test_a_reading_that_grows_keeps_its_random_numbers(backend):
    """The same luck for every unit, however often the sentence was looked at."""
    a = backend.alphabet
    line = ids(*TOKENS, vocab=a.vocab)
    words = a.words(line)
    once, twice = (Reading(backend, "tiendat", backend.wish("tiendat"), np.random.default_rng(5)) for _ in range(2))
    once.know(line, [], True)
    for n in (1, 3):
        twice.know([*line[: words[n - 1][1]], a.space], [], False)
    twice.know(line, [], True)
    np.testing.assert_array_equal(once._noise, twice._noise)
    np.testing.assert_array_equal(np.concatenate(list(once.all())), np.concatenate(list(twice.all())))


def test_boundaries_are_drawn_with_the_unit_after_them(backend, monkeypatch):
    drawn = []
    run = module.Drawer._run
    monkeypatch.setattr(module.Drawer, "_run", lambda self, at, rows, kinds, noise: drawn.append((at, len(kinds))) or run(self, at, rows, kinds, noise))
    stream = backend.stream(TEXTS["long"], "tiendat", seed=1)
    next(stream)
    assert 3 < drawn[-1][0] < 40  # of about 200: the first sound needs only the first units
    list(stream)
    pairs = [at for at, n in drawn if n == 2]
    again = [at for at in pairs if (at, 1) in drawn]
    assert 0 < len(again) < len(pairs)  # those that are pauses after all


def test_the_seed_and_the_wishes_decide(backend):
    text = TEXTS["mixed"]
    first = say(backend, text, seed=1)
    np.testing.assert_array_equal(first, say(backend, text, seed=1))
    for other in (say(backend, text, seed=2), say(backend, text), say(backend, text, seed=1, pace=1.0), say(backend, text, seed=1, liveliness=-3.0)):
        assert len(other) != len(first) or np.abs(other - first).max() > 0.01
    assert len(say(backend, text, seed=1, speed=2.0)) < 0.8 * len(first)
    assert len(higher := say(backend, text, seed=1, pitch=4)) == len(first) and np.abs(higher - first).max() > 0.01


def test_what_a_mood_asks_for(backend, monkeypatch):
    """The reader is asked in its own steps for what moods.json has in natural units, and what it cannot do is done to what it has read."""
    monkeypatch.setitem(backend.about, "knob_effect", [None, None, [0.05, 0.1, 0.5, 0.2]])
    monkeypatch.setitem(backend.moods, "vui", {"pace": 0.1, "lively": -0.05, "height": 1.0, "rest": 0.3, "colour": [0.1, 0, 0, 0, 0, -0.2]})
    plain = backend.wish("tiendat")
    assert plain.knobs == (0,) * 8 and plain[1:4] == (1, 0, 1) and not plain.colour.any()
    happy = backend.wish("tiendat", mood="vui")
    np.testing.assert_allclose([*happy.knobs, *happy[1:4]], [2, -0.5, 2, 1.5, 1, 1, 1, 1, 1, 0, 1])
    np.testing.assert_allclose(happy.colour, [[0.1, 0, 0, 0, 0, -0.2]], rtol=1e-6)
    half = backend.wish("tiendat", 0.5, -1, 2, "vui", 0.5)  # together with what a program asks for
    np.testing.assert_allclose([*half.knobs[:4], *half[1:4]], [1.5, -1.25, 1, 0.75, 1, 2, 1])
    monkeypatch.setitem(backend.moods, "vui", {"pace": 0.35, "lively": -0.5, "height": 5.0, "rest": 0.9, "colour": [0] * 6})
    strong = backend.wish("tiendat", mood="vui")
    np.testing.assert_allclose([*strong.knobs[:4], *strong[1:4]], [3, -3, 3, 3, np.exp(0.2), 3.5, np.exp(-0.2)])
    monkeypatch.delitem(backend.about, "knob_effect")  # then a step is a standard deviation
    np.testing.assert_allclose(backend.wish("tiendat", mood="vui", strength=0.1).knobs[:2], [0.35, -0.2])


def test_moods_are_heard(backend):
    text = TEXTS["mixed"]
    usual, happy = (say(backend, text, seed=1, style=Style(mood)) for mood in ("", "vui"))
    assert len(usual) != len(happy) or np.abs(usual - happy).max() > 0.01
    np.testing.assert_array_equal(happy, say(backend, f"[vui] {text}", seed=1))
    np.testing.assert_array_equal(usual, say(backend, text, seed=1, style=Style("vui", 0)))


def test_the_colour_reaches_the_mouth(backend):
    """The same lengths and pitch in another colour. Without one, the mouth is not told of it."""
    plain, bright = backend.wish("tiendat"), np.array([[-0.1, -0.15, 0, 0, 0, 0]], np.float32)
    sounds = []
    for wish in (plain, plain._replace(colour=bright), plain._replace(colour=0 * bright)):
        reading = Reading(backend, "tiendat", wish, np.random.default_rng(2))
        reading.know(ids(*TOKENS, vocab=backend.alphabet.vocab), [], True)
        sounds.append(np.concatenate(list(reading.all())))
    assert len(sounds[0]) == len(sounds[1]) and np.abs(sounds[0] - sounds[1]).max() > 1e-3
    np.testing.assert_array_equal(sounds[0], sounds[2])


def test_a_model_without_moods_and_sounds(tiny_pro, tmp_path):
    import shutil

    shutil.copytree(tiny_pro, tmp_path / "m")
    (tmp_path / "m/moods.json").unlink()
    (tmp_path / "m/voices/sounds.npz").unlink()
    simple = ReaderBackend(tmp_path / "m")
    assert not simple.moods and not simple.voices["tiendat"].recordings
    live = LiveReader(simple, "tiendat", seed=1)
    list(live.finish("[vui] Chào bạn! [cười] Đi chơi nhé."))
    assert live.heard(live.made, tags=True) == "Chào bạn! Đi chơi nhé."


def test_a_pause_that_has_to_be_there_is_there(backend):
    """Whatever the reader would have drawn, and it knows of it afterwards."""
    lengths = []
    for seed in range(12):
        reading = Reading(backend, "tiendat", backend.wish("tiendat"), np.random.default_rng(seed))
        reading.know(ids(*TOKENS, vocab=backend.alphabet.vocab), [], True)
        while reading.score.done < 5:
            reading.draw(5)
        before = reading._drawer._memory()[0]
        reading.draw_pause()
        assert np.abs(reading._drawer._memory()[0] - before).max() > 0
        lengths.append(reading.score.lengths[-1])
        assert reading.score.tokens[-1] == backend.alphabet.comma and reading.pauses
        settings = {k: float(reading._drawer._values[k]) for k in ("least", "top")}
        assert settings == pytest.approx({k: backend.about["draw"][k] for k in settings})
    assert min(lengths) >= LEAST_PAUSE and len(set(lengths)) > 3


def test_without_pauses_the_reader_knows_that_there_was_none(backend):
    """A pause that is not made must not be in its memory either."""
    units = to_units(ids(*TOKENS, vocab=backend.alphabet.vocab), backend.alphabet)
    rows, no_pause = backend.encode(units, [], "tiendat", backend.wish("tiendat").knobs)
    drawer, noise = backend.drawer(no_pause, 40), np.full((1, backend.noise), 0.99999, np.float32)
    drawer._values["least"][...], drawer._values["top"][...] = 0.0, 1.0  # so that this luck gives a pause
    (length, _), = drawer.quiet(0, rows[5:6], units.kind[5:6], noise, 1.0)
    assert length > 0 and np.abs(drawer._values["said"][0, 0] - no_pause[0]).max() > 1e-4
    (length, _), = drawer.quiet(0, rows[5:6], units.kind[5:6], noise, 0.5)
    assert length == 0
    np.testing.assert_array_equal(drawer._values["said"][0, 0], no_pause[0])


def test_words_decide_too(backend, monkeypatch):
    """The reader gets the rows of every word in its table, or none if nobody knows which is which."""
    asked, session = [], backend._encoder._session

    class Spy:
        def run(self, names, feed):
            asked.append(feed)
            return session.run(names, feed)

    monkeypatch.setattr(backend._encoder, "_session", Spy())
    say(backend, "Chào team nhé.", seed=0)
    rows, wanted = asked[0]["words"].tolist(), [list(word_rows(w, 50)) for w in ("chào", "team", "nhé")]
    assert rows[0] == rows[-1] == [0, 0] and [r for i, r in enumerate(rows[1:-1]) if i == 0 or r != rows[i]] == wanted
    backend.encode(to_units(ids(*TOKENS, vocab=backend.alphabet.vocab), backend.alphabet), [], "tiendat", backend.wish("tiendat").knobs)
    assert not asked[1]["words"].any()


def test_many_threads_give_the_sound_of_one(backend):
    texts = [f"{TEXTS['mixed']} Số {i}." for i in range(12)]
    alone, together = [say(backend, t, seed=i) for i, t in enumerate(texts)], [None] * 12

    def run(i):
        together[i] = say(backend, texts[i], seed=i)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for a, b in zip(alone, together):
        np.testing.assert_array_equal(a, b)


def test_the_states_of_silence_stay_silent(backend):
    states = backend.silence()
    with pytest.raises(ValueError, match="read-only"):
        next(iter(states.values()))[...] = 1


def test_a_folder_that_lacks_something(tiny_pro, tmp_path):
    for name in ("reader.json", "mouth.json", "vocab.json"):
        (tmp_path / name).write_bytes((tiny_pro / name).read_bytes())
    with pytest.raises(FileNotFoundError, match="baotrang.bin"):
        ReaderBackend(tmp_path)
    with pytest.raises(FileNotFoundError, match="not a usable model directory: no mouth.onnx"):
        find_graph(tmp_path, "mouth")
    for name in ("mouth.onnx", "mouth_int8.onnx", "reader_step.onnx", "reader_step_int8.onnx"):
        (tmp_path / name).write_bytes(b"")
    assert [find_graph(tmp_path, n).name for n in ("mouth", "reader_step")] == ["mouth.onnx", "reader_step_int8.onnx"]


def test_an_old_onnx_runtime_is_refused(tiny_pro, monkeypatch):
    """1.18 gives other lengths without an error. 1.20.0, 1.23.2 and 1.24.4 have been tried by hand, and are right."""
    import onnxruntime

    for version, fits in (("1.18.0", False), ("1.19.2", False), ("1.20.0", True), ("2.0.0rc1", True)):
        monkeypatch.setattr(onnxruntime, "__version__", version)
        if fits:
            ReaderBackend(tiny_pro)
        else:
            with pytest.raises(RuntimeError, match=f"needs ONNX Runtime 1.20 or later, and this is {version}: pip install -U onnxruntime"):
                ReaderBackend(tiny_pro)


def test_the_voices_are_those_that_both_know(tiny_pro, tmp_path):
    import shutil

    shutil.copytree(tiny_pro, tmp_path / "m")
    path = tmp_path / "m" / "reader.json"
    about = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**about, "voices": ["old", None, "tiendat"]}), encoding="utf-8")
    assert list(ReaderBackend(tmp_path / "m").voices) == ["tiendat"]


def test_two_voices_are_faster_by_themselves(backend, monkeypatch):
    """Their teacher reads slowly. What the knob has no room for is done to what was read, and the others stay as they were."""
    from vivut.engine import reader
    from vivut.voices import PRO

    assert set(reader.HURRY) == {name for name, (_, _, region) in PRO.items() if region == "south"}
    monkeypatch.setattr(reader, "HURRY", {"tiendat": 2.5})  # the small model has no voices of the South
    for voice, hurry in (("tiendat", 2.5), ("baotrang", 0.0)):
        usual, fastest, slowest = (backend.wish(voice, pace) for pace in (0.0, 3.0, -3.0))
        assert (usual.knobs[0], fastest.knobs[0], slowest.knobs[0]) == (hurry, 3.0, hurry - 3.0)
        assert usual.faster == slowest.faster == 1.0 and (fastest.faster > 1.0) == (hurry > 0)
