"""Tags in a text, and what the files of a voice add to it."""
from __future__ import annotations

import json

import numpy as np
import pytest

from vivut.engine import style
from vivut.engine.breath import Breath
from vivut.engine.style import (
    LABELS,
    NEUTRAL,
    Manner,
    Style,
    Tags,
    abilities,
    drop_marks,
    has_tags,
    slug,
)

TAGS = Tags((NEUTRAL, "vui", "buon", "ngac_nhien"), ("cuoi", "tho_dai"))


def segments(text, mood=""):
    return [tuple(s) for s in TAGS.segments(TAGS.mark(text), mood)]


def test_names_of_tags():
    assert [slug(t) for t in ("Ngạc nhiên", "ân  cần", "đùa!", "cu\u031bo\u031b\u0300i")] == [
        "ngac_nhien", "an_can", "dua", "cuoi"]
    assert all(slug(tag) == name for name, tag in LABELS.items())


@pytest.mark.parametrize(("text", "expected"), [
    ("[vui] Chào bạn! Khoẻ không?", [("Chào bạn! Khoẻ không?", "vui", [])]),
    ("Chào. [vui] Vui quá! [bình thường] Thôi nhé.",
     [("Chào. ", "", []), ("Vui quá! ", "vui", []), ("Thôi nhé.", NEUTRAL, [])]),
    ("[Vui vẻ] Hay quá! [/vui] Rồi.", [("Hay quá! ", "vui", []), ("Rồi.", NEUTRAL, [])]),
    # A sound after a sentence is said between the two, one before the mark ends the sentence.
    ("[vui] Chào![cười nhẹ]Lâu quá.", [("Chào!", "vui", []), ("Lâu quá.", "vui", [(0, "cuoi")])]),
    ("Hay quá [cười]. Kể tiếp đi.", [("Hay quá. Kể tiếp đi.", "", [(7, "cuoi")])]),
    ("Buồn quá, [thở dài] mình về [cười] đây.", [("Buồn quá, mình về đây.", "", [(9, "tho_dai"), (17, "cuoi")])]),
    ("[cười] [thở dài] [buồn] Ừ.", [("Ừ.", "buon", [(0, "cuoi"), (0, "tho_dai")])]),
    ("Xong rồi! [cười]", [("Xong rồi! ", "", []), ("", "", [(0, "cuoi")])]),
    # A mood is for whole sentences: this one, or the next if this one has gone on for a while.
    ("Được rồi. Dạ, [vui] chào bạn!", [("Được rồi. ", "", []), ("Dạ, chào bạn!", "vui", [])]),
    ("Hôm nay mình thấy [vui] lắm ạ! Đi nào.", [("Hôm nay mình thấy lắm ạ! ", "", []), ("Đi nào.", "vui", [])]),
    ("Ông TS. Lan và các bạn [vui] đến v.v. rồi về.", [("Ông TS. Lan và các bạn đến v.v. rồi về.", "", [])]),
    # What has no meaning is left out.
    ("Chào[1] bạn [hào hứng], nhé [bực]!", [("Chào  bạn  , nhé  !", "", [])]),
    ("", [("", "", [])]),
])
def test_tags_cut_a_paragraph_into_segments(text, expected):
    assert segments(text) == expected


def test_the_mood_of_the_paragraph():
    assert segments("Một. [buồn] Hai. [bình thường] Ba.", "vui") == [
        ("Một. ", "vui", []), ("Hai. ", "buon", []), ("Ba.", NEUTRAL, [])]


@pytest.mark.parametrize("text", [
    "[vui] Chào bạn! [cười] Lâu quá [lạ] rồi, [thở dài] nhỉ.\n[buồn] Ừ.", "Xem [trang này](http://a.vn) đi [cười]",
])
def test_an_unfinished_tag_is_not_seen(text):
    whole = drop_marks(TAGS.mark(text))
    for n in range(len(text)):
        seen = drop_marks(TAGS.mark(text[:n]))
        if "](" not in text:
            assert "[" not in seen and "]" not in seen and whole.startswith(seen.rstrip(" "))
    assert TAGS.mark("một [" + "dài " * 10).endswith("dài ")  # too long for a tag


def test_marks_become_tags_again():
    text = "[vui] Chào! [cười] Ừ, [buồn] thôi."
    assert TAGS.spell(TAGS.mark(text.replace("cười", "cười to"))) == text
    assert drop_marks(TAGS.mark(text)) == "Chào! Ừ, thôi."


def test_what_counts_as_a_tag_without_a_style():
    assert has_tags("Chào [cười nhẹ] bạn") and has_tags("[ngac_nhien] Ồ")
    assert all(map(has_tags, ("[Cười] Thôi", "[Thở dài] Ừ", "[Nghỉ] Rồi", "[Nghỉ 1s] Ừ", "[PAUSE 2s] Ừ", "[nghỉ 1S] Ừ")))
    assert not any(map(has_tags, ("[CƯỜI] Truyện ngắn", "[NGHỈ] Cần người")))
    assert not any(map(has_tags, ("[GẤP] Cần bán nhà", "[Vui] là chính", "[1]", "[vui](http://a.vn)", "a [vui", "[a] Mục", "vui")))


# Files


@pytest.fixture()
def voice(tmp_path):
    for name, value in (("vf_a", 1), ("vf_a-vui", 3), ("vf_a-moc", 2), ("vf_ab-buon", 9)):
        np.full(4, value, np.float32).tofile(tmp_path / f"{name}.bin")
    return tmp_path / "vf_a.bin"


def test_the_colour_of_a_mood(voice):
    """Six numbers in index.json, compared in the same way as the vector."""
    def write(**colours):
        entries = {name.replace("__", "-"): {"id": 0, **({"colour": c} if c else {})} for name, c in colours.items()}
        voice.with_name("index.json").write_text(json.dumps(entries), encoding="utf-8")

    assert manner(voice).colour("vui") is None  # there is no index.json
    write(vf_a=None, vf_a__vui=None, vf_ab__vui=[9] * 6)
    assert manner(voice).colour("vui") is None  # the entry of another voice
    write(vf_a__vui=[1, 2, 3, 4, 5, 6], vf_a__moc=[1, 1, 1, 0, 0, 0])
    colour = manner(voice, strength=0.5).colour("vui")
    assert colour.dtype == np.float32 and colour.tolist() == [[0, 0.5, 1, 2, 2.5, 3]]
    for mood in ("", NEUTRAL, "buon"):
        assert manner(voice).colour(mood) is None
    assert manner(voice, strength=0).colour("vui") is None
    write(vf_a__vui=[1, 2, 3, 4, 5, 6])
    assert manner(voice).colour("vui").tolist() == [[1, 2, 3, 4, 5, 6]]
    write(vf_a__vui=None, vf_a__moc=[1, 0, 0, 0, 0, 0])
    assert manner(voice, strength=1.5).colour("vui").tolist() == [[-1.5, 0, 0, 0, 0, 0]]


def save_sounds(voice, **more):
    """Constant sounds: laughs of 0.1 and 0.2, breaths of 0.2 s and 0.4 s."""
    np.savez(voice.with_name("sounds.npz"), **{
        "vf_a/cuoi_1": np.full(2400, 3277, np.int16), "vf_a/cuoi_2": np.full(2400, 6554, np.int16),
        "vf_a/hit_tho_1": np.full(4800, 33, np.int16), "vf_a/hit_tho_2": np.full(9600, 66, np.int16),
        "vf_b/ho_1": np.zeros(10, np.int16), **more})


def manner(voice, **wanted):
    return Manner(voice, Style(**wanted), dim=4, rate=24000)


def test_moods_are_added_to_the_voice(voice):
    m = manner(voice, strength=0.5)
    assert m.tags == Tags((NEUTRAL, "vui"), (), pauses=True)
    np.testing.assert_array_equal(m.vector("vui"), np.full((1, 4), 1 + 0.5 * (3 - 2), np.float32))
    assert m.vector("vui").dtype == np.float32
    for mood in ("", NEUTRAL, "buon"):
        np.testing.assert_array_equal(m.vector(mood), np.ones((1, 4)))
    assert manner(voice, strength=0).tags == Tags(pauses=True)
    voice.with_name("vf_a-moc.bin").unlink()  # then the voice itself is what they are compared with
    np.testing.assert_array_equal(manner(voice).vector("vui"), np.full((1, 4), 3))
    assert manner(voice, mood="Ngạc nhiên").mood == "ngac_nhien"


def test_laughs_from_slight_to_strong(voice):
    save_sounds(voice, **{f"vf_a/cuoi_{n}": np.full(300, 1000 * n, np.int16) for n in range(1, 6)})
    m = manner(voice)
    for tag, takes in {"[cười]": {2, 3, 4}, "[cười nhẹ]": {1, 2}, "[cười to]": {4, 5}, "[cười mỉm]": {2, 3, 4}}.items():
        name = m.tags._name(m.tags.mark(tag))
        assert {round(m.sound(name).max() * 32.768) for _ in range(6)} == takes, tag
        assert m.tags.spell(m.tags.mark(tag)) == tag.replace(" mỉm", "")


def test_what_a_voice_can_do(voice):
    assert abilities(voice) == Tags(("vui",), ())
    save_sounds(voice)
    assert abilities(voice) == Tags(("vui",), ("cuoi", "hit_tho"))
    assert abilities(voice.with_name("vf_ab.bin")) == Tags(("buon",), ())
    assert manner(voice).tags.sounds == ("cuoi", "hit_tho") and manner(voice, sounds=False).tags.sounds == ()


def test_sounds_are_as_loud_as_the_speech(voice):
    save_sounds(voice, **{"vf_a/level": np.float32(0.1)})
    m = manner(voice)
    peaks = [m.sound("cuoi").max() for _ in range(4)]
    np.testing.assert_allclose(sorted(peaks), [0.1, 0.1, 0.2, 0.2], atol=1e-4)
    assert peaks[0] != peaks[1]  # not the same laugh twice in a row
    take = m.sound("cuoi")
    assert take[0] == take[-1] == 0 and np.abs(np.diff(take)).max() < 0.01  # no click
    speech = np.concatenate([np.full(24000, 0.15, np.float32), np.zeros(24000, np.float32)])
    np.testing.assert_array_equal(m.add_breaths(speech), speech)
    assert m.sound("cuoi").max() / peaks[1] == pytest.approx(1.5, rel=1e-3)  # not measured in the pause
    m.add_breaths(np.full(72000, 0.9, np.float32))
    assert m.sound("cuoi").max() / peaks[0] == pytest.approx(2, rel=1e-3)  # there is a limit


def test_breaths_are_put_into_pauses(voice, monkeypatch):
    """breath.py decides for each pause; here it always wants the longest recording that fits."""
    asked = []

    def breathe(name, pause, spoken, lengths, rng):
        asked.append((name, round(pause, 3), round(spoken, 3)))
        fits = [i for i, seconds in enumerate(lengths) if seconds <= pause - 0.07]
        return Breath(fits[-1], 0.05, 2.0) if fits else None

    monkeypatch.setattr(style, "breathe", breathe)
    save_sounds(voice)
    talk = np.full(24000, 0.1, np.float32)
    closure, short, long = (np.zeros(n, np.float32) for n in (3600, 5400, 12000))
    speech = np.concatenate([talk, closure, talk, short, talk, long, talk, closure[:1200]])
    m = manner(voice, breaths=True)
    out = m.add_breaths(speech)
    assert asked == [("vf_a", 0.225, 2.0), ("vf_a", 0.5, 3.0)]  # a stop in a word is no pause
    end = 3 * 24000 + 3600 + 5400 + 12000 - 1200  # 0.05 s before the next word
    changed = np.flatnonzero(out != speech)
    assert len(out) == len(speech) and end - 9600 <= changed[0] and changed[-1] < end
    assert np.abs(out[changed]).max() == pytest.approx(2 * 66 / 32768, rel=1e-3)
    np.testing.assert_array_equal(manner(voice).add_breaths(speech), speech)
    # A pause can begin in one piece and end in the next, and gets one breath in what is left of it.
    asked.clear()
    m, at = manner(voice, breaths=True), 3 * 24000 + 3600 + 5400
    pieces = [m.add_breaths(speech[a:b]) for a, b in ((0, at + 3000), (at + 3000, at + 9900), (at + 9900, len(speech)))]
    assert asked == [("vf_a", 0.225, 2.0), ("vf_a", 0.412, 3.0)] and not pieces[0][at:].any()
    took = np.flatnonzero(pieces[1])
    assert 6900 - 1200 - 4800 <= took[0] and took[-1] < 6900 - 1200


def test_real_habits(voice):
    path = voice.with_name("vf_kim_thanh.bin")
    voice.rename(path)
    np.savez(path.with_name("sounds.npz"), **{f"vf_kim_thanh/hit_tho_{n}": np.full(4800, n, np.int16) for n in range(1, 13)})
    m = Manner(path, Style(breaths=True), dim=4, rate=24000)
    assert [take.max() * 32768 for take in m._takes["hit_tho"]] == list(range(1, 13))  # 2 comes before 10
    speech = np.tile(np.concatenate([np.full(48000, 0.1, np.float32), np.zeros(12000, np.float32)]), 40)
    out = m.add_breaths(speech)
    changed = np.flatnonzero(out != speech)
    assert 5 < np.sum(np.diff(changed) > 9600) < 35 and not speech[changed].any()
    np.testing.assert_array_equal(out, Manner(path, Style(breaths=True), dim=4, rate=24000).add_breaths(speech))


def test_a_voice_that_waits_until_it_has_breathed_in(voice):
    """How often it does that depends on how long it has spoken, and not on how long the recordings are."""
    np.savez(voice.with_name("sounds.npz"), **{f"kimoanh/hit_tho_{n}": np.full(48000, n, np.int16) for n in range(1, 13)})
    voice = voice.rename(voice.with_name("kimoanh.bin"))
    assert manner(voice).breath() is None  # nobody has asked for it
    m, times = manner(voice, breaths=True), {}
    for seconds in (1, 4):
        took = 0
        for _ in range(200):
            m.add_breaths(np.full(24000 * seconds, 0.1, np.float32))
            took += (breath := m.breath()) is not None
            if breath is not None:
                assert len(breath) == 48000 and m._since == 0
            m._since = 0
        times[seconds] = took
    assert 10 < times[1] < 0.7 * times[4] < 140
    quiet = np.concatenate([np.zeros(6000, np.float32), np.full(2400, 0.1, np.float32)])
    m.breath()
    np.testing.assert_array_equal(m.add_breaths(quiet), quiet)  # it has decided about this pause


@pytest.mark.parametrize("wrong", [{"strength": 1.6}, {"strength": -1}])
def test_limits(wrong):
    with pytest.raises(ValueError, match="between"):
        Style(**wrong)
