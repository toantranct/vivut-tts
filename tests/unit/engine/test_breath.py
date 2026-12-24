from __future__ import annotations

import numpy as np
import pytest

from vivut.engine.breath import AFTER_WORD, HABITS, breathe, share

LENGTHS = [0.21, 0.31, 0.24, 0.34, 0.23, 0.27, 0.23, 0.36]  # from soft to clear


def breaths(voice: str, pause: float, spoken: float, strength: float | None = 1.0, n: int = 2000):
    rng = np.random.default_rng(0)
    return [b for _ in range(n) if (b := breathe(voice, pause, spoken, LENGTHS, rng, strength))]


@pytest.mark.parametrize("voice", HABITS)
def test_a_voice_breathes_in_long_pauses_and_not_in_short_ones(voice):
    assert share(voice, 0.15, 2.0) < 0.06
    assert share(voice, 0.15, 2.0) < share(voice, 0.25, 2.0) < share(voice, 0.5, 2.0)
    assert share(voice, 0.5, 2.0) == share(voice, 5.0, 2.0)
    assert share(voice, 0.4, 5.0) >= share(voice, 0.4, 1.0)
    assert len(breaths(voice, 0.5, 2.0)) == pytest.approx(2000 * share(voice, 0.5, 2.0), abs=100)


@pytest.mark.parametrize("voice", HABITS)
def test_a_breath_fits_into_its_pause(voice):
    for pause in (0.28, 0.33, 0.4, 0.65):
        for b in breaths(voice, pause, 3.0, 2.0):
            assert LENGTHS[b.take] + b.lead + AFTER_WORD <= pause
            assert b.lead > 0


def test_no_breath_without_room_recordings_strength_or_a_known_voice():
    rng = np.random.default_rng(0)
    assert not breaths("vf_kim_thanh", 0.2, 3.0, 2.0)
    assert not breaths("vf_kim_thanh", 0.6, 3.0, 0.0)
    assert not breaths("vf_nobody", 0.6, 3.0)
    assert breathe("vf_kim_thanh", 0.6, 3.0, [], rng) is None


def test_strength_changes_how_often_and_a_little_how_loud():
    n = [len(breaths("vf_mai_anh", 0.4, 2.0, s)) for s in (0.25, 0.5, 1.0, 2.0)]
    assert n == sorted(n) and n[0] < n[-1] / 3
    soft, usual, loud = (breaths("vf_mai_anh", 0.4, 2.0, s)[0].gain for s in (0.5, 1.0, 2.0))
    assert soft < usual == 1.0 < loud < 1.5
    assert len(breaths("vf_mai_anh", 0.4, 2.0, None)) == len(breaths("vf_mai_anh", 0.4, 2.0, HABITS["vf_mai_anh"].usual))


def test_long_speech_makes_the_breath_clearer():
    after = [np.mean([b.take for b in breaths("vf_kim_thanh", 0.6, s)]) for s in (0.7, 6.0)]
    assert after[0] < after[1]


def test_the_same_seed_gives_the_same_breaths():
    a, b = ([breathe("vm_adam", 0.5, 3.0, LENGTHS, rng) for _ in range(50)]
            for rng in (np.random.default_rng(7), np.random.default_rng(7)))
    assert a == b and any(a)
