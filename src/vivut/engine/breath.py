"""When a Vietnamese voice breathes in, learned from the pauses of the four teacher voices.

In 34,621 pauses of their recordings the voices breathe in up to 0.3 s, softly, and end a moment
before the next word. The length of the pause tells nearly everything: there is no breath in a
pause below 0.2 s, and beyond 0.3 to 0.45 s, depending on the voice, longer pauses have no more of
them. What was said before counts because long speech makes the pause longer, and a little beyond
that. Which words follow does not matter, and how loud a breath is is mostly chance: it varies by
5 dB, and is 1 to 2 dB louder after long speech.

``breathe`` decides for one pause. The recordings that it chooses from are sorted from soft to
clear (runs/vi/moods/sounds). They are mixed into the pause and take no time of their own.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np


class Habit(NamedTuple):
    """The log-odds of a breath are ``start + slope * pause + tired * log(speech since the last)``."""

    start: float
    slope: float  # per second of the pause, up to ``longest``
    longest: float
    tired: float
    lead: float  # seconds from the end of a recorded breath to the next word
    usual: float  # the strength that is recommended


# In the clips that were left out, these numbers put as many breaths into pauses of each length as
# the voice itself: in pauses of 0.30 to 0.35 s 45, 4, 67 and 17%, heard were 42, 3, 68 and 11%.
# In answers of a language model that is 7, 3, 12 and 2 breaths a minute, and 7, 7, 8 and 4 with
# the recommended strengths.
HABITS = {
    "vf_mai_anh": Habit(-8.8, 27.0, 0.34, 0.0, 0.03, 1.0),
    "vm_duc_tri": Habit(-8.6, 16.7, 0.46, 0.29, 0.04, 2.0),
    "vf_kim_thanh": Habit(-7.9, 27.5, 0.30, 0.54, 0.05, 0.5),
    "vm_adam": Habit(-9.4, 22.8, 0.34, 0.67, 0.05, 2.0),
    # The voices of ViVút Pro, from 147,266 pauses of their teacher. Three of them breathe less than twice a minute there, so
    # that nobody would notice it: with these strengths it is 4 to 7 times (style.py: Manner.breath).
    "baotrang": Habit(-10.5, 25.5, 0.26, 0.47, 0.03, 8.0),
    "tiendat": Habit(-7.4, 27.6, 0.24, 0.37, 0.03, 1.0),
    "kimoanh": Habit(-9.8, 27.7, 0.24, 0.52, 0.10, 4.0),
    "giahuy": Habit(-10.3, 15.1, 0.40, 1.21, 0.03, 8.0),
}
AFTER_WORD = 0.02  # seconds that stay free after the last word; a recording begins softly
LOUDER = 0.1  # how far up in the sorted recordings, per natural logarithm of the speech before


class Breath(NamedTuple):
    take: int  # which recording
    lead: float  # seconds from its end to the next word
    gain: float


def share(voice: str, pause: float, spoken: float) -> float:
    """In what share of such pauses the voice breathes. ``spoken``: seconds since the last breath."""
    h = HABITS.get(voice)
    if h is None or pause <= 0:
        return 0.0
    odds = h.start + h.slope * min(pause, h.longest) + h.tired * math.log(min(max(spoken, 0.5), 8.0))
    return 1 / (1 + math.exp(-odds))


def breathe(voice: str, pause: float, spoken: float, lengths: Sequence[float],
            rng: np.random.Generator, strength: float | None = None) -> Breath | None:
    """The breath for a pause of so many seconds, or None.

    ``spoken`` is how long the voice has been speaking since its last breath, ``lengths`` are the
    seconds of its recordings, sorted from soft to clear. With ``strength`` 1 the voice breathes as
    often as in its recordings, with 2 more often and 3 dB louder, with 0 never; None is what is
    recommended for the voice. The same ``rng`` gives the same breath.
    """
    chance, which = rng.random(2)
    if voice not in HABITS:
        return None
    habit = HABITS[voice]
    strength = habit.usual if strength is None else strength
    if strength <= 0 or chance >= 1 - (1 - share(voice, pause, spoken)) ** strength:
        return None
    lead = min(habit.lead, pause / 4)
    fits = [i for i, seconds in enumerate(lengths) if seconds <= pause - lead - AFTER_WORD]
    if not fits:
        return None
    place = which + LOUDER * math.log(min(max(spoken, 0.5), 8.0) / 2.5)
    gain = 10 ** (3 * min(max(strength - 1, -1.0), 1.0) / 20)
    return Breath(fits[int(min(max(place, 0.0), 0.999) * len(fits))], lead, gain)
