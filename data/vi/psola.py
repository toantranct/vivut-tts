"""Another pitch for a clip, and nothing else: its length, its sounds and its timbre stay (TD-PSOLA).

The recognizers of data.vi.pick_takes judge a tone by how high it is, not by how high it is for the voice.
Neutral takes of Adam in which 3.8% of the sounds are heard wrong have 14.2% when they are only raised by 4.7
semitones, most of them huyền that is heard as ngang. So they listen twice to a voice that a mood has raised:
as it is, and brought back to its usual height. This has faults of its own, the joints sound like creak
(sắc is heard as ngã, huyền as nặng). But they are other ones, and a real mistake is heard both times.
"""
from __future__ import annotations

import numpy as np

SR, HOP = 24000, 300
PLAIN_STEP = 120  # samples between the marks where there is no pitch


def pitch_marks(x: np.ndarray, f0: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(sample of each mark, its period, whether it is voiced). ``f0``: Hz per 12.5 ms, 0 = no pitch.
    Voiced marks sit on the peaks, one per period."""
    at, periods, voiced = [], [], []
    t = 0.0
    while t < len(x):
        hz = f0[min(int(t) // HOP, len(f0) - 1)]
        if hz <= 0:
            at.append(int(t))
            periods.append(PLAIN_STEP)
            voiced.append(False)
            t += PLAIN_STEP
            continue
        period = SR / hz
        low, high = int(max(0.0, t - period / 4)), int(min(len(x), t + period / 4)) + 1
        peak = low + int(np.argmax(x[low:high]))
        if at and peak <= at[-1]:
            peak = at[-1] + max(1, int(period / 2))
        at.append(peak)
        periods.append(period)
        voiced.append(True)
        t = peak + period
    return np.array(at), np.array(periods, dtype=float), np.array(voiced, dtype=bool)


def shift_pitch(x: np.ndarray, f0: np.ndarray, semitones: float) -> np.ndarray:
    """The clip with its pitch moved. Two periods around a mark are repeated or left out as needed."""
    x = np.asarray(x, dtype=np.float64)
    if not len(x) or not len(f0):
        return x.astype(np.float32)
    ratio, (at, periods, voiced) = 2 ** (semitones / 12), pitch_marks(x, f0)
    edge = int(periods.max()) + 2
    padded, out, weight = np.pad(x, edge), np.zeros(len(x) + 2 * edge), np.zeros(len(x) + 2 * edge)
    t, i = float(at[0]), 0
    while t < len(x):
        while i + 1 < len(at) and abs(at[i + 1] - t) <= abs(at[i] - t):
            i += 1
        half = int(round(periods[i]))
        window, start = np.hanning(2 * half + 1), int(round(t)) + edge - half
        source = at[i] + edge - half
        n = min(2 * half + 1, len(padded) - source, len(out) - start)
        out[start : start + n] += padded[source : source + n] * window[:n]
        weight[start : start + n] += window[:n]
        t += periods[i] / ratio if voiced[i] else periods[i]
    return (out / np.maximum(weight, 0.35))[edge : edge + len(x)].astype(np.float32)
