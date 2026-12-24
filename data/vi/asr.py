"""Whisper-based pronunciation check, shared by the data QC and the model evaluation.

Reference and transcript are both converted to phoneme tokens before they are compared,
so homophones ("dì"/"gì") and digits ("5"/"năm") are not counted as errors.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from vivut.text.textnorm_vi import TONE_TOKENS, phonemize_vi, tokenize_ipa

_IGNORED = set(" ;:,.!?—…ˈˌ")
_TONE_CLASS = {"<sac_nhap>": "<sac>", "<nang_nhap>": "<nang>"}
WINDOW_S, GAP_S = 28.0, 0.5  # packed windows: audio per window, silence between clips


@dataclass
class Score:
    per: float  # phoneme-token error rate (tones included)
    tone_errors: int  # syllables with the right sounds but the wrong tone
    tone_total: int  # syllables with the right sounds


def _syllables(ipa: str) -> list[tuple[tuple[str, ...], str]]:
    """[(segments, tone)] per word; the tone is "" for foreign words."""
    out, cur = [], []
    for tok in [*tokenize_ipa(ipa), " "]:
        if tok not in " ;:,.!?—…":
            cur.append(tok)
        elif cur:
            tone = next((t for t in cur if t in TONE_TOKENS), "")
            segs = tuple(t for t in cur if t not in TONE_TOKENS and t not in _IGNORED)
            out.append((segs, _TONE_CLASS.get(tone, tone)))
            cur = []
    return out


def _phones(ipa: str) -> list[str]:
    return [t for t in tokenize_ipa(ipa) if t not in _IGNORED]


def score_ipa(ref_ipa: str, hyp_ipa: str) -> Score:
    from rapidfuzz.distance import Levenshtein

    ref, hyp = _phones(ref_ipa), _phones(hyp_ipa)
    per = Levenshtein.distance(ref, hyp) / max(len(ref), 1)
    rs, hs = _syllables(ref_ipa), _syllables(hyp_ipa)
    errors = total = 0
    for op in Levenshtein.opcodes([s for s, _ in rs], [s for s, _ in hs]):
        if op.tag == "equal":
            for a, b in zip(rs[op.src_start : op.src_end], hs[op.dest_start : op.dest_end]):
                if a[1]:
                    total += 1
                    errors += a[1] != b[1]
    return Score(per, errors, total)


@lru_cache(maxsize=1 << 16)
def _word_phones(word: str) -> tuple[str, ...]:
    return tuple(_phones(phonemize_vi(word)))


def cut_transcript(refs: list[str], text: str) -> list[str]:
    """Cut the transcript of several clips in a row into one text per clip.

    ``refs`` are the phonemes of the clips; the cuts follow the cheapest alignment of all their
    phonemes with the transcript. Extra words between two clips go to both of them, so no
    clip gets away with an insertion.
    """
    from rapidfuzz.distance import Levenshtein

    words = text.split()
    hyp, first = [], []  # phonemes, and the index of the first one of each word
    for w in words:
        first.append(len(hyp))
        hyp += _word_phones(w)
    ref, ends = [], [0]
    for r in refs:
        ref += _phones(r)
        ends.append(len(ref))
    # Position in hyp after i reference phonemes, before and after extra phonemes there.
    low, high = [0] * (len(ref) + 1), [0] * (len(ref) + 1)
    for op in Levenshtein.opcodes(ref, hyp):
        if op.tag == "insert":
            high[op.src_start] = op.dest_end
        else:
            for k in range(1, op.src_end - op.src_start + 1):
                low[op.src_start + k] = high[op.src_start + k] = (
                    op.dest_start + (0 if op.tag == "delete" else k)
                )
    return [
        " ".join(words[max(bisect_right(first, low[a]) - 1, 0) : bisect_left(first, high[b])])
        for a, b in zip(ends, ends[1:])
    ]


class Transcriber:
    """Batched faster-whisper over many short clips."""

    def __init__(self, model: str = "large-v3", device: str = "cuda",
                 compute_type: str = "int8_float16"):
        import torch  # noqa: F401  (puts the CUDA/cuDNN DLLs on the search path on Windows)
        from faster_whisper import BatchedInferencePipeline, WhisperModel

        self.pipe = BatchedInferencePipeline(
            WhisperModel(model, device=device, compute_type=compute_type)
        )

    def __call__(self, wavs: list[np.ndarray], sample_rate: int = 24000,
                 batch_size: int = 16) -> list[str]:
        """Transcripts in input order. Clips must be shorter than 30 s."""
        import soxr

        gap = np.zeros(1600, dtype=np.float32)
        parts, stamps, pos = [], [], 0
        for w in wavs:
            x = soxr.resample(np.asarray(w, dtype=np.float32), sample_rate, 16000)
            stamps.append({"start": pos / 16000, "end": (pos + len(x)) / 16000})
            parts += [x, gap]
            pos += len(x) + len(gap)
        segments, _ = self.pipe.transcribe(
            np.concatenate(parts), language="vi", batch_size=batch_size, beam_size=1,
            clip_timestamps=stamps, vad_filter=False, without_timestamps=True,
            condition_on_previous_text=False,
        )
        starts = np.array([s["start"] for s in stamps])
        out = [""] * len(wavs)
        for seg in segments:
            i = int(np.searchsorted(starts, seg.start + 0.02, side="right")) - 1
            out[i] = f"{out[i]} {seg.text.strip()}".strip()
        return out

    def packed(self, wavs: list[np.ndarray], refs: list[str], sample_rate: int = 24000,
               batch_size: int = 8) -> list[str]:
        """Like ``__call__``, but with several clips in each 30 s window, so several times faster.

        The clips should be of one voice. ``refs`` are the phonemes they should have: Whisper
        never sees them, they only tell where to cut its transcript.
        """
        windows: list[list[int]] = []
        room: list[float] = []
        for i in sorted(range(len(wavs)), key=lambda i: -len(wavs[i])):  # long clips first
            seconds = len(wavs[i]) / sample_rate + GAP_S
            k = next((k for k, free in enumerate(room) if free >= seconds), len(room))
            if k == len(room):
                windows.append([])
                room.append(WINDOW_S)
            windows[k].append(i)
            room[k] -= seconds
        gap = np.zeros(int(GAP_S * sample_rate), dtype=np.float32)
        audio = [np.concatenate([x for i in win for x in (wavs[i], gap)]) for win in windows]
        out = [""] * len(wavs)
        for win, text in zip(windows, self(audio, sample_rate, batch_size)):
            for i, part in zip(win, cut_transcript([refs[i] for i in win], text)):
                out[i] = part
        return out


def score_text(ref_ipa: str, hyp_text: str) -> Score:
    return score_ipa(ref_ipa, phonemize_vi(hyp_text))
