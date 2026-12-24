"""Loader for the Vietnamese training pack: in RAM, vectorized, prefetched by a thread.

Pack directory: ``meta.json``, ``clips.jsonl`` and the flat arrays ``tokens``, ``durs``
(per token), ``feats`` (per 80 Hz frame) and ``audio`` (300 samples per frame).
Batches use the keys of ``training.dataset.build_vocoder_batch``, so the shared losses
and model helpers work on them. A batch depends only on (seed, step): a resumed run
sees exactly the data that the interrupted run would have seen.
"""
from __future__ import annotations

import json
import queue
import threading
import zlib
from collections.abc import Callable, Iterator
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from vivut.text.textnorm_vi import TONE_IDS, VI_TOKEN_IDS
from training.dataset import HOP_80HZ, PAD_ID, frame_positions

CODA_IDS = [i for tok, i in VI_TOKEN_IDS.items() if tok.startswith("-")]
PAUSE_IDS = (1, 2, 3, 4, 5, 6, 9, 10)  # ; : , . ! ? — … in the English vocabulary
EXCLUDED = ("first_syllables.jsonl", "wrong_syllables.jsonl")  # badly spoken syllables, see _exclude
MOOD_ROUND = 3  # "round" of the clips that scripts/run_moods.py makes
MIN_PAUSE = 12  # frames; a shorter one does not separate two utterances
# Frames that the predictor decoder (4 loops x 4) and the vocoder stem (1) look ahead.
LOOKAHEAD = 17


class Pack:
    """``beginnings`` adds rows of split "beginning": the rest of a train clip after an inner
    pause, as if it were an utterance of its own. They share the frames of the clip.

    The teacher speaks the first syllable of a clip worse than all others (tones recognized
    in 88% instead of 96%), but in a conversation every clause begins an utterance. For the
    same reason ``first_syllables.jsonl`` may list frames that no loss is allowed to use, and
    ``wrong_syllables.jsonl`` the ones of all other syllables that the teacher spoke wrongly.
    """

    def __init__(self, root: str | Path, audio_in_ram: bool = False, beginnings: bool = False) -> None:
        root = Path(root)
        self.meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        if self.meta["format"] != 1:
            raise ValueError(f"{root}: unknown pack format {self.meta['format']!r}")
        self.voices: list[str] = self.meta["voices"]
        with (root / "clips.jsonl").open(encoding="utf-8") as f:
            self.clips = [json.loads(line) for line in f if line.strip()]
        for c in self.clips:
            # The neutral clips that were made along with the moods are their reference, "moc". What the
            # vector of a mood learns besides the mood, it learns as well, and the difference is clean.
            if c.get("mood") == "neutral":
                c["mood"] = None
            if not c.get("mood") and c.get("round") == MOOD_ROUND:
                c["mood"] = "moc"
        self.tokens = np.load(root / "tokens.npy")
        self.durs = np.load(root / "durs.npy")
        self.feats = np.load(root / "feats.npy")
        audio = np.load(root / "audio.npy", mmap_mode=None if audio_in_ram else "r")
        self.audio = audio.reshape(-1, HOP_80HZ)

        cols = ("tok_off", "n_tok", "frame_off", "n_frames", "spk_id")
        self.tok_off, self.n_tok, self.frame_off, self.n_frames, self.spk_id = (
            np.array([c[k] for c in self.clips], dtype=np.int64) for k in cols
        )
        if not np.array_equal(np.add.reduceat(self.durs, self.tok_off, dtype=np.int64), self.n_frames):
            raise ValueError(f"{root}: durations do not add up to the frame counts")
        for c in self.clips:  # a few clips of every mood tell how well it is learned
            if c.get("mood") and c["split"] == "train" and zlib.crc32(c["id"].encode()) % 25 == 0:
                c["split"] = "mood_val"
        named = {self.row_name(c) for c in self.clips} - set(self.voices)
        moods = sorted({name.split("-", 1)[1] for name in named})
        self.set_rows(self.voices + [f"{v}-{m}" for m in moods for v in self.voices if f"{v}-{m}" in named])

        self.token_ok, self.frame_ok = np.ones(len(self.tokens), bool), np.ones(len(self.feats), bool)
        for name in EXCLUDED:
            if (root / name).exists():
                self._exclude(root / name)
        if beginnings:
            self._add_beginnings()
        # Rows of p2f and pos: not frame_off, because two clips can share frames.
        self.map_off = np.cumsum(self.n_frames) - self.n_frames
        maps = [
            frame_positions(self.durs[o : o + n], 0, t)
            for o, n, t in zip(self.tok_off, self.n_tok, self.n_frames)
        ]
        self.p2f = np.concatenate([p for p, _ in maps])
        self.pos = np.concatenate([x for _, x in maps])

        # Syllables are <tone> nucleus [-coda]: `rimes` has one row (index, tone, nucleus, coda or 0)
        # per tone token, and `tone_of` gives the tone of each nucleus and coda (0 elsewhere).
        tok = np.append(self.tokens, [0, 0]).astype(np.int64)
        self.is_tone = np.isin(self.tokens, list(TONE_IDS))
        at = np.flatnonzero(self.is_tone)
        coda = np.where(np.isin(tok[at + 2], CODA_IDS), tok[at + 2], 0)
        self.rimes = np.stack([at, tok[at], tok[at + 1], coda], axis=1)
        self.tone_of = np.zeros(len(tok), dtype=np.int64)
        self.tone_of[at + 1] = tok[at]
        self.tone_of[at[coda > 0] + 2] = tok[at[coda > 0]]

    @staticmethod
    def row_name(clip: dict) -> str:
        """A mood of a voice has a voice vector of its own."""
        return f"{clip['voice']}-{clip['mood']}" if clip.get("mood") else clip["voice"]

    def set_rows(self, rows: list[str]) -> None:
        """Use the voice vectors in this order: the voices, then "<voice>-<mood>"."""
        at = {name: i for i, name in enumerate(rows)}
        self.rows = list(rows)
        self.row_id = np.array([at[self.row_name(c)] for c in self.clips], dtype=np.int64)

    def _exclude(self, path: Path) -> None:
        """Mark the frames and tokens of ``{"id", "first_frame", "end_frame"}`` rows as unusable."""
        at = {c["id"]: i for i, c in enumerate(self.clips)}
        with path.open(encoding="utf-8") as f:
            listed = [json.loads(line) for line in f if line.strip()]
        for r in listed:
            i = at[r["id"]]
            self.frame_ok[self.frame_off[i] + r["first_frame"] : self.frame_off[i] + r["end_frame"]] = False
            tok = slice(self.tok_off[i], self.tok_off[i] + self.n_tok[i])
            end = np.cumsum(self.durs[tok], dtype=np.int64)
            self.token_ok[tok] &= (end <= r["first_frame"]) | (end - self.durs[tok] >= r["end_frame"])

    def _add_beginnings(self, min_syllables: int = 3) -> None:
        tone = np.isin(self.tokens, list(TONE_IDS))
        pause = np.isin(self.tokens, PAUSE_IDS) & (self.durs >= MIN_PAUSE)
        tokens, durs, ok, rows = [self.tokens], [self.durs], [self.token_ok], []
        size = len(self.tokens)
        for i in self.split("train"):
            if self.clips[i].get("mood"):
                continue
            a, z = self.tok_off[i], self.tok_off[i] + self.n_tok[i]
            for k in a + np.flatnonzero(pause[a:z]):
                if tone[k + 1 : z].sum() < min_syllables:
                    break
                lead = 3 + len(rows) % 3  # frames of silence before the speech, as in whole clips
                start = int(self.durs[a : k + 1].sum()) - lead
                tokens.append(np.append(self.tokens[a], self.tokens[k + 1 : z]))
                durs.append(np.append(self.durs.dtype.type(lead), self.durs[k + 1 : z]))
                ok.append(np.append(True, self.token_ok[k + 1 : z]))
                rows.append((size, z - k, self.frame_off[i] + start, self.n_frames[i] - start, self.spk_id[i]))
                self.clips.append({**self.clips[i], "id": f"{self.clips[i]['id']}+{k - a}", "split": "beginning"})
                size += z - k
        if rows:
            self.set_rows(self.rows)
            self.tokens, self.durs, self.token_ok = (np.concatenate(x) for x in (tokens, durs, ok))
            self.tok_off, self.n_tok, self.frame_off, self.n_frames, self.spk_id = (
                np.concatenate([old, new])
                for old, new in zip(
                    (self.tok_off, self.n_tok, self.frame_off, self.n_frames, self.spk_id), np.array(rows).T
                )
            )

    def split(self, name: str) -> np.ndarray:
        return np.array([i for i, c in enumerate(self.clips) if c["split"] == name], dtype=np.int64)

    def batch(
        self,
        idx: np.ndarray,
        crop: int,
        rng: np.random.Generator | None = None,
        window: int = 0,
        audio: bool = False,
    ) -> dict[str, np.ndarray]:
        """All tokens and one crop of ``crop`` frames per clip (from frame 0 without ``rng``).

        With ``window``, a window of that many frames is drawn uniformly from the clip and
        the crop is placed around it, so that the window has as much left context as
        possible and its full lookahead. ``win`` is the offset of the window in the crop.
        """
        n = self.n_frames[idx]
        u = np.zeros(len(idx)) if rng is None else rng.random(len(idx))
        last = np.maximum(n - (window or crop), 0)
        start = at = np.minimum((u * (last + 1)).astype(np.int64), last)
        if window:
            start = np.clip(at + window + LOOKAHEAD - crop, 0, np.maximum(n - crop, 0))
        frames = start[:, None] + np.arange(crop)
        f_mask = frames < n[:, None]
        rows = np.where(f_mask, self.frame_off[idx, None] + frames, 0)
        maps = np.where(f_mask, self.map_off[idx, None] + frames, 0)
        usable = f_mask & self.frame_ok[rows]

        n_tok = self.n_tok[idx]
        # A few distinct widths instead of dozens: the model caches its masks per length.
        tok = np.arange(-(-int(n_tok.max()) // 16) * 16)
        p_mask = tok < n_tok[:, None]
        toks = np.where(p_mask, self.tok_off[idx, None] + tok, 0)

        def take(a: np.ndarray, at: np.ndarray = rows, keep: np.ndarray = f_mask) -> np.ndarray:
            x = a[at]
            x[~keep] = 0
            return x

        out = {
            "ids": np.where(p_mask, self.tokens[toks], PAD_ID).astype(np.int64),
            "p_mask": p_mask.astype(np.float32),
            "durs": np.where(p_mask, self.durs[toks], 1).astype(np.float32),
            "spk": self.row_id[idx],
            "p2f": take(self.p2f, maps),
            "pos": take(self.pos, maps),
            "f_mask": f_mask.astype(np.float32),
            # What the losses may use: not the frames and tokens of badly spoken syllables.
            "frame_ok": usable.astype(np.float32),
            "token_ok": (p_mask & self.token_ok[toks]).astype(np.float32),
            "feats": take(self.feats),
            "starts": start,
        }
        if window:
            out["win"] = at - start
        if window or audio:
            out["wav"] = take(self.audio, keep=usable).reshape(len(idx), -1)
        return out

    def rare_tone_weights(self, idx: np.ndarray, low: float = 0.5, high: float = 3.0) -> np.ndarray:
        """Sampling weight per clip: mean inverse square-root frequency of its tone x rime pairs.

        On the 29,600 sentence corpus this doubles the exposure of pairs that occur less than
        30 times. The shares of the tones hardly move, because a clip has about 17 syllables.
        """
        clip = np.searchsorted(self.tok_off, self.rimes[:, 0], side="right") - 1
        keep = np.isin(clip, idx)
        clip = clip[keep]
        _, pair, count = np.unique(
            self.rimes[keep, 1:], axis=0, return_inverse=True, return_counts=True
        )
        n_syll = np.bincount(clip, minlength=len(self.clips))[idx]
        rarity = np.bincount(clip, count[pair] ** -0.5, len(self.clips))[idx] / np.maximum(n_syll, 1)
        rarity[n_syll == 0] = np.median(rarity)
        return np.clip(rarity / rarity.mean(), low, high)


def training_rows(
    pack: Pack, beginnings: float, new: float = 0.0, moods: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """(clip indices, sampling weights).

    The share ``new`` of the rows are clips of the second round (conversation, single words); at 0
    they are not used at all. Of the other rows, the share ``beginnings`` starts at an inner pause,
    and the rest are whole clips by rare tones. The voices take equal parts in the first two groups.
    The share ``moods`` of all rows are clips with a mood, as many for every mood of every voice.
    """
    if moods:
        idx, weights = training_rows(pack, beginnings, new)
        felt = np.array([i for i in pack.split("train") if pack.clips[i].get("mood")], dtype=np.int64)
        if not len(felt):
            raise ValueError("this pack has no clips with a mood")
        each = 1.0 / np.bincount(pack.row_id[felt])[pack.row_id[felt]]
        weights = np.concatenate([(1 - moods) * weights / weights.sum(), moods * each / each.sum()])
        idx = np.concatenate([idx, felt])
        return idx[weights > 0], weights[weights > 0]
    second = np.array([c.get("round", 1) > 1 for c in pack.clips])
    idx, extra = pack.split("train"), pack.split("beginning")
    idx = np.array([i for i in idx if not pack.clips[i].get("mood")], dtype=np.int64)
    late, idx, extra = idx[second[idx]], idx[~second[idx]], extra[~second[extra]]
    weights = pack.rare_tone_weights(idx)
    if beginnings and len(extra):
        per_voice = 1.0 / np.bincount(pack.spk_id[extra])[pack.spk_id[extra]]
        weights = np.concatenate([
            (1 - beginnings) * weights / weights.sum(), beginnings * per_voice / per_voice.sum()
        ])
        idx = np.concatenate([idx, extra])
    if not new:
        return idx, weights
    if not len(late):
        raise ValueError("this pack has no clips of the second round")
    # Within a voice, a source with four times as many clips gets twice as many rows: there are
    # far more sentences than single words.
    voice, source = pack.spk_id[late], np.array([pack.clips[i]["source"] for i in late])
    _, kind = np.unique(source, return_inverse=True)
    _, pair, count = np.unique(voice * 1000 + kind, return_inverse=True, return_counts=True)
    share = count[pair] ** -0.5
    share /= np.bincount(voice, share)[voice]
    weights = np.concatenate([(1 - new) * weights / weights.sum(), new * share / share.sum()])
    return np.concatenate([idx, late]), weights


def make_sampler(idx: np.ndarray, weights: np.ndarray, batch_size: int, seed: int):
    """step -> clip indices. Each epoch draws every clip ``weight`` times on average.

    Systematic resampling: a clip appears floor(w) or ceil(w) times, never by luck five
    times or not at all, and equal weights give a plain shuffled epoch.
    """
    n = len(idx)
    cum = np.cumsum(weights / weights.sum() * n)
    per_epoch = max(1, n // batch_size)

    @lru_cache(maxsize=2)
    def order(epoch: int) -> np.ndarray:
        rng = np.random.default_rng([seed, epoch])
        picks = np.searchsorted(cum, np.arange(n) + rng.random(), side="right")
        return rng.permutation(idx[np.minimum(picks, n - 1)])

    def at(step: int) -> np.ndarray:
        epoch, k = divmod(step, per_epoch)
        return order(epoch)[np.arange(k * batch_size, (k + 1) * batch_size) % n]

    return at


def to_device(batch: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    """Copy a batch to the device, then split the features and scale the audio there."""
    out = {}
    for k, v in batch.items():
        t = torch.from_numpy(v)
        out[k] = t.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else t
    f = out.pop("feats")
    out.update(mcep=f[..., :48], bap=f[..., 48:53], lf0=f[..., 53], voi=f[..., 54], energy=f[..., 55])
    if "wav" in out:
        out["wav"] = out["wav"].float() / 32768.0
    return out


def prefetch(make: Callable[[int], dict], start: int, stop: int, depth: int = 6) -> Iterator[tuple]:
    """Yield (step, make(step)); a background thread stays ``depth`` batches ahead."""
    q: queue.Queue = queue.Queue(depth)
    closed = threading.Event()

    def work() -> None:
        try:
            for step in range(start, stop):
                if closed.is_set():
                    return
                q.put(make(step))
        except BaseException as e:  # re-raised in the training loop
            q.put(e)

    threading.Thread(target=work, daemon=True).start()
    try:
        for step in range(start, stop):
            batch = q.get()
            if isinstance(batch, BaseException):
                raise batch
            yield step, batch
    finally:
        closed.set()
        while not q.empty():  # unblocks the thread if it waits in put()
            q.get_nowait()
