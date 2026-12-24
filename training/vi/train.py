"""Vietnamese trainer: warm start from the English release, then two phases.

    python -m training.vi.train --phase predictor --pack runs/vi/pack --out-dir runs/vi/predictor
    python -m training.vi.train --phase e2e --pack runs/vi/pack --out-dir runs/vi/e2e \
        --init runs/vi/predictor/checkpoints/predictor_latest.pt

``predictor`` trains the whole predictor jointly (durations, pitch, spectrum); ``e2e``
continues with predictor + vocoder on waveform losses and discriminators.

Output: ``checkpoints/<phase>_step<N>.pt`` (all are kept), ``<phase>_latest.pt`` and
``predictor_best.pt``, the one with the lowest mel error on the validation clips: EMA weights
in the release format of TorchBackend and export_onnx. ``resume.pt`` has everything that
``--resume`` needs; ``train_log.jsonl``, ``eval_log.jsonl`` and ``samples/`` tell the story.
To stop a run without losing a step, create the file ``STOP`` in its directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parametrize
from torch.nn.utils.parametrizations import weight_norm

from training.hub import save_wav
from training.hub import get_pt_model_path, get_vocab_path
from vivut.text.textnorm_vi import TONE_TOKENS, VI_TOKEN_IDS, embedding_warm_start
from training.models import ViVutPredictor, ViVutVocoder
from training.models.predictor import (
    LoopedXSASWABlock,
    apply_rope,
    exclusive_self_attention_proj,
)
from training.models.vocoder import COLOUR_DB, add_colour
from training.config import lr_scale
from training.dataset import HOP_80HZ
from training.discriminators import (
    MultiPeriodDiscriminator,
    disc_hinge_loss,
    feature_matching_loss,
    gen_hinge_loss,
)
from training.losses import delta_std_loss, masked_bce_logits, masked_l1
from training.train_vocoder import _mel_basis, _stft_mag
from training.vi.dataset import PAUSE_IDS, Pack, make_sampler, prefetch, to_device, training_rows

FS = 24000
SEMITONES = 12 / math.log(2)  # log-F0 -> semitones
MCD_DB = 10 / math.log(10) * math.sqrt(2)  # mel-cepstral distance -> dB
RESTART_DELAY_S = 30  # the driver needs some seconds after a reset

DEFAULTS = {
    "predictor": {"steps": 50000, "batch_size": 64, "crop_frames": 384, "lr": 1e-3, "warmup_steps": 1000},
    "e2e": {"steps": 64000, "batch_size": 32, "crop_frames": 192, "lr": 2e-4, "warmup_steps": 500},
}
# Every feature is in units of its own standard deviation, so the weights are comparable.
PREDICTOR_WEIGHTS = {"dur": 1.0, "lf0": 2.0, "voi": 0.5, "mcep": 4.0, "bap": 1.0, "energy": 0.5}
# "fm" is the mean over the 15 maps of the spectral discriminators: HiFi-GAN's 2 for a sum is 30 here.
# Parts of the predictor that phase e2e does not train. The voice vectors go through the FiLM layer
# and scale the decoder in each of its loops: the waveform losses, above all the adversarial one,
# made both grow without end (1.3 and 1.5 times at step 8,000), and all other losses rose with them.
FIXED_IN_E2E = ("voice_table", "dec_film")
# Losses that --w-pred strengthens in e2e. The spectrum also learns from the waveform, and holding it
# to the regression targets would keep it smooth.
HELD_IN_E2E = ("dur", "lf0", "voi")
AUDIO_WEIGHTS = {"mel": 15.0, "spec": 1.0, "adv": 1.0, "fm": 2.0}


# -- warm start -------------------------------------------------------------------------
def warm_start(ck: dict, base_vocab: dict[str, int], meta: dict, seed: int) -> ViVutPredictor:
    """Predictor for the tokens and voices of the pack, from the English release checkpoint."""
    old = ck["pred_state_dict"]
    sd = {k: v.clone() for k, v in old.items()}
    gen = torch.Generator().manual_seed(seed)

    def near(v: torch.Tensor) -> torch.Tensor:
        """The noise separates tones and voices that are copied from the same vector."""
        return v + 0.1 * v.std() * torch.randn(v.shape, generator=gen)

    for row, src in embedding_warm_start(base_vocab).items():
        sd["emb.weight"][row] = near(old["emb.weight"][src])
    # Voice names are <language><gender>_<name>.
    same_gender = [
        [i for i, v in enumerate(ck["voices"]) if v[1] == voice[1]] for voice in meta["voices"]
    ]
    sd["voice_table"] = torch.stack([near(old["voice_table"][i].mean(0)) for i in same_gender])

    # Normalize with the pack's statistics: the English buffers have std 1 for mcep 36-47
    # (true value 0.04), which would hide a quarter of the spectrum from a normalized loss.
    # The output layer is rescaled to match, so the warm-started function does not change.
    n_mcep = len(old["mcep_mean"])
    for name, rows in (("lf0", slice(0, 1)), ("mcep", slice(2, 2 + n_mcep))):
        mean, std = torch.tensor(meta[f"{name}_mean"]), torch.tensor(meta[f"{name}_std"])
        mean0, std0 = old[f"{name}_mean"], old[f"{name}_std"]
        sd["out_head.weight"][rows] *= (std0 / std).reshape(-1, 1)
        sd["out_head.bias"][rows] = (old["out_head.bias"][rows] * std0 + mean0 - mean) / std
        sd[f"{name}_mean"], sd[f"{name}_std"] = mean, std

    model = ViVutPredictor({**ck["predictor_config"], "num_speakers": len(meta["voices"])})
    model.load_state_dict(sd)
    return model


def load_models(path: str | Path, pack: Pack, seed: int) -> tuple[ViVutPredictor, ViVutVocoder, dict]:
    """Models from a release checkpoint; an English one is adapted to the pack first.

    A mood of the pack that the checkpoint does not have gets a new row in the voice table, a copy
    of its voice. The rows of the checkpoint keep their places.
    """
    ck = torch.load(path, map_location="cpu", weights_only=True)
    rows = list(pack.voices)
    if ck.get("lang") == "vi":
        known = list(ck["voices"])
        if known[: len(pack.voices)] != pack.voices:
            raise ValueError(f"{path} has voices {known}, the pack has {pack.voices}")
        rows = known + [r for r in getattr(pack, "rows", ()) if r not in known]
        state = dict(ck["pred_state_dict"])
        start = [known.index(r if r in known else r.split("-")[0]) for r in rows]
        state["voice_table"] = state["voice_table"][start].clone()
        predictor = ViVutPredictor({**ck["predictor_config"], "num_speakers": len(rows)})
        predictor.load_state_dict(state)
    else:
        base_vocab = json.loads(Path(get_vocab_path()).read_text(encoding="utf-8"))
        predictor = warm_start(ck, base_vocab, pack.meta, seed)
    vocoder = ViVutVocoder(ck["vocoder_config"])
    vocoder.load_state_dict(ck["vocoder_state_dict"])
    source = {"path": str(path), "lang": ck.get("lang", "en"), "step": ck.get("step"), "rows": rows}
    if "colour" in ck:  # a new row starts with the colour of its voice, that is none
        shades = ck["colour"]
        source["colour"] = torch.cat([shades, shades.new_zeros(len(rows) - len(shades), shades.shape[1])])
    return predictor, vocoder, source


def with_colour(model: ViVutPredictor, feats: tuple, voice: torch.Tensor) -> tuple:
    """Features of voices [B, 224 + 6]: the last numbers of a voice are its colour, an offset of the
    first mel-cepstra (add_colour).

    The vector alone cannot make a voice brighter: in the locked model, one that is fitted to nothing
    else gains 0.8 dB of 3 and raises the pitch by two semitones. A voice without a colour stays as it is.
    """
    if voice.shape[1] == model.voice_dim:
        return tuple(feats)
    lf0, voi, mcep, *rest = feats
    return (lf0, voi, add_colour(mcep, voi, voice[:, model.voice_dim :]), *rest)


class Moods(nn.Module):
    """Voice vectors of the moods: the voice + the direction of the mood, which all voices share +
    a small part of its own.

    A shared direction keeps the speaker better than one per voice. The row "<voice>-moc" is the voice
    as another system speaks it: if the pack has it, the moods of this voice come from that system,
    and their vectors start from there. At run time only mood row - reference row counts.
    A row may be longer than a voice vector: what follows is the colour of the mood (with_colour).
    """

    def __init__(self, rows: list[str], n_voices: int, table: torch.Tensor) -> None:
        super().__init__()
        extra = [r.split("-", 1) for r in rows[n_voices:]]
        self.names = sorted({mood for _, mood in extra} - {"moc"})
        at = {tuple(e): i for i, e in enumerate(extra)}
        index = {
            "voice": [rows.index(voice) for voice, _ in extra],
            "mood": [self.names.index(mood) if mood in self.names else -1 for _, mood in extra],
            "moc": [at.get((voice, "moc"), -1) if mood != "moc" else -1 for voice, mood in extra],
        }
        for name, x in index.items():
            self.register_buffer(name, torch.tensor(x, dtype=torch.long), persistent=False)
        self.n_voices = n_voices
        # What the table has already (a run that goes on from an earlier one), split into both parts.
        start = table[n_voices:].detach().clone() - table[self.voice.to(table.device)].detach()
        start = start - torch.where((self.moc >= 0)[:, None].to(table.device), start[self.moc], 0.0)
        shared = [start[self.mood == m].mean(0) for m in range(len(self.names))]
        self.shared = nn.Parameter(torch.stack(shared) if shared else start.new_zeros(0, table.shape[1]))
        self.own = nn.Parameter(start - self._pick(self.shared, self.mood))
        self.register_buffer("size", table[:n_voices].detach().square().mean())  # of a voice vector

    @staticmethod
    def _pick(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:  # zeros for the index -1
        return torch.cat([x, x.new_zeros(1, x.shape[1])])[index]

    def table(self, table: torch.Tensor) -> torch.Tensor:
        """The whole voice table; the voices themselves are taken as they are."""
        voices = table[: self.n_voices].detach()
        moods = voices[self.voice] + self.own + self._pick(self.own, self.moc) + self._pick(self.shared, self.mood)
        return torch.cat([voices, moods])

    def penalty(self) -> torch.Tensor:
        """Squared size of the parts against a voice vector; a part that only one voice has counts
        ten times as much as a shared one. A reference row is no mood and costs nothing."""
        mood = self.mood >= 0
        shared, own = self.shared.square().mean(1).sum(), self.own[mood].square().mean(1).sum()
        return (shared + 10.0 * own) / self.size

    @torch.no_grad()
    def sizes(self) -> dict[str, float]:
        """Size of every direction, and of the parts of the voices, against a voice vector."""
        rms = lambda x: float((x.square().mean() / self.size).sqrt())
        out = {name: round(rms(self.shared[i]), 3) for i, name in enumerate(self.names)}
        return {**out, "own": round(rms(self.own[self.mood >= 0]), 3)} if self.names else out


def mood_statistics(
    model: ViVutPredictor, log_dur: torch.Tensor, raw: torch.Tensor, b: dict, mood: torch.Tensor
) -> torch.Tensor:
    """How far the model is from what a mood does on average to the height of the voice, the range of
    its melody and the pace.

    Where an actor raises the voice cannot be told from the text, and the best guess for something
    that cannot be foreseen is flat: with the other losses alone the melody of a mood hardly gets
    wider. The averages over many clips do not have this problem. ``mood`` [B] is the group of each
    clip. The mean difference of a group is squared, so that its gradient has no bias from the few
    clips in a batch.
    """
    voiced = b["frame_ok"] * (b["voi"] > 0.5)
    n = voiced.sum(1).clamp(min=1.0)

    def mean(x: torch.Tensor) -> torch.Tensor:  # [B, T, ...] over the voiced frames of each clip
        return (x * voiced.view(*voiced.shape, *[1] * (x.ndim - 2))).sum(1) / n.view(-1, *[1] * (x.ndim - 2))

    def spread(x: torch.Tensor) -> torch.Tensor:
        return 0.5 * torch.log(mean((x - mean(x)[:, None]).square()) + 1e-3)

    said = b["token_ok"] * ~torch.isin(b["ids"], torch.tensor([0, *PAUSE_IDS, 16], device=n.device))
    lf0 = (b["lf0"] - model.lf0_mean) / model.lf0_std
    miss = torch.stack([  # in units that are about equally easy to hear
        (mean(raw[..., 0]) - mean(lf0)) * model.lf0_std * SEMITONES,
        (spread(raw[..., 0]) - spread(lf0)) / 0.1,
        (torch.log((log_dur.exp() * said).sum(1) + 1.0) - torch.log((b["durs"] * said).sum(1) + 1.0)) / 0.05,
    ], dim=1)
    count = torch.zeros(int(mood.max()) + 1, device=n.device).index_add(0, mood, torch.ones_like(n))
    total = miss.new_zeros(len(count), miss.shape[1]).index_add(0, mood, miss)
    return (total / count.clamp(min=1.0).unsqueeze(1)).square().sum() / (count > 0).sum() / miss.shape[1]


def widen(vocoder: ViVutVocoder, **sizes: int) -> ViVutVocoder:
    """The same vocoder with more hidden units (``head_mid``, ``mid_dim``; 0 = as they are).

    It sounds the same at first: the weights from the new units to the next layer are 0. They get
    a gradient at once, because the units themselves start with random weights.
    """
    small = vocoder.state_dict()
    config = vocoder.config()
    config.update({k: max(n, config[k]) for k, n in sizes.items()})
    wide = ViVutVocoder(config)
    state = wide.state_dict()
    for k, v in small.items():
        if state[k].shape != v.shape:
            x = state[k].clone()
            if x.ndim > 1:
                x[:, v.shape[1] :] = 0
            x[tuple(slice(n) for n in v.shape)] = v
            v = x
        state[k] = v
    wide.load_state_dict(state)
    return wide


# -- forward ----------------------------------------------------------------------------
def run_block(
    block: LoopedXSASWABlock, x: torch.Tensor, mask: torch.Tensor, film: torch.Tensor | None = None,
    start: torch.Tensor | None = None,
) -> torch.Tensor:
    """``block(x, mask, film)`` with one attention kernel per loop.

    The model cuts the window into chunks with a dozen small kernels each. The CPU could not
    launch them fast enough: the GPU was busy for 14 of the 76 ms of a predictor step.

    ``start`` [B] is the position of the first frame of each crop in its clip. The sinks have no
    position, so what a frame takes from them depends on its own, and speech is synthesized with
    the positions of the whole sentence.
    """
    bsz, n, dim = x.shape
    pos = torch.arange(n, device=x.device)
    if start is None:
        cos, sin = block._rope_cos_sin(pos)
    else:
        cos, sin = (t[0, 0][:, None] for t in block._rope_cos_sin(start[:, None] + pos))  # [B, 1, n, dim]
    ahead = pos - pos[:, None]  # [query, key]
    near = (ahead > -block.window) & (ahead <= block.lookahead) & (mask[:, None, None] > 0)
    visible = F.pad(near, (block.num_sinks, 0), value=True)
    h = x
    for i in range(block.num_loops):
        h_in = block._film(block.norm1(h + block.loop_emb[i]), i, film)
        qkv = block.qkv(h_in).view(bsz, n, 3, block.num_heads, -1).permute(2, 0, 3, 1, 4)
        (q, k), v = apply_rope(qkv[:2], cos, sin), qkv[2]
        y = F.scaled_dot_product_attention(
            q,
            torch.cat((block.sink_k[i].expand(bsz, -1, -1, -1), k), dim=2),
            torch.cat((block.sink_v[i].expand(bsz, -1, -1, -1), v), dim=2),
            attn_mask=visible,
        )
        z = exclusive_self_attention_proj(y, v).transpose(1, 2).reshape(bsz, n, dim)
        h = h + block.out_proj(z)
        h = h + block.ffn(block.norm2(h))
    return h * mask.unsqueeze(-1)


def predict(
    model: ViVutPredictor, b: dict, amp, table: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, tuple, torch.Tensor]:
    """(log durations, normalized decoder outputs, the features they stand for, voice vectors).

    ``table`` takes the place of the voice table of the model; its rows may have a colour as well.
    Only the attention trunks run under autocast. The heads stay in float32: bf16 has
    steps of 1/64 at the size of a log duration, and of 1/256 in a voicing near 1.
    """
    table = model.voice_table if table is None else table
    voice = table[b["spk"]]
    enc_spk, spk = model.split_voice(voice[:, : model.voice_dim], model.enc_dim)
    with amp():
        x = model.emb(b["ids"]) + enc_spk.unsqueeze(1)
        enc = run_block(model.encoder, x * b["p_mask"].unsqueeze(-1), b["p_mask"])
        exp = enc.gather(1, b["p2f"].unsqueeze(-1).expand(-1, -1, enc.shape[-1]))
        h = model._decoder_hidden(exp, b["pos"], spk) * b["f_mask"].unsqueeze(-1)
        h = run_block(model.decoder, h, b["f_mask"], model._film_from_voice(spk), b["starts"])
    raw = model.out_head(h.float())
    return model.dur_head(enc.float()).squeeze(-1), raw, with_colour(model, model._split_outputs(raw), voice), spk


@torch.no_grad()
def fit_colour(model: ViVutPredictor, pack: Pack, clips: np.ndarray, device: torch.device) -> torch.Tensor:
    """Colours [rows, 6] of the moods, measured: how much more their clips have in the first mel-cepstra
    of the voiced frames than the model gives them with their vectors, against the same for the voice.

    The model knows the words and what the vector does to the sound, so the rest is what is missing.
    (The difference of the clips alone was too small by what the vectors darken: 1.5 dB.)
    """
    rows = pack.row_id[clips]
    some = [(c := clips[rows == r])[:: max(1, len(c) // 64)] for r in np.unique(rows)]
    some = np.concatenate(some)[np.argsort(pack.n_frames[np.concatenate(some)], kind="stable")]
    missing = torch.zeros(len(pack.rows), len(COLOUR_DB), device=device)
    frames = torch.zeros(len(pack.rows), 1, device=device)
    for part in np.array_split(some, math.ceil(len(some) / 16)):
        b = to_device(pack.batch(part, int(pack.n_frames[part].max())), device)
        feats = predict(model, b, lambda: torch.autocast(device.type, enabled=False))[2]
        voiced = (b["frame_ok"] * (b["voi"] > 0.5)).unsqueeze(-1)
        miss = (b["mcep"] - feats[2])[..., 1 : 1 + len(COLOUR_DB)] * voiced
        missing.index_add_(0, b["spk"], miss.sum(1))
        frames.index_add_(0, b["spk"], voiced.sum(1))
    missing /= frames.clamp(min=1.0)
    voice = torch.tensor([pack.rows.index(r.split("-")[0]) for r in pack.rows], device=device)
    return (missing - missing[voice]) * (frames > 0)  # a mood without clips has none


# -- losses -----------------------------------------------------------------------------
def duration_loss(log_dur: torch.Tensor, durs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Gamma deviance: like a squared log error for small errors, but unbiased.

    A squared log error learns the geometric mean, which is shorter than the mean: the
    speech came out 12% too fast.
    """
    miss = torch.log(durs) - log_dur
    return 2 * masked_l1(miss.exp() - 1 - miss, torch.zeros_like(miss), mask)


def contour_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Level + frame delta + range, plus the movement over 50 and 150 ms.

    A tone is a movement: a contour can be close in level everywhere and still be the
    wrong tone. Frame-to-frame deltas alone are mostly F0 tracker noise.
    """
    loss = delta_std_loss(pred, target, mask)
    for lag in (4, 12):
        both = mask[:, lag:] * mask[:, :-lag]
        move = (pred[:, lag:] - pred[:, :-lag]) - (target[:, lag:] - target[:, :-lag])
        loss = loss + 0.5 * masked_l1(move, torch.zeros_like(move), both)
    return loss


def predictor_losses(
    model: ViVutPredictor, log_dur: torch.Tensor, raw: torch.Tensor, feats: tuple, b: dict
) -> dict[str, torch.Tensor]:
    """Losses on the normalized outputs, averaged over frames and coefficients.

    The latents have no target here: they feed the vocoder and are trained in ``e2e``.
    """
    mask, end = b["frame_ok"], 2 + model.n_mcep
    # Unvoiced frames keep a small weight: their F0 is interpolated, but the vocoder reads it.
    voiced = mask * (0.1 + 0.9 * b["voi"])
    return {
        "dur": duration_loss(log_dur, b["durs"], b["token_ok"]),
        "lf0": contour_loss(raw[..., 0], (b["lf0"] - model.lf0_mean) / model.lf0_std, voiced),
        "voi": masked_bce_logits(raw[..., 1], b["voi"], mask),
        "mcep": masked_l1(raw[..., 2:end], (b["mcep"] - model.mcep_mean) / model.mcep_std, mask)
        / model.n_mcep,
        "bap": masked_l1(feats[3], b["bap"], mask) / model.n_bap,
        "energy": delta_std_loss(raw[..., -1], b["energy"], mask),
    }


def render(
    vocoder: ViVutVocoder, feats: tuple, spk: torch.Tensor, b: dict, teacher_mix: float = 0.0
) -> torch.Tensor:
    """Waveform of the crops, in float32 (FFT, phase, exp), silent where ``wav`` of the batch is:
    after the end of a clip and in the syllables that no loss may use.

    The pitch learns only from its own loss. Through the accumulated phase, waveform losses
    send it a gradient 40 times larger than all others, and in random directions: the cosine
    with the way to the teacher's pitch was 0.00 to 0.04 for the mel and the phonetic loss.
    ``teacher_mix`` is the share of clips that are rendered from the teacher's features (the
    latents are always predicted).
    """
    lf0, voi, mcep, bap, latent, energy = feats
    lf0, n = lf0.detach(), round(teacher_mix * len(lf0))
    if n:
        lf0, voi, mcep, bap, energy = (
            torch.cat([b[k][:n], x[n:]])
            for k, x in (("lf0", lf0), ("voi", voi), ("mcep", mcep), ("bap", bap), ("energy", energy))
        )
    wav = vocoder(lf0, voi, mcep, bap, latent, energy, spk)
    return wav * b["frame_ok"].repeat_interleave(HOP_80HZ, 1)


def cqt_kernel(fmin: float = 80.0, octaves: int = 7, bins: int = 24, longest: int = 4096) -> torch.Tensor:
    """[longest, 2 * octaves * bins]: cosine and sine parts of windowed tones, constant Q.

    ``longest`` (0.17 s) limits the windows of the lowest octaves to the length of a syllable.
    """
    f = fmin * 2.0 ** (np.arange(octaves * bins) / bins)
    length = np.minimum(FS / f / (2 ** (1 / bins) - 1), longest)
    t = np.arange(longest)[:, None] - (longest - 1) / 2
    window = np.where(np.abs(t) < length / 2, 0.5 + 0.5 * np.cos(2 * np.pi * t / length), 0.0)
    window /= np.sqrt((window**2).sum(0))
    phase = 2 * np.pi * f * t / FS
    kernel = np.concatenate([window * np.cos(phase), window * np.sin(phase)], axis=1)
    return torch.from_numpy(kernel.astype(np.float32))


@lru_cache
def mel_bands(n_fft: int, bands: int, device: torch.device) -> torch.Tensor:  # [bins, bands]
    """The repo's mel filters, flat out to DC and Nyquist: a bin without weight drifts unseen."""
    fb = _mel_basis(bands, n_fft)
    fb[0, : int(fb[0].argmax())] = 1.0
    fb[-1, int(fb[-1].argmax()) :] = 1.0
    return fb.T.to(device)


def log_bands(mag: torch.Tensor, n_fft: int, bands: int) -> torch.Tensor:  # [B, bins, T] -> [B, T, bands]
    """Log-mel spectrum with a floor about 75 dB below the peak of a clip.

    With the floor of the English recipe (1e-6) half of the error came from cells more than
    60 dB below the peak, which nobody hears.
    """
    power = mag.square().transpose(1, 2) @ mel_bands(n_fft, bands, mag.device)
    return torch.log(power + 1e-4 * n_fft / 1024)


def spectral_losses(fake: torch.Tensor, real: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(log-mel L1, magnitude L1) over three window lengths: bursts need short ones, harmonics long ones."""
    mel = spec = 0.0
    for n_fft, bands in ((512, 40), (1024, 80), (2048, 120)):
        a, b = (_stft_mag(x, n_fft, n_fft // 4) for x in (fake, real))
        mel = mel + F.l1_loss(log_bands(a, n_fft, bands), log_bands(b, n_fft, bands)) / 3
        spec = spec + F.l1_loss(a, b) / 3
    return mel, spec


VALLEY_BANDS = (500.0, 1000.0, 2000.0, 3000.0, 4000.0, 6000.0, 8000.0)


def harmonic_ratio(wav: torch.Tensor, f0: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
    """Log energy at the harmonics minus log energy half way between them: [B, M, bands].

    ``at`` [B, M] are frames, ``f0`` [B, M] their pitch in Hz. The window has five periods: long
    enough to show the gaps for every voice, and as short as possible, because the pitch moves.
    Its leakage hides noise that is more than about 28 dB below the harmonics.
    """
    n_fft, half = 2048, 2.5 * FS / f0.unsqueeze(-1)
    n = torch.arange(n_fft, device=wav.device)
    x = F.pad(wav, (n_fft // 2, n_fft // 2)).unsqueeze(1).expand(-1, at.shape[1], -1)
    x = x.gather(2, at.unsqueeze(-1) * HOP_80HZ + HOP_80HZ // 2 + n)
    away = n - (n_fft - 1) / 2
    x = x * 0.5 * (1 + torch.cos(math.pi * away / half)) * (away.abs() < half)
    power = torch.view_as_real(torch.fft.rfft(x)).square().sum(-1)

    k = torch.arange(1, int(VALLEY_BANDS[-1] / 60) + 1, device=wav.device)
    band = torch.bucketize(k * f0.unsqueeze(-1), torch.tensor(VALLEY_BANDS, device=wav.device), right=True)
    energy = []
    for shift in (0.0, 0.5):
        bins = torch.round((k + shift) * f0.unsqueeze(-1) * n_fft / FS).long().clamp(max=n_fft // 2)
        total = power.new_zeros(*f0.shape, len(VALLEY_BANDS) + 1).scatter_add(2, band, power.gather(2, bins))
        energy.append(torch.log(total[..., 1:-1] + 1e-6))  # without what is below and above the bands
    return energy[0] - energy[1]


def valley_loss(fake: torch.Tensor, real: torch.Tensor, lf0: torch.Tensor, b: dict) -> torch.Tensor:
    """How far the harmonics stand out of the noise, against the teacher, in steady voiced frames.

    ``lf0`` is the pitch of ``fake``. The mel loss hardly sees this: after round 1 the voice with
    the highest pitch was 6 dB too noisy between its harmonics at 1 to 2 kHz, and all voices were
    2 to 5 dB too harmonic above 6 kHz.
    """
    both = torch.stack([lf0, b["lf0"]])
    ok = b["frame_ok"] * (b["voi"] > 0.5)
    ok = -F.max_pool1d(-ok.unsqueeze(1), 7, 1, 3).squeeze(1)  # so are the three frames on each side
    ok = ok * F.pad(((both[..., 4:] - both[..., :-4]).abs().amax(0) < 0.02).float(), (2, 2))
    # The same number of frames per row, spread over the crop: a count would stall the GPU.
    spread = torch.arange(ok.shape[1], device=ok.device) * 0.618034 % 1
    score, at = (ok * (1 + spread)).topk(min(8, ok.shape[1]), dim=1)
    f0 = both.exp().gather(2, at.expand(2, -1, -1))
    with torch.no_grad():
        target = harmonic_ratio(real, f0[1], at)
    miss = harmonic_ratio(fake, f0[0], at) - target
    return masked_l1(miss, torch.zeros_like(miss), (score > 0).float()) / miss.shape[-1]


class SpecDiscriminator(nn.Module):
    """Strided 2-D convolutions on compressed magnitudes of an STFT, or of a constant-Q
    transform (``n_fft`` 0; one scale of MS-SB-CQT, arXiv 2311.14957).

    ``training.discriminators.ResolutionDiscriminator`` keeps the full resolution in every
    layer, which is over 90% of the cost of a step. Strides make this one 20 times cheaper.
    """

    def __init__(self, n_fft: int, channels: int = 64) -> None:
        super().__init__()
        self.n_fft = n_fft
        if not n_fft:
            self.register_buffer("kernel", cqt_kernel(), persistent=False)
        kernels = ((7, 5), (5, 3), (5, 3), (3, 3), (3, 3))  # (frequency, time)
        strides = ((2, 2), (2, 1), (2, 2), (2, 1), (2, 2))
        self.convs = nn.ModuleList(
            weight_norm(nn.Conv2d(channels if i else 1, channels, k, s, (k[0] // 2, k[1] // 2)))
            for i, (k, s) in enumerate(zip(kernels, strides))
        )
        self.post = weight_norm(nn.Conv2d(channels, 1, 3, padding=1))

    @torch.autocast("cuda", enabled=False)  # bf16 rounding of loud lows would cover weak highs
    def magnitudes(self, wav: torch.Tensor) -> torch.Tensor:  # [B, bins, frames]
        if self.n_fft:
            return _stft_mag(wav, self.n_fft, self.n_fft // 4)
        half = len(self.kernel) // 2
        x = F.pad(wav.unsqueeze(1), (half, half), mode="reflect").squeeze(1)
        re, im = (x.unfold(-1, len(self.kernel), 128) @ self.kernel).transpose(1, 2).chunk(2, dim=1)
        return torch.sqrt(re.square() + im.square() + 1e-9)

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        # The power law lifts weak consonant noise next to loud vowels.
        x = self.magnitudes(wav).pow(0.3).unsqueeze(1)
        maps = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            maps.append(x)
        return self.post(x).flatten(1), maps


class Discriminators(nn.Module):
    def __init__(self, cqt: bool = False) -> None:
        super().__init__()
        self.period = MultiPeriodDiscriminator((2, 3, 5, 7, 11), (16, 64, 128))
        self.spec = nn.ModuleList(
            SpecDiscriminator(n) for n in ((512, 1024, 2048, 0) if cqt else (512, 1024, 2048))
        )

    def forward(self, wav: torch.Tensor) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        outs, maps = self.period(wav)
        for disc in self.spec:
            out, fmap = disc(wav)
            outs.append(out)
            maps.append(fmap)
        return outs, maps


def guarded_step(
    opt: torch.optim.Optimizer, loss: torch.Tensor, max_norm: float
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Clip and step, but leave everything as it is if the loss or the gradient is not finite.

    Every parameter group is clipped on its own: large gradients of the vocoder must not
    shrink those of the predictor. Returns (gradient norm of each group, 1.0 if skipped
    else 0.0). On CUDA the decision is made on the
    device, the way GradScaler does it for fused optimizers: asking for it here would stall
    the CPU, which has to launch the next kernels meanwhile.
    """
    norms = [torch.nn.utils.clip_grad_norm_(g["params"], max_norm) for g in opt.param_groups]
    bad = 1.0 - torch.isfinite(loss.detach() + sum(norms)).float()  # a NaN target can leave them finite
    if opt.defaults["fused"]:
        opt.found_inf = bad
        opt.step()
        del opt.found_inf
    elif not bad:
        opt.step()
    return norms, bad


class AudioLosses:
    """Waveform losses of phase ``e2e``. Each call also trains the discriminators."""

    def __init__(self, args: argparse.Namespace, amp, device: torch.device) -> None:
        self.args, self.amp = args, amp
        self.disc = Discriminators(args.cqt).to(device)
        self.opt = torch.optim.AdamW(
            self.disc.parameters(), lr=args.lr_d, betas=(0.8, 0.99), fused=device.type == "cuda"
        )
        self.weights = {**AUDIO_WEIGHTS, "adv": args.w_adv, "fm": args.w_fm, "valley": args.w_valley}
        self.recognizer = self.perceptual = None
        if args.phonetic:
            from training.vi import recognizer

            self.recognizer = recognizer
            self.phone_model = recognizer.load_recognizer(args.phonetic, device)
            self.weights.update(seg=args.w_phon, tone=args.w_phon)
        if args.w_wss or args.w_utmos:
            from training.perceptual import PerceptualLosses

            self.perceptual = PerceptualLosses(device, wss=args.w_wss > 0, utmos=args.w_utmos > 0)
            self.weights.update(wss=args.w_wss, utmos=args.w_utmos)

    def _train_disc(self, fake: torch.Tensor, real: torch.Tensor, lr: float) -> dict[str, torch.Tensor]:
        with self.amp():
            outs, _ = self.disc(torch.cat([real, fake.detach()]))
        real_outs, fake_outs = zip(*(o.float().chunk(2) for o in outs))
        loss = disc_hinge_loss(real_outs, fake_outs)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.param_groups[0]["lr"] = lr
        _, bad = guarded_step(self.opt, loss, 1.0)
        return {"disc": loss, "disc_skipped": bad}

    def __call__(
        self, step: int, fake: torch.Tensor, b: dict, lr: float, lf0: torch.Tensor
    ) -> tuple[dict, dict]:
        """(generator losses, values that are only logged). ``lf0``: the pitch of ``fake``."""
        args, real, bsz = self.args, b["wav"], fake.shape[0]
        mel, spec = spectral_losses(fake, real)
        losses = {"mel": mel, "spec": spec}
        if args.w_valley:
            losses["valley"] = valley_loss(fake, real, lf0, b)

        # The discriminators see a short window; the rest of the crop is context.
        rows = b["win"][:, None] + torch.arange(args.window_frames, device=fake.device)
        rows = rows.unsqueeze(-1).expand(-1, -1, HOP_80HZ)
        fake_w, real_w = (
            x.view(bsz, -1, HOP_80HZ).gather(1, rows).reshape(bsz, -1) for x in (fake, real)
        )
        against = bool(args.w_adv or args.w_fm)
        logged = self._train_disc(fake_w, real_w, lr) if against else {}

        # The discriminators start from scratch: until they have learned something, their
        # gradient (and the phonetic one, on unfamiliar audio) would only damage the vocoder.
        ramp = min(max((step - args.adv_start) / max(args.adv_ramp, 1), 0.0), 1.0)
        if ramp > 0 and against:
            self.disc.requires_grad_(False)
            with self.amp(), parametrize.cached():  # weight norm once for both passes
                outs, maps = self.disc(fake_w)
                with torch.no_grad():
                    _, real_maps = self.disc(real_w)
                # Not the maps of the period discriminators: they see the phase, which this vocoder
                # cannot choose. The same sound with another phase is as far away as silence there.
                n = len(self.disc.period.discs)
                losses["fm"] = ramp * feature_matching_loss(maps[n:], real_maps[n:])
            losses["adv"] = ramp * gen_hinge_loss([o.float() for o in outs])
            self.disc.requires_grad_(True)
        if ramp > 0 and self.recognizer:
            labels = (
                torch.where(b["frame_ok"] > 0, y.gather(1, b["p2f"]), -100)
                for y in self.recognizer.token_labels(b["ids"])
            )
            phon = self.recognizer.phonetic_loss(self.phone_model, fake, real, *labels)
            losses.update({k: ramp * v for k, v in phon.items()})
        if self.perceptual:
            losses.update(self.perceptual(fake, real, FS))
        return losses, logged


# -- weight averaging -------------------------------------------------------------------
class Ema:
    """Moving average of the trained weights: this is what gets evaluated and released."""

    def __init__(self, params: list[torch.nn.Parameter], decay: float) -> None:
        self.params, self.decay = params, decay
        self.avg = [p.detach().clone() for p in params]

    @torch.no_grad()
    def update(self, step: int) -> None:
        decay = min(self.decay, (step + 1) / (step + 10))
        torch._foreach_lerp_(self.avg, self.params, 1 - decay)

    @contextmanager
    def applied(self):
        live = [p.detach().clone() for p in self.params]
        with torch.no_grad():
            torch._foreach_copy_(self.params, self.avg)
        try:
            yield
        finally:
            with torch.no_grad():
                torch._foreach_copy_(self.params, live)


# -- validation -------------------------------------------------------------------------
def fixed_clips(pack: Pack, split: str, n: int) -> np.ndarray:
    """The first clips of a split, the same number for each voice."""
    idx = pack.split(split)
    spk = pack.spk_id[idx]
    per_voice = max(1, n // len(pack.voices))
    return np.concatenate([idx[spk == s][:per_voice] for s in range(len(pack.voices))])


def frame_mel(wav: torch.Tensor) -> torch.Tensor:  # [B, T * 300] -> [B, T + 1, 80]
    return log_bands(_stft_mag(wav, 1024, HOP_80HZ), 1024, 80)


def _errors(ref: dict, lf0: torch.Tensor, mcep: torch.Tensor, wav: torch.Tensor) -> dict[str, float]:
    """Errors per reference frame; the synthesized side is already aligned to the reference."""
    voiced = ref["voi"] > 0.5
    f0 = (lf0 - ref["lf0"]).abs() * SEMITONES
    out = {
        "mcd": MCD_DB * (mcep - ref["mcep"])[:, 1:].norm(dim=-1).mean(),
        "mel": (wav - ref["mel"]).abs().mean(),
    }
    if voiced.sum() > 1:
        out["f0"] = f0[voiced].mean()
        out["f0_spread"] = lf0[voiced].std() / ref["lf0"][voiced].std().clamp(min=1e-3)
        for name in TONE_TOKENS:
            at = voiced & (ref["tone"] == VI_TOKEN_IDS[name])
            if at.any():
                out[f"f0{name}"] = f0[at].mean()
    return {k: float(v) for k, v in out.items()}


@torch.no_grad()  # not inference_mode: windows and masks are cached and reused in training
def evaluate(
    predictor: ViVutPredictor,
    vocoder: ViVutVocoder,
    pack: Pack,
    idx: np.ndarray,
    device: torch.device,
    sample_prefix: Path | None = None,
    table: torch.Tensor | None = None,
) -> dict[str, dict[str, float]]:
    """{"all" or voice: mean metrics per clip}.

    ``tf_*``: teacher durations. The rest is what a listener gets: text ids in, predicted
    durations, compared with the teacher after warping each token to the teacher's length.
    F0 errors are in semitones over voiced frames, ``mcd`` in dB, ``mel`` in nats of power.
    ``f0_spread`` is the student's F0 range divided by the teacher's: below 1, tones are flat.
    """
    rows: list[tuple[str, dict[str, float]]] = []
    for part in np.array_split(idx, math.ceil(len(idx) / 8)):
        b = to_device(pack.batch(part, int(pack.n_frames[part].max()), audio=True), device)
        off = lambda: torch.autocast(device.type, enabled=False)
        log_dur, raw, feats, spk = predict(predictor, b, off, table)
        val = predictor_losses(predictor, log_dur, raw, feats, b)
        val = {f"loss_{k}": float(v) for k, v in val.items()}
        wav, mel = frame_mel(vocoder(*feats, spk)), frame_mel(b["wav"])
        tone = torch.from_numpy(pack.tone_of[pack.tok_off[part, None] + b["p2f"].cpu().numpy()])
        for i, c in enumerate(part):
            t, n = int(pack.n_frames[c]), int(pack.n_tok[c])
            ref = {k: b[k][i, :t] for k in ("lf0", "voi", "mcep")}
            ref.update(mel=mel[i, :t], tone=tone[i, :t].to(device))
            row = dict(val)
            tf = _errors(ref, feats[0][i, :t], feats[2][i, :t], wav[i, :t])
            row.update({f"tf_{k}": tf[k] for k in ("f0", "f0_spread", "mcd", "mel") if k in tf})

            ids, sid, p2f = b["ids"][i : i + 1, :n], b["spk"][i : i + 1], b["p2f"][i, :t]
            if table is None:
                durs, *syn = predictor.infer_single(ids, sid)
            else:
                durs, *syn = predictor.infer_from_voice(ids, table[sid, : predictor.voice_dim])
                syn = with_colour(predictor, syn, table[sid])
            audio = vocoder(*syn, spk[i : i + 1])
            d = b["durs"][i, :n]
            frac = (torch.arange(t, device=device) - (d.cumsum(0) - d)[p2f] + 0.5) / d[p2f]
            warp = (durs.cumsum(0) - durs)[p2f] + (frac * durs[p2f]).long()
            row.update(_errors(ref, syn[0][0, warp], syn[2][0, warp], frame_mel(audio)[0, warp]))
            phones = torch.from_numpy(~pack.is_tone[pack.tok_off[c] : pack.tok_off[c] + n]).to(device)
            pair = torch.stack([durs[phones].float(), d[phones]])
            row.update(
                dur_mae=float((pair[0] - pair[1]).abs().mean()),
                dur_r=float(torch.corrcoef(pair)[0, 1]),
                dur_ratio=float(durs.sum() / t),
            )
            name = pack.rows[pack.row_id[c]]
            if sample_prefix and all(name != v for v, _ in rows):
                clip = pack.clips[c]["id"]
                save_wav(f"{sample_prefix}_{clip}.wav", audio[0].cpu().numpy(), FS)
                save_wav(sample_prefix.parent / f"ref_{clip}.wav", b["wav"][i, : t * HOP_80HZ].cpu().numpy(), FS)
            rows.append((name, row))

    def mean(of: list[dict[str, float]]) -> dict[str, float]:
        keys = dict.fromkeys(k for r in of for k in r)
        return {k: round(float(np.nanmean([r[k] for r in of if k in r])), 4) for k in keys}

    out = {"all": mean([r for _, r in rows])}
    out.update({v: mean([r for w, r in rows if w == v]) for v in dict.fromkeys(w for w, _ in rows)})
    return out


# -- training loop ----------------------------------------------------------------------
def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train the Vietnamese ViVut-TTS")

    def by_phase(flag: str, kind: type, text: str = "") -> None:
        key = flag.lstrip("-").replace("-", "_")
        default = ", ".join(f"{phase} {d[key]:g}" for phase, d in DEFAULTS.items())
        ap.add_argument(flag, type=kind, default=None, help=f"{text} (default: {default})".strip())

    ap.add_argument("--phase", choices=list(DEFAULTS), required=True)
    ap.add_argument("--pack", required=True, help="Pack directory (meta.json, clips.jsonl, *.npy)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--init", default=None,
                    help="Release checkpoint to start from (default: the English v0.3 release)")
    ap.add_argument("--resume", action="store_true",
                    help="Continue exactly from <out-dir>/resume.pt, if there is one")
    ap.add_argument("--keep-alive", action="store_true",
                    help="Restart from the last save after a crash, e.g. a GPU driver reset")
    by_phase("--steps", int, "Total steps, also after --resume")
    by_phase("--batch-size", int)
    by_phase("--crop-frames", int, "Frames per clip seen by the decoder")
    by_phase("--lr", float)
    by_phase("--warmup-steps", int)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--beginnings", type=float, default=1 / 3,
                    help="Share of the rows that start at an inner pause of a clip, 0 = none")
    ap.add_argument("--new-share", type=float, default=0.0,
                    help="Share of the rows from the clips of the second round, 0 = without them")
    ap.add_argument("--mood-share", type=float, default=0.0,
                    help="Share of the rows from the clips with a mood, 0 = without them")
    ap.add_argument("--lr-moods", type=float, default=0.0,
                    help="Learn the moods of the pack at this rate, as directions of the voice vector. All "
                         "other weights learn with --lr; with --lr 0 they are locked")
    ap.add_argument("--w-mood-size", type=float, default=0.01, help="Penalty on the size of the mood vectors")
    ap.add_argument("--w-mood-stats", type=float, default=0.1,
                    help="Loss on what a mood does on average to pitch, range and pace")
    ap.add_argument("--max-minutes", type=float, default=0.0, help="Save and stop after this time")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--val-clips", type=int, default=96)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", choices=["bf16", "none"], default="bf16", help="CUDA only")
    ap.add_argument("--seed", type=int, default=0)
    e2e = ap.add_argument_group("phase e2e")
    e2e.add_argument("--window-frames", type=int, default=64, help="Frames seen by the discriminators")
    e2e.add_argument("--voc-lr-mult", type=float, default=1.0)
    e2e.add_argument("--f0-glide", action="store_true",
                     help="Let the pitch move through each frame of the vocoder instead of jumping between them")
    e2e.add_argument("--noise-stream", action="store_true",
                     help="One continuous noise for the vocoder instead of a new one in every frame")
    e2e.add_argument("--voc-head-mid", type=int, default=0,
                     help="Widen the layer before the outputs of the vocoder to this size (it has 48)")
    e2e.add_argument("--voc-mid-dim", type=int, default=0,
                     help="Widen the inner layers of the vocoder blocks to this size (they have 240)")
    e2e.add_argument("--w-pred", type=float, default=3.0,
                     help="Factor on the pitch, duration and voicing losses next to the waveform losses")
    e2e.add_argument("--w-world", type=float, default=1.0,
                     help="Factor on the losses that hold spectrum, noise and energy to the teacher's WORLD features")
    e2e.add_argument("--w-adv", type=float, default=AUDIO_WEIGHTS["adv"])
    e2e.add_argument("--w-fm", type=float, default=AUDIO_WEIGHTS["fm"],
                     help="Feature matching in the spectral discriminators")
    e2e.add_argument("--lr-d", type=float, default=2e-4)
    e2e.add_argument("--init-disc", default=None,
                     help="Go on with the discriminators in the resume.pt of an earlier run")
    e2e.add_argument("--adv-start", type=int, default=2000,
                     help="Steps in which only the discriminators learn from the discriminators")
    e2e.add_argument("--adv-ramp", type=int, default=2000)
    e2e.add_argument("--cqt", action="store_true", help="Add a constant-Q discriminator")
    e2e.add_argument("--teacher-mix", type=float, default=0.0,
                     help="Share of clips rendered from the teacher's features")
    e2e.add_argument("--phonetic", default=None, help="Frozen recognizer (training.vi.recognizer)")
    e2e.add_argument("--w-phon", type=float, default=1.0)
    e2e.add_argument("--w-valley", type=float, default=0.0,
                     help="Loss on the noise between the harmonics of voiced frames, 0 = off")
    e2e.add_argument("--w-wss", type=float, default=0.0, help="Speaker similarity loss, 0 = off")
    e2e.add_argument("--w-utmos", type=float, default=0.0,
                     help="0 = off: UTMOS learned English and may reward the wrong prosody")
    phase = ap.parse_known_args(argv)[0].phase
    ap.set_defaults(**DEFAULTS[phase])
    return ap.parse_args(argv)


def keep_alive(argv: list[str], out_dir: Path) -> int:
    """Train in a child process and continue from the last save after a crash.

    A reset of the GPU driver kills every CUDA process. Three crashes in a row without a
    new save are not that, but a bug: then it gives up.
    """
    resume, failures = out_dir / "resume.pt", 0
    argv = [a for a in argv if a not in ("--keep-alive", "--resume")] + ["--resume"]
    while True:
        saved = resume.stat().st_mtime_ns if resume.exists() else 0
        cmd = [sys.executable, "-m", "training.vi.train", *argv]
        code = subprocess.run(cmd, check=False).returncode
        if code == 0:
            return 0
        progress = resume.exists() and resume.stat().st_mtime_ns != saved
        failures = 0 if progress else failures + 1
        if failures == 3:
            print(f"[keep-alive] giving up: 3 crashes without a new save (exit code {code})", flush=True)
            return code
        print(f"[keep-alive] exit code {code}, restarting from the last save", flush=True)
        time.sleep(RESTART_DELAY_S)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    args = parse_args(argv)
    if args.keep_alive:
        return keep_alive(argv, Path(args.out_dir))
    sys.stdout.reconfigure(encoding="utf-8")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device, e2e = torch.device(args.device), args.phase == "e2e"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stop_file = out_dir / "STOP"  # save and end as soon as this file exists
    stop_file.unlink(missing_ok=True)

    def amp():
        on = args.amp == "bf16" and device.type == "cuda"
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=on)

    def log(name: str, rec: dict) -> None:
        with (out_dir / name).open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    pack = Pack(args.pack, audio_in_ram=e2e, beginnings=args.beginnings > 0)
    train, val = pack.split("train"), fixed_clips(pack, "val", args.val_clips)
    clips_at = make_sampler(
        *training_rows(pack, args.beginnings, args.new_share, args.mood_share), args.batch_size, args.seed
    )
    window = args.window_frames if e2e else 0

    def make_batch(step: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng([args.seed, 1, step])
        return to_device(pack.batch(clips_at(step), args.crop_frames, rng, window), device)

    predictor, vocoder, source = load_models(args.init or get_pt_model_path(), pack, args.seed)
    if e2e and (args.voc_head_mid or args.voc_mid_dim):
        vocoder = widen(vocoder, head_mid=args.voc_head_mid, mid_dim=args.voc_mid_dim)
    if e2e and (args.f0_glide or args.noise_stream):  # kept in the config of the checkpoints
        state, config = vocoder.state_dict(), vocoder.config()
        config.update({k: True for k in ("f0_glide", "noise_stream") if getattr(args, k)})
        vocoder = ViVutVocoder(config)
        vocoder.load_state_dict(state)
    source["vocoder"] = vocoder.config()
    pack.set_rows(source["rows"])
    felt = pack.split("mood_val")  # up to 8 clips of every mood of every voice
    felt = np.concatenate([felt[pack.row_id[felt] == r][:8] for r in range(len(pack.rows))])
    predictor.to(device).train().requires_grad_(args.lr > 0)
    vocoder.to(device).train(e2e).requires_grad_(e2e and args.lr > 0)
    moods, colour = None, source.pop("colour", None)
    if args.lr_moods:
        if len(pack.rows) == len(pack.voices):
            raise ValueError("--lr-moods needs a pack or a checkpoint with moods")
        if colour is None:
            colour = torch.zeros(len(pack.rows), len(COLOUR_DB))
        first = torch.cat([predictor.voice_table.detach(), colour.to(device)], dim=1)
        moods = Moods(pack.rows, len(pack.voices), first).to(device)
        # Groups of mood_statistics: neutral speech, the other system, then the moods.
        group = torch.cat([moods.mood.new_zeros(len(pack.voices)), moods.mood + 2])
        predictor.voice_table.requires_grad_(False)  # the voices stay, the moods are written into it
    for name in FIXED_IN_E2E if e2e else ():
        getattr(predictor, name).requires_grad_(False)
    groups = [{"params": [p for p in predictor.parameters() if p.requires_grad], "base_lr": args.lr}]
    if moods:  # Adam's weight decay would be a second, stronger penalty
        groups.append({"params": list(moods.parameters()), "base_lr": args.lr_moods, "weight_decay": 0.0})
    audio, weights = None, dict(PREDICTOR_WEIGHTS)
    if e2e:
        groups.append({"params": [p for p in vocoder.parameters() if p.requires_grad],
                       "base_lr": args.lr * args.voc_lr_mult})
        audio = AudioLosses(args, amp, device)
        weights = {k: v * (args.w_pred if k in HELD_IN_E2E else args.w_world) for k, v in weights.items()}
        weights.update(audio.weights)
    weights.update(mood_size=args.w_mood_size, mood_stats=args.w_mood_stats)
    if moods and not args.lr:
        # The spectrum of the model need not be the one that WORLD measures (--w-world). Vectors that
        # learn from the features would undo that; colour and loudness of a mood are for phase e2e.
        weights.update(mcep=0.0, bap=0.0, energy=0.0)
    norm_names = ("grad_norm", *["grad_norm_moods"] * bool(moods), *["grad_norm_voc"] * e2e)
    norm_names = [n for n, g in zip(norm_names, groups) if g["params"]]
    groups = [g for g in groups if g["params"]]
    params = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(
        groups, lr=args.lr, betas=(0.8, 0.99) if e2e else (0.9, 0.98),
        weight_decay=args.weight_decay, fused=device.type == "cuda",
    )
    ema = Ema(params, args.ema)
    start, skipped, best = 0, torch.zeros((), device=device), math.inf

    resumed = args.resume and (out_dir / "resume.pt").exists()
    if resumed:
        state = torch.load(out_dir / "resume.pt", map_location=device, weights_only=True)
        changed = {k: (state["args"].get(k), v) for k, v in vars(args).items() if state["args"].get(k) != v}
        if changed:
            print(f"[resume] changed arguments (before, now): {changed}", flush=True)
        predictor.load_state_dict(state["predictor"])
        if moods:
            moods.load_state_dict(state["moods"])
        vocoder.load_state_dict(state["vocoder"])
        opt.load_state_dict(state["opt"])
        for g, new in zip(opt.param_groups, groups):  # the state also restores the old base_lr
            g["base_lr"] = new["base_lr"]
        ema.avg = state["ema"]
        start, skipped, best = state["step"], state["skipped"], state["best"]
        if audio:
            audio.disc.load_state_dict(state["disc"])
            audio.opt.load_state_dict(state["opt_d"])
    elif audio and args.init_disc:
        state = torch.load(args.init_disc, map_location=device, weights_only=True)
        audio.disc.load_state_dict(state["disc"])
        audio.opt.load_state_dict(state["opt_d"])
        source = {**source, "disc": f"{args.init_disc}, step {state['step']}"}
        del state

    code = hashlib.sha1(b"".join(Path(__file__).with_name(n).read_bytes() for n in ("train.py", "dataset.py")))
    log("train_log.jsonl", {
        "event": "resume" if resumed else "start", "step": start, "args": vars(args), "init": source,
        "command": "python -m training.vi.train " + subprocess.list2cmdline(argv),
        "weights": weights, "torch": torch.__version__, "code": code.hexdigest()[:12],
        "pack": {k: pack.meta[k] for k in ("voices", "n_clips", "hours")} | {
            "train_clips": len(train), "beginnings": len(pack.split("beginning")),
            "excluded_frames": int((~pack.frame_ok).sum()),
        },
    })
    print(
        f"[{args.phase}] {sum(p.numel() for p in params):,} parameters, {len(train)} train clips, "
        f"{len(val)} val clips, from {source['path']} ({source['lang']}), step {start}/{args.steps}",
        flush=True,
    )

    @contextmanager
    def averaged():
        """The weights to test and to release: the moving average, with the moods in the voice table.
        Yields the table with the colours, None without moods."""
        with ema.applied():
            table = None
            if moods:
                table = moods.table(first).detach()
                with torch.no_grad():
                    predictor.voice_table.copy_(table[:, : predictor.voice_dim])
                if not e2e:  # no loss of this phase teaches the colour
                    table[:, predictor.voice_dim :] = fit_colour(predictor, pack, pack.split("train"), device)
            yield table

    def run_eval(step: int) -> float:
        with averaged() as table:
            m = evaluate(predictor.eval(), vocoder.eval(), pack, val, device,
                         out_dir / "samples" / f"step{step:06d}")
            if len(felt):
                m["moods"] = evaluate(predictor, vocoder, pack, felt, device, table=table)
            if moods:
                m["mood_size"] = moods.sizes()
        predictor.train()
        vocoder.train(e2e)
        log("eval_log.jsonl", {"step": step, **m})
        keys = ("f0", "f0_spread", "mcd", "mel", "dur_mae", "dur_r", "dur_ratio", "tf_f0", "tf_mcd", "tf_mel")
        print(f"[eval {step}] " + " ".join(f"{k}={m['all'].get(k, math.nan):.3f}" for k in keys), flush=True)
        return m["all"].get("mel", math.inf)

    def save(step: int, is_best: bool) -> None:
        ckpts = out_dir / "checkpoints"
        ckpts.mkdir(exist_ok=True)
        with averaged() as table:
            shades = colour if table is None else table[:, predictor.voice_dim :].cpu()
            torch.save({
                "pred_state_dict": {k: v.cpu() for k, v in predictor.state_dict().items()},
                "vocoder_state_dict": {k: v.cpu() for k, v in vocoder.state_dict().items()},
                "predictor_config": predictor.config(), "vocoder_config": vocoder.config(),
                **({} if shades is None else {"colour": shades}),
                "voices": pack.rows, "lang": "vi", "step": step, "phase": args.phase, "args": vars(args),
            }, ckpts / f"{args.phase}_step{step}.pt")
        for name in ("latest", "best")[: 1 + is_best]:
            shutil.copyfile(ckpts / f"{args.phase}_step{step}.pt", ckpts / f"{args.phase}_{name}.pt")
        state = {
            "step": step, "args": vars(args), "skipped": skipped, "best": best,
            "ema": ema.avg, "opt": opt.state_dict(),
            "predictor": predictor.state_dict(), "vocoder": vocoder.state_dict(),
        }
        if moods:
            state["moods"] = moods.state_dict()
        if audio:
            state.update(disc=audio.disc.state_dict(), opt_d=audio.opt.state_dict())
        torch.save(state, out_dir / "resume.tmp")
        os.replace(out_dir / "resume.tmp", out_dir / "resume.pt")  # never a half-written file

    if start == 0:
        run_eval(0)
    t0 = t_log = t_ready = time.perf_counter()
    last_log, waited, sums, skipped_before = start, 0.0, {}, float(skipped)
    for step, b in prefetch(make_batch, start, args.steps):
        waited += time.perf_counter() - t_ready
        scale = lr_scale(step, args.steps, args.warmup_steps, args.min_lr_ratio)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * scale

        table = moods.table(first) if moods else None
        log_dur, raw, feats, spk = predict(predictor, b, amp, table)
        losses, logged = predictor_losses(predictor, log_dur, raw, feats, b), {}
        if audio:
            wav = render(vocoder, feats, spk, b, args.teacher_mix)
            audio_losses, logged = audio(step, wav, b, args.lr_d * scale, feats[0].detach())
            losses.update(audio_losses)
        if moods:
            losses["mood_size"] = moods.penalty()
            if args.w_mood_stats:
                losses["mood_stats"] = mood_statistics(predictor, log_dur, raw, b, group[b["spk"]])
        loss = sum(weights[k] * v for k, v in losses.items())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norms, bad = guarded_step(opt, loss, args.grad_clip)
        ema.update(step)
        skipped = skipped + bad
        now = {"loss": loss, **losses, **logged, **dict(zip(norm_names, norms))}
        values = torch.nan_to_num(torch.stack([v.detach() for v in now.values()]), 0.0, 0.0, 0.0)
        sums[tuple(now)] = sums.get(tuple(now), 0.0) + values * (1.0 - bad)

        done = step + 1
        if done % args.log_every == 0 or done == args.steps:
            n, n_bad = done - last_log, float(skipped) - skipped_before
            dt = time.perf_counter() - t_log
            rec = {"step": done}
            for names, values in sums.items():  # more names once the discriminators take part
                for k, v in zip(names, values.tolist()):
                    rec[k] = round(rec.get(k, 0.0) + v / max(n - n_bad, 1), 5)
            rec.update(
                lr=args.lr * scale, skipped=int(skipped), steps_per_s=round(n / dt, 2),
                data_wait=round(waited / dt, 3), minutes=round((time.perf_counter() - t0) / 60, 2),
            )
            if device.type == "cuda":
                rec["gpu_gb"] = round(torch.cuda.max_memory_reserved(device) / 2**30, 2)
            log("train_log.jsonl", rec)
            print(" ".join(f"{k}={v:.4g}" for k, v in rec.items()), flush=True)
            if n_bad == n and n > 1:
                raise RuntimeError(f"All {n} steps before step {done} had a loss that is not finite")
            last_log, waited, sums, skipped_before = done, 0.0, {}, float(skipped)
            t_log = time.perf_counter()

        asked = stop_file.exists()
        stop = asked or (bool(args.max_minutes) and time.perf_counter() - t0 >= args.max_minutes * 60)
        pause = time.perf_counter()
        mel = run_eval(done) if done % args.eval_every == 0 or done == args.steps else math.inf
        if done % args.save_every == 0 or done == args.steps or stop:
            # In e2e a sharper sound has a larger mel error: the "best" one was the least trained.
            is_best, best = mel < best and not e2e, min(mel, best)
            save(done, is_best)
        t_ready = time.perf_counter()
        t_log += t_ready - pause  # evaluation and saving are not training time
        if stop:
            why = "on request" if asked else f"after {args.max_minutes:g} min"
            print(f"[budget] stopped {why} at step {done}", flush=True)
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
