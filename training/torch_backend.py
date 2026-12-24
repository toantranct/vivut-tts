# From Chotu-TTS v0.3, Copyright 2026 KingNish, Apache License 2.0; changed for ViVút.
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

try:
    import torch
except Exception as exc:  # pragma: no cover - only when torch is not installed
    raise RuntimeError(
        "PyTorch is required for the PyTorch backend. Install with `pip install vivut[torch]`."
    ) from exc

from vivut.engine.base import (
    EXACT_STREAM, EXACT_WHOLE, VOCODER_STATES, ChunkedBackend, check_speed, wants_style,
)
from training.hub import get_vocab_path, get_voice_path
from training.models import ViVutPredictor, ViVutVocoder
from vivut.text.split import is_vietnamese_voice, text_to_phoneme_ids
from vivut.text.textnorm_vi import TONE_IDS
from vivut.engine.style import load_voice
from training.models.vocoder import add_colour


class TorchBackend(ChunkedBackend):
    """PyTorch backend for Chotu-TTS v0.3 (predictor + DSP neural vocoder).

    ``vocab_path`` is only needed for a model with another vocabulary than the released English one.
    ``style`` is for Vietnamese voices, see style.py.
    """

    controls = frozenset({"speed", "colour"})

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        sample_rate: int = 24000,
        num_threads: int | None = None,
        vocab_path: str | Path | None = None,
    ):
        self.model_path = str(model_path)
        self.device = torch.device(device)
        self.sample_rate = sample_rate
        if self.device.type == "cpu":
            torch.set_num_threads(2 if num_threads is None else int(num_threads))
        self.num_threads = torch.get_num_threads()

        ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
        self.predictor = ViVutPredictor(ckpt["predictor_config"])
        self.vocoder = ViVutVocoder(ckpt["vocoder_config"])
        self.predictor.load_state_dict(ckpt["pred_state_dict"], strict=True)
        self.vocoder.load_state_dict(ckpt["vocoder_state_dict"], strict=True)
        self.predictor.to(self.device).eval()
        self.vocoder.to(self.device).eval()

        self.voices = list(ckpt.get("voices", []))
        self.voice_dim = int(self.predictor.voice_dim)
        self.vocab_path = Path(vocab_path) if vocab_path else get_vocab_path()

    # -- helpers -----------------------------------------------------------
    def _voice_input(
        self, vector: np.ndarray, speed: float,
        colour: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, float, torch.Tensor | None]:
        tensor = lambda x: torch.from_numpy(x).to(self.device, dtype=torch.float32)
        return tensor(vector), speed, None if colour is None else tensor(colour)

    def _load_voice(self, voice: str, kwargs: dict) -> np.ndarray:
        voice_path = kwargs.get("voice_path")
        if not voice_path and voice in self.voices:  # the checkpoint has the same vectors
            return self.predictor.voice_table[[self.voices.index(voice)]].detach().cpu().numpy()
        return load_voice(voice_path or get_voice_path(voice), dim=self.voice_dim)

    def _speak_in_style(self, text: str, voice: str, speed: float, kwargs: dict) -> Iterable[np.ndarray]:
        # The files of a style are where training/export_onnx.py puts them, next to the model.
        beside = Path(self.model_path).with_name("voices") / f"{voice}.bin"
        path = kwargs.get("voice_path") or beside
        return self._in_style(text, voice, path, speed, kwargs.get("style"), kwargs.get("phrasing", 0.0))

    def _prepare(self, text: str, voice: str, kwargs: dict) -> tuple[list[int], np.ndarray]:
        vector = self._load_voice(voice, kwargs)
        return text_to_phoneme_ids(text, self.vocab_path, voice), vector

    def _zeros_kv(self, loops: int, heads: int, window: int, dim: int) -> torch.Tensor:
        return torch.zeros((loops, 2, 1, heads, window, dim // heads), device=self.device)

    # -- public API --------------------------------------------------------
    def synthesize(self, text: str, voice: str, *, speed: float = 1.0, **kwargs) -> np.ndarray:
        speed = check_speed(speed)
        if wants_style(text, voice, kwargs.get("style")):
            return np.concatenate(list(self._speak_in_style(text, voice, speed, kwargs)))
        if is_vietnamese_voice(voice):
            chunks = self._run_vi_text(
                text, self._load_voice(voice, kwargs), speed, EXACT_WHOLE, voice, kwargs.get("phrasing", 0.0))
            return np.concatenate(list(chunks))

        ids, vector = self._prepare(text, voice, kwargs)
        voice_input = self._voice_input(vector, speed)
        if speed != 1.0:
            return np.concatenate(list(self._run_ids(ids, voice_input, EXACT_WHOLE)))
        voice_vec = voice_input[0]
        ids_t = torch.tensor([ids], dtype=torch.long, device=self.device)
        enc_dim = self.predictor.enc_dim

        with torch.inference_mode():
            _, lf0, voi, mcep, bap, lat, energy = self.predictor.infer_from_voice(ids_t, voice_vec)
            dec_spk = voice_vec[:, enc_dim:]
            wav = self.vocoder(lf0, voi, mcep, bap, lat, energy, dec_spk)
        return wav.squeeze(0).detach().cpu().numpy().astype(np.float32)

    def stream(
        self, text: str, voice: str, *, speed: float = 1.0, **kwargs
    ) -> Iterable[np.ndarray]:
        speed = check_speed(speed)
        if wants_style(text, voice, kwargs.get("style")):
            yield from self._speak_in_style(text, voice, speed, kwargs)
            return
        vietnamese = is_vietnamese_voice(voice)
        first, growth, look = EXACT_STREAM if vietnamese else (8, 0, 8)
        chunk_size = int(kwargs.get("chunk_size", first))
        lookahead = int(kwargs.get("lookahead", look))
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if lookahead < 0:
            raise ValueError("lookahead must be >= 0")

        schedule = (chunk_size, growth, lookahead)
        if vietnamese:
            yield from self._run_vi_text(
                text, self._load_voice(voice, kwargs), speed, schedule, voice, kwargs.get("phrasing", 0.0))
        else:
            ids, vector = self._prepare(text, voice, kwargs)
            yield from self._run_ids(ids, self._voice_input(vector, speed), schedule)

    # -- streaming ---------------------------------------------------------
    def _init_states(self) -> dict[str, torch.Tensor]:
        p = self.predictor
        return {
            "enc_kv": self._zeros_kv(p.enc_loops, p.enc_heads, p.enc_window, p.enc_dim),
            "dec_kv": self._zeros_kv(p.dec_loops, p.dec_heads, p.dec_window, p.dec_dim),
            "enc_pos": torch.zeros((1,), device=self.device, dtype=torch.int64),
            "dec_pos": torch.zeros((1,), device=self.device, dtype=torch.int64),
            **dict(zip(VOCODER_STATES, self.vocoder.init_states(1, device=self.device))),
        }

    @torch.inference_mode()
    def _step(
        self,
        window: list[int],
        commit: int,
        voice: tuple[torch.Tensor, float, torch.Tensor | None],
        states: dict[str, torch.Tensor],
    ) -> tuple[np.ndarray, dict[str, torch.Tensor]]:
        voice_vec, speed, colour = voice
        p = self.predictor
        dev = self.device
        dec_spk = voice_vec[:, p.enc_dim :]
        chunk = torch.tensor([window], dtype=torch.long, device=dev)

        # 1. Phoneme encoder
        x_enc = p.emb(chunk) + voice_vec[:, : p.enc_dim].unsqueeze(1)
        enc_chunk, enc_kv, enc_pos = p.encoder.forward_step(
            x_enc, states["enc_kv"], states["enc_pos"], commit_len=torch.tensor([commit]), film=None
        )
        log_dur = p.dur_head(enc_chunk).squeeze(-1)

        # 2. Duration -> frame expansion (a tone token lasts one frame at any speed)
        rate = torch.tensor([1.0 if i in TONE_IDS else speed for i in window], device=dev)
        durs_all = torch.clamp(
            torch.round(torch.exp(torch.clamp(log_dur[0], 0.0, 4.5)) / rate), min=1.0
        ).to(torch.int64)
        ends = torch.cumsum(durs_all, dim=0)
        starts = ends - durs_all
        t_all = int(ends[-1])
        t_commit = int(ends[commit - 1])

        frame_idx = torch.arange(t_all, device=dev, dtype=torch.int64)
        phoneme_idx = torch.repeat_interleave(
            torch.arange(durs_all.shape[0], device=dev, dtype=torch.int64), durs_all
        )
        exp_enc = enc_chunk[:, phoneme_idx, :]
        dur_f = durs_all[phoneme_idx].to(torch.float32)
        j_within = (frame_idx - starts[phoneme_idx]).to(torch.float32)
        frac = torch.where(
            dur_f > 1.0,
            j_within / torch.clamp(dur_f - 1.0, min=1.0),
            torch.full_like(dur_f, 0.5),
        )
        pos_start = torch.clamp(j_within, max=10.0) / 10.0
        pos_end = torch.clamp(dur_f - 1.0 - j_within, max=10.0) / 10.0
        log_dur_f = torch.log(dur_f)
        t_abs = frame_idx.to(torch.float32) + states["dec_pos"][0].to(torch.float32)
        stream_pos = torch.tanh(t_abs / 300.0)
        pos_feats = torch.stack(
            [frac, frac * frac, pos_start, pos_end, log_dur_f, stream_pos], dim=-1
        ).unsqueeze(0)

        # 3. Frame decoder
        h_dec = p._decoder_hidden(exp_enc, pos_feats, dec_spk)
        h_dec, dec_kv, dec_pos = p.decoder.forward_step(
            h_dec,
            states["dec_kv"],
            states["dec_pos"],
            commit_len=torch.tensor([t_commit]),
            film=p._film_from_voice(dec_spk),
        )
        log_f0, voi, mcep, bap, lat, energy = p._split_outputs(p.out_head(h_dec))
        if colour is not None:
            mcep = add_colour(mcep, voi, colour)

        # 4. Vocoder (1-frame lookahead halo)
        feat80 = torch.cat(
            [
                ((log_f0 - 5.2) * 2.5).unsqueeze(-1),
                torch.clamp(voi, 0.0, 1.0).unsqueeze(-1),
                mcep * 0.25,
                bap,
                lat,
                energy.unsqueeze(-1),
            ],
            dim=-1,
        ).transpose(1, 2)
        feat80_pad = torch.nn.functional.pad(feat80, (0, 1), mode="constant", value=0.0)
        next_x80 = feat80_pad[:, :, t_commit : t_commit + 1]

        audio, *vocoder_states = self.vocoder.forward_stream(
            log_f0[:, :t_commit],
            voi[:, :t_commit],
            mcep[:, :t_commit, :],
            bap[:, :t_commit, :],
            lat[:, :t_commit, :],
            energy[:, :t_commit],
            dec_spk,
            *(states[name] for name in VOCODER_STATES),
            next_x80,
        )
        new_states = {"enc_kv": enc_kv, "dec_kv": dec_kv, "enc_pos": enc_pos, "dec_pos": dec_pos}
        new_states.update(zip(VOCODER_STATES, vocoder_states))
        return audio.reshape(-1).detach().cpu().numpy().astype(np.float32), new_states
