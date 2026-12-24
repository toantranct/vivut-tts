# From Chotu-TTS v0.3, Copyright 2026 KingNish, Apache License 2.0; changed for ViVút.
from __future__ import annotations

import numpy as np
import pytest
import torch

from training.models import ViVutPredictor, ViVutVocoder
from training.models.vocoder import COLOUR_DB, add_colour, glide_phase, make_mel_basis, pitch_steps

TINY_PRED = {
    "enc_dim": 16,
    "enc_heads": 2,
    "enc_loops": 1,
    "enc_window": 4,
    "enc_lookahead": 1,
    "dec_dim": 16,
    "dec_heads": 2,
    "dec_loops": 1,
    "dec_window": 4,
    "dec_lookahead": 1,
}

TINY_VOC = {
    "dim": 16,
    "mid_dim": 32,
    "head_mid": 8,
    "spk_dim": 8,
    "film_hidden": 4,
    "latent_dim": 8,
    "lookahead": 1,
}


def test_predictor_forward_shapes():
    pred = ViVutPredictor(TINY_PRED).eval()
    ids = torch.randint(1, 170, (1, 8))
    spk = torch.zeros(1, dtype=torch.long)

    with torch.inference_mode():
        enc, log_dur = pred.encode_phonemes(ids, spk)
        assert enc.shape == (1, 8, 16)
        assert log_dur.shape == (1, 8)

        durs = torch.tensor([3, 4, 2, 5, 3, 3, 4, 2])
        exp_enc, pos = pred.build_expansion_single(enc, durs)
        t = int(durs.sum())
        assert exp_enc.shape == (1, t, 16)
        assert pos.shape == (1, t, 6)

        lf0, voi, mcep, bap, lat, energy = pred.decode_frames(exp_enc, pos, spk)
        assert lf0.shape == (1, t)
        assert voi.shape == (1, t)
        assert mcep.shape == (1, t, pred.n_mcep)
        assert bap.shape == (1, t, pred.n_bap)
        assert lat.shape == (1, t, pred.n_latent)
        assert energy.shape == (1, t)
        for x in (lf0, voi, mcep, bap, lat, energy):
            assert torch.isfinite(x).all()


def test_predictor_config_roundtrip():
    cfg = dict(TINY_PRED, n_mcep=12, n_bap=3, n_latent=4)
    pred = ViVutPredictor(cfg)
    out = pred.config()
    assert out["enc_dim"] == 16
    assert out["dec_dim"] == 16
    assert out["n_mcep"] == 12
    assert out["n_bap"] == 3
    assert out["n_latent"] == 4


def test_vocoder_forward_shape():
    voc = ViVutVocoder(TINY_VOC).eval()
    t = 10
    b = 1
    lat_dim = TINY_VOC["latent_dim"]
    args = (
        torch.randn(b, t) * 0.1 + 5.0,
        torch.rand(b, t),
        torch.randn(b, t, 48) * 0.1,
        torch.rand(b, t, 5),
        torch.randn(b, t, lat_dim) * 0.1,
        torch.randn(b, t) * 0.1,
        torch.randn(b, TINY_VOC["spk_dim"]) * 0.1,
    )
    with torch.inference_mode():
        wav = voc(*args)
    assert wav.shape == (b, t * 300)
    assert torch.isfinite(wav).all()


def _dense_ref_block_forward(block, x: torch.Tensor, mask: torch.Tensor | None, film: torch.Tensor | None):
    """Reference dense sliding-window XSA-SWA forward for exact parity checks."""
    from training.models.predictor import apply_rope

    bsz, seq_len, _ = x.shape
    device = x.device
    pos = torch.arange(seq_len, device=device, dtype=torch.int64)
    cos, sin = block._rope_cos_sin(pos)
    q_pos = pos.unsqueeze(1)
    k_pos = pos.unsqueeze(0)
    win_valid = (k_pos >= (q_pos - block.window + 1)) & (k_pos <= (q_pos + block.lookahead))
    sink_valid = torch.ones((seq_len, block.num_sinks), device=device, dtype=torch.bool)
    valid = torch.cat((sink_valid, win_valid), dim=1).unsqueeze(0).unsqueeze(0)
    if mask is not None:
        key_pad = mask.to(dtype=torch.bool).unsqueeze(1).unsqueeze(2)
        sink_pad = torch.ones((bsz, 1, 1, block.num_sinks), device=device, dtype=torch.bool)
        valid = valid & torch.cat((sink_pad, key_pad), dim=-1)
    attn_bias = torch.where(
        valid,
        torch.tensor(0.0, device=device, dtype=x.dtype),
        torch.tensor(-1e9, device=device, dtype=x.dtype),
    )
    h = x
    for loop_idx in range(block.num_loops):
        h_in = block._film(block.norm1(h + block.loop_emb[loop_idx]), loop_idx, film)
        qkv = block.qkv(h_in).view(bsz, seq_len, 3, block.num_heads, block.head_dim)
        q = apply_rope(qkv[:, :, 0].transpose(1, 2), cos, sin)
        k = apply_rope(qkv[:, :, 1].transpose(1, 2), cos, sin)
        v = qkv[:, :, 2].transpose(1, 2)
        sk = block.sink_k[loop_idx].expand(bsz, -1, -1, -1)
        sv = block.sink_v[loop_idx].expand(bsz, -1, -1, -1)
        k_full = torch.cat((sk, k), dim=2)
        v_full = torch.cat((sv, v), dim=2)
        scores = torch.matmul(q, k_full.transpose(-2, -1)) * block.scale
        attn = torch.softmax(scores + attn_bias, dim=-1)
        y = torch.matmul(attn, v_full)
        v_norm = v / (torch.linalg.norm(v, dim=-1, keepdim=True) + 1e-6)
        z = y - (y * v_norm).sum(dim=-1, keepdim=True) * v_norm
        z = z.transpose(1, 2).contiguous().view(bsz, seq_len, block.dim)
        h = h + block.out_proj(z)
        h = h + block.ffn(block.norm2(h))
        if mask is not None:
            h = h * mask.unsqueeze(-1)
    return h


@pytest.mark.parametrize("seq_len", [1, 8, 60, 128, 300, 800])
@pytest.mark.parametrize("with_mask", [False, True])
def test_predictor_forward_and_stream_parity(seq_len: int, with_mask: bool):
    torch.manual_seed(17 + seq_len)
    pred = ViVutPredictor(TINY_PRED).eval()
    x = torch.randn(1, seq_len, pred.dec_dim) * 0.2
    mask = None
    if with_mask:
        mask = torch.ones(1, seq_len, dtype=torch.float32)
        if seq_len > 2:
            mask[:, -max(1, seq_len // 5) :] = 0.0
    film = pred._film_from_voice(pred.get_dec_spk(torch.zeros(1, dtype=torch.long)))

    with torch.inference_mode():
        got = pred.decoder(x, mask=mask, film=film)
        ref = _dense_ref_block_forward(pred.decoder, x, mask=mask, film=film)
        torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)

        if not with_mask:
            blk = pred.decoder
            chunk = 8 if seq_len < 128 else 32
            kv = torch.zeros(
                (blk.num_loops, 2, 1, blk.num_heads, blk.window, blk.head_dim), dtype=x.dtype
            )
            pos = torch.zeros((1,), dtype=torch.int64)
            outs = []
            i = 0
            while i < seq_len:
                c = min(chunk, seq_len - i)
                win_end = min(seq_len, i + c + blk.lookahead)
                h, kv, pos = blk.forward_step(
                    x[:, i:win_end, :], kv, pos, torch.tensor([c], dtype=torch.int64), film=film
                )
                outs.append(h[:, :c, :])
                i += c
            streamed = torch.cat(outs, dim=1)
            torch.testing.assert_close(streamed, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("seq_len", [1, 8, 60, 128, 300, 800])
def test_vocoder_forward_stream_parity(seq_len: int):
    torch.manual_seed(42 + seq_len)
    voc = ViVutVocoder(TINY_VOC).eval()
    lat_dim = TINY_VOC["latent_dim"]
    lf0 = torch.randn(1, seq_len) * 0.1 + 5.0
    voi = torch.rand(1, seq_len)
    mcep = torch.randn(1, seq_len, 48) * 0.1
    bap = torch.rand(1, seq_len, 5)
    lat = torch.randn(1, seq_len, lat_dim) * 0.1
    energy = torch.randn(1, seq_len) * 0.1
    dec_spk = torch.randn(1, TINY_VOC["spk_dim"]) * 0.1

    with torch.inference_mode():
        full = voc(lf0, voi, mcep, bap, lat, energy, dec_spk)
        v_c = torch.clamp(voi, 0.0, 1.0)
        feat = torch.cat(
            [
                ((lf0 - 5.2) * 2.5).unsqueeze(-1),
                v_c.unsqueeze(-1),
                mcep * 0.25,
                bap,
                lat,
                energy.unsqueeze(-1),
            ],
            dim=-1,
        ).transpose(1, 2)
        feat_pad = torch.nn.functional.pad(feat, (0, 1), mode="constant", value=0.0)

        # Single-chunk streaming avoids multi-chunk float32 cumsum phase drift
        s0 = voc.init_states(1)
        one_shot, *_ = voc.forward_stream(
            lf0, voi, mcep, bap, lat, energy, dec_spk, *s0, feat_pad[:, :, seq_len : seq_len + 1]
        )
        torch.testing.assert_close(one_shot, full, atol=1e-5, rtol=1e-5)

        # Multi-chunk streaming parity (tiny tolerance for float32 cumsum phase drift at large T)
        stem_buf, conv_buf, phase_state, ola_tail, noise_pos = voc.init_states(1)
        chunk = 8 if seq_len < 128 else 32
        outs = []
        i = 0
        while i < seq_len:
            c = min(chunk, seq_len - i)
            audio, stem_buf, conv_buf, phase_state, ola_tail, noise_pos = voc.forward_stream(
                lf0[:, i : i + c],
                voi[:, i : i + c],
                mcep[:, i : i + c, :],
                bap[:, i : i + c, :],
                lat[:, i : i + c, :],
                energy[:, i : i + c],
                dec_spk,
                stem_buf,
                conv_buf,
                phase_state,
                ola_tail,
                noise_pos,
                feat_pad[:, :, i + c : i + c + 1],
            )
            outs.append(audio)
            i += c
        streamed = torch.cat(outs, dim=1)
        tol = 1e-5 if seq_len <= 8 else 2e-2
        torch.testing.assert_close(streamed, full, atol=tol, rtol=tol)


def _speech(frames: int, voiced: torch.Tensor, lf0: torch.Tensor) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(1)
    return (
        lf0.expand(1, -1), voiced.expand(1, -1), torch.randn(1, frames, 48) * 0.1 - 0.5,
        torch.rand(1, frames, 5) * 0.2, torch.randn(1, frames, 32), torch.zeros(1, frames), torch.randn(1, 128),
    )


@pytest.mark.parametrize("chunk", [1, 2, 3, 7, 20])
def test_gliding_pitch_is_the_same_in_a_stream(chunk: int):
    torch.manual_seed(0)
    voc = ViVutVocoder({"f0_glide": True, "noise_stream": True}).eval()
    n = 41
    t = torch.arange(n)
    # Tones that move all the time, so that most chunks end inside of one, with pauses between them.
    lf0 = 5.0 + 0.4 * torch.sin(t / 3.0)
    voiced = ((t % 13) > 2).float() * 0.95
    *feats, spk = _speech(n, voiced, lf0)
    with torch.no_grad():
        whole = voc(*feats, spk)
        jumping = ViVutVocoder().eval()
        jumping.load_state_dict(voc.state_dict())
        assert (jumping(*feats, spk) - whole).abs().max() > 0.01  # it does something
        x = torch.cat(
            [((feats[0] - 5.2) * 2.5)[..., None], feats[1][..., None], feats[2] * 0.25, feats[3], feats[4],
             feats[5][..., None]], dim=-1
        ).transpose(1, 2)
        x = torch.cat([x, torch.zeros(1, x.shape[1], 1)], dim=2)
        states, out = voc.init_states(), []
        for a in range(0, n, chunk):
            z = min(a + chunk, n)
            audio, *states = voc.forward_stream(*(f[:, a:z] for f in feats), spk, *states, x[:, :, z : z + 1])
            out.append(audio)
    torch.testing.assert_close(torch.cat(out, dim=1), whole, atol=1e-3, rtol=0)  # rounding of the phase


def test_the_pitch_is_one_line_through_the_middles_of_the_frames():
    hz = 24000 / (2 * np.pi)
    f0 = torch.tensor([[100.0, 100.0, 120.0, 100.0, 130.0, 300.0]], dtype=torch.float64)  # with a peak and a valley
    voiced = torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0, 0.0]], dtype=torch.float64)
    none = torch.zeros(1, 2, 1, dtype=torch.float64)
    steps = pitch_steps(f0, voiced, none, none)
    n = torch.arange(512, dtype=torch.float64)
    phase = f0.unsqueeze(-1) / hz * n + glide_phase(n, steps)
    pitch = (phase[0, :, 1:] - phase[0, :, :-1]) * hz
    torch.testing.assert_close(pitch[:, 149:151].mean(1), f0[0], atol=0.05, rtol=0)  # also at the peak
    torch.testing.assert_close(pitch[1, :150], torch.full((150,), 100.0, dtype=torch.float64))  # holds at the
    torch.testing.assert_close(pitch[4, 150:], torch.full((361,), 130.0, dtype=torch.float64))  # borders of a voice
    # Two windows that overlap have the same phase up to the middle of the next frame.
    added = f0 / hz * 300 + 300 / 8 * (steps[1] - steps[0])
    torch.testing.assert_close(added, phase[..., 300])
    for t in range(1, 4):
        torch.testing.assert_close(phase[0, t, 300:451] - added[0, t], phase[0, t + 1, :151], atol=1e-9, rtol=0)
    # The frames around a chunk count like all others.
    before = torch.tensor([[[1.0], [float(np.log(100.0))]]], dtype=torch.float64)
    into, _ = pitch_steps(f0[:, 2:], voiced[:, 2:], before, none)
    torch.testing.assert_close(into[0, 0] * hz, torch.tensor(20.0, dtype=torch.float64))


def _overlapped(re, im, window, order):
    """The frames of a noise table, windowed again and added up the way the vocoder does it."""
    frames = torch.fft.irfft(torch.complex(re, im), n=512)[order] * window
    out = torch.zeros(300 * len(order) + 212)
    for i, x in enumerate(frames):
        out[300 * i : 300 * i + 512] += x
    return out[300:-512].reshape(-1, 300)


def test_the_noise_stream_has_no_dips_between_the_frames():
    old = ViVutVocoder()
    new = ViVutVocoder({"noise_stream": True})
    dip = {}
    for name, voc in (("old", old), ("new", new)):
        order = torch.arange(640) * voc.noise_step % 64
        y = _overlapped(voc.noise_re, voc.noise_im, voc.w_sqrt, order)
        power = y.square().mean(0).reshape(10, 30).mean(1)
        dip[name] = 10 * torch.log10(power.min() / power.max()).item()
    assert dip["old"] < -2.0 and dip["new"] > -0.8  # what is left is the chance of 64 frames
    # Frame i goes on where frame i - 1 is, also from the last one to the first, and for half of the creak.
    for name, rows in (("noise", 64), ("creak", 32)):
        re, im = getattr(new, f"{name}_re")[:rows], getattr(new, f"{name}_im")[:rows]
        x = torch.fft.irfft(torch.complex(re, im), n=512)[:, 30:-30] / new.w_sqrt[30:-30]
        torch.testing.assert_close(x[:, 300:], x.roll(-1, 0)[:, : x.shape[1] - 300], atol=1e-3, rtol=0)
    # An old checkpoint has the old tables; they must not come back with it.
    kept = new.noise_re.clone()
    new.load_state_dict(old.state_dict())
    assert torch.equal(new.noise_re, kept) and not torch.equal(new.noise_re, old.noise_re)
    assert torch.equal(new.head2.weight, old.head2.weight)


def test_the_settings_are_part_of_the_config():
    names = {"f0_glide", "noise_stream"}
    assert not names & set(ViVutVocoder().config())  # released models stay as they are
    config = ViVutVocoder(dict.fromkeys(names, True)).config()
    assert all(config[k] is True and getattr(ViVutVocoder(config), k) for k in names)


def test_colour_changes_voiced_sounds_within_limits():
    mcep = torch.randn(2, 5, 48, generator=torch.Generator().manual_seed(0))
    voicing = torch.tensor([[1.0, 0.0, 1.0, 0.5, 0.0], [0.0, 0.0, 1.0, 1.0, 1.0]])
    assert torch.equal(add_colour(mcep, voicing, torch.zeros(2, 6)), mcep)
    colour = torch.tensor([[-0.1, 0.0, 0.1, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.2, 0.0, -0.1]])
    change = add_colour(mcep, voicing, colour) - mcep
    torch.testing.assert_close(change[0, 0, 1:7], colour[0], atol=1e-6, rtol=0)
    torch.testing.assert_close(change[0, 3], 0.5 * change[0, 0], atol=1e-6, rtol=0)
    assert not change[voicing == 0].any() and not change[..., 7:].any()

    # A spectrum that falls like that of speech gets brighter by what COLOUR_DB says, not louder.
    basis, f = make_mel_basis(), np.linspace(0, 12000, 257)
    high, low, speech = (f >= 2000) & (f < 8000), (f >= 100) & (f < 1000), 1 / (1 + (f / 500) ** 4)

    def sound(offset):
        power = speech * np.exp(2 * offset.numpy() @ basis)
        return 10 * np.log10(power[high].sum() / power[low].sum()), 10 * np.log10(power.sum())

    before = sound(torch.zeros(48))
    for sign in (1.0, -1.0):
        for size, want in ((0.1, 2.3), (1.0, 6.0)):  # the second is too much, and is scaled down
            c = sign * size * torch.tensor([[-1.0, -1.0, 0.5, 0.0, -0.5, 0.0]])
            offset = add_colour(mcep[:1], voicing[:1], c)[0, 0] - mcep[0, 0]
            assert float(offset[1:7] @ torch.tensor(COLOUR_DB)) == pytest.approx(sign * want, rel=0.1)
            bright, level = np.subtract(sound(offset), before)
            assert bright == pytest.approx(sign * want, abs=0.8) and abs(level) < 0.4
