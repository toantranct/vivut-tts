from __future__ import annotations

import json
import os
import sys
import types

import numpy as np
import pytest
import torch

from vivut.text.textnorm_vi import TONE_IDS, VI_TOKEN_IDS, embedding_warm_start
from training.models import ViVutPredictor, ViVutVocoder
from training.dataset import build_vocoder_batch, frame_positions
from training.vi import train as vi
from training.vi.dataset import (
    LOOKAHEAD,
    MIN_PAUSE,
    Pack,
    make_sampler,
    prefetch,
    to_device,
    training_rows,
)

# The rows of the English vocabulary that the Vietnamese frontend needs.
BASE_VOCAB = {
    " ": 16, ".": 4, "ˈ": 156, "ˌ": 157, "d": 46, "t": 62, "ɑ": 69, "ɜ": 87, "ɛ": 86, "i": 51,
    "u": 63, "ʊ": 135, "p": 58, "k": 53, "m": 55, "n": 56, "ŋ": 112, "w": 65, "j": 52, "æ": 72,
    "ɔ": 76, "h": 50, "ɡ": 92, "a": 43, "e": 47, "o": 57, "y": 67, "x": 66, "ɣ": 139, "ɲ": 114,
    "c": 45,
}
VOICES = ["vf_x", "vm_y"]
PREDICTOR = {
    "voice_dim": 24, "enc_dim": 16, "enc_heads": 2, "enc_loops": 1, "enc_window": 8,
    "dec_dim": 16, "dec_heads": 2, "dec_loops": 1, "dec_window": 8, "film_hidden": 4,
}
VOCODER = {"dim": 8, "mid_dim": 8, "head_mid": 4, "spk_dim": 8, "film_hidden": 4}
CPU = torch.device("cpu")


def _clip(
    rng: np.random.Generator, tones: list[str], n_syll: int, pause_after: int = -1
) -> tuple[list[int], list[int]]:
    ids, durs = [0], [3]
    for k in range(n_syll):
        tone = VI_TOKEN_IDS[tones[rng.integers(len(tones))]]
        ids += [BASE_VOCAB["m"], tone, BASE_VOCAB["a"], VI_TOKEN_IDS["-n"], BASE_VOCAB[" "]]
        durs += [int(rng.integers(2, 6)), 1, int(rng.integers(4, 10)), int(rng.integers(2, 6)), 1]
        if k + 1 == pause_after:
            ids[-1], durs[-1] = 3, MIN_PAUSE + 2  # a comma with a real pause
    return [*ids, 0], [*durs, 4]


@pytest.fixture()
def pack_dir(tmp_path):
    rng = np.random.default_rng(0)
    root = tmp_path / "pack"
    root.mkdir()
    tokens, durs, feats, audio, clips = [], [], [], [], []
    tok_off = frame_off = 0
    for i in range(12):
        # Clip 0 is the only one with hỏi.
        # Clips 3 and 6 have an inner pause with 3 and 2 syllables after it.
        tones = ["<hoi>"] if i == 0 else ["<ngang>", "<huyen>", "<sac>"]
        t, d = _clip(rng, tones, 2 + i % 4, pause_after={3: 2, 6: 2}.get(i, -1))
        n = sum(d)
        lf0 = 5.0 + 0.3 * (i % 2) + 0.2 * np.sin(np.arange(n) / 7)
        wav = 0.2 * np.sin(np.cumsum(np.repeat(np.exp(lf0), 300)) * 2 * np.pi / 24000)
        feats.append(np.column_stack([
            rng.normal(size=(n, 48)), rng.uniform(0.1, 0.9, (n, 5)), lf0,
            np.arange(n) % 5 > 0, rng.normal(size=n),
        ]).astype(np.float32))
        audio.append((wav * 32767).astype(np.int16))
        clips.append({
            "id": f"{VOICES[i % 2]}-{i}", "voice": VOICES[i % 2], "spk_id": i % 2,
            "split": "val" if i >= 10 else "train", "text": "", "ipa": "",
            "tok_off": tok_off, "n_tok": len(t), "frame_off": frame_off, "n_frames": n,
        })
        tokens += t
        durs += d
        tok_off, frame_off = len(tokens), frame_off + n
    f = np.concatenate(feats)
    np.save(root / "tokens.npy", np.array(tokens, dtype=np.int16))
    np.save(root / "durs.npy", np.array(durs, dtype=np.int16))
    np.save(root / "feats.npy", f)
    np.save(root / "audio.npy", np.concatenate(audio))
    (root / "clips.jsonl").write_text("\n".join(map(json.dumps, clips)) + "\n", encoding="utf-8")
    (root / "meta.json").write_text(json.dumps({
        "format": 1, "sample_rate": 24000, "hop": 300, "voices": VOICES,
        "energy_norm": {"mean": 0.0, "std": 1.0}, "mcep_mean": f[:, :48].mean(0).tolist(),
        "mcep_std": f[:, :48].std(0).tolist(), "lf0_mean": float(f[:, 53].mean()),
        "lf0_std": float(f[:, 53].std()), "n_clips": 12, "n_frames": len(f), "hours": 0.01,
    }), encoding="utf-8")
    return root


@pytest.fixture()
def english(tmp_path, monkeypatch):
    """A tiny checkpoint with the layout of the English release, instead of the download."""
    torch.manual_seed(1)
    predictor, vocoder = ViVutPredictor({**PREDICTOR, "num_speakers": 3}), ViVutVocoder(VOCODER)
    predictor.lf0_mean.fill_(4.9)
    predictor.mcep_mean.fill_(0.3)
    ck = {
        "pred_state_dict": predictor.state_dict(), "vocoder_state_dict": vocoder.state_dict(),
        "predictor_config": predictor.config(), "vocoder_config": vocoder.config(),
        "voices": ["af_a", "am_b", "bf_c"], "step": 7,
    }
    torch.save(ck, tmp_path / "english.pt")
    (tmp_path / "vocab.json").write_text(json.dumps(BASE_VOCAB), encoding="utf-8")
    monkeypatch.setattr(vi, "get_pt_model_path", lambda: tmp_path / "english.pt")
    monkeypatch.setattr(vi, "get_vocab_path", lambda: tmp_path / "vocab.json")
    return ck


def _args(phase, pack_dir, out, steps, *more):
    return [
        "--phase", phase, "--pack", str(pack_dir), "--out-dir", str(out), "--steps", str(steps),
        "--batch-size", "4", "--crop-frames", "40", "--warmup-steps", "2", "--log-every", "1",
        "--eval-every", "100", "--save-every", "100", "--val-clips", "2", "--device", "cpu", *more,
    ]


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


# -- loader -----------------------------------------------------------------------------
def test_batch_equals_the_manifest_loader(pack_dir, tmp_path):
    import soundfile as sf

    pack, idx, crop = Pack(pack_dir), np.array([0, 5, 3]), 24
    rows = []
    for i in idx:
        f = pack.feats[pack.frame_off[i] :][: pack.n_frames[i]]
        tok = slice(pack.tok_off[i], pack.tok_off[i] + pack.n_tok[i])
        np.savez(
            tmp_path / f"{i}.npz", ids=pack.tokens[tok].astype(np.int64), spk_id=pack.spk_id[i],
            durs=pack.durs[tok].astype(np.int64), mcep=f[:, :48], bap=f[:, 48:53],
            log_f0=f[:, 53], voicing=f[:, 54], energy=f[:, 55],
        )
        wav = pack.audio[pack.frame_off[i] :][: pack.n_frames[i]].reshape(-1)
        sf.write(tmp_path / f"{i}.wav", wav, 24000, subtype="PCM_16")
        rows.append({"id": str(i), "feat_path": tmp_path / f"{i}.npz", "audio_path": tmp_path / f"{i}.wav"})
    old = build_vocoder_batch(rows, crop, np.random.default_rng(3))

    class SameCrops:
        def random(self, n):
            return (old["starts"].numpy() + 0.5) / (pack.n_frames[idx] - crop + 1)

    new = to_device(pack.batch(idx, crop, SameCrops(), audio=True), CPU)
    assert new.keys() == old.keys() | {"frame_ok", "token_ok"}
    assert torch.equal(new["frame_ok"], new["f_mask"]) and torch.equal(new["token_ok"], new["p_mask"])
    width = old["ids"].shape[1]
    for k, v in old.items():
        got = new[k][:, :width] if k in ("ids", "p_mask", "durs") else new[k]
        torch.testing.assert_close(got, v)
    assert (new["ids"][:, width:] == 178).all() and new["p_mask"][:, width:].sum() == 0


def test_window_has_context_and_covers_the_clip(pack_dir):
    pack = Pack(pack_dir)
    idx = np.full(500, 3)  # one clip, many draws
    n, crop, window = pack.n_frames[3], 40, 8
    b = pack.batch(idx, crop, np.random.default_rng(0), window)
    at = b["starts"] + b["win"]
    assert set(at) == set(range(n - window + 1))  # every position, start and end included
    assert (b["starts"] >= 0).all() and (b["starts"] <= n - crop).all()
    # Full lookahead unless the clip ends, all remaining frames as left context.
    room = np.minimum(LOOKAHEAD, n - at - window)
    assert (crop - b["win"] - window >= room).all()
    assert b["wav"].shape == (500, crop * 300)


def test_short_clips_are_padded(pack_dir):
    pack = Pack(pack_dir)
    n = pack.n_frames[0]
    b = to_device(pack.batch(np.array([0]), n + 10, np.random.default_rng(0), window=n + 5), CPU)
    assert b["f_mask"].sum() == n and b["win"][0] == 0
    assert not b["wav"][0, n * 300 :].any() and not b["mcep"][0, n:].any()


def test_beginnings_are_clips_of_their_own(pack_dir):
    whole, pack = Pack(pack_dir), Pack(pack_dir, beginnings=True)
    (new,) = pack.split("beginning")  # clip 6 has too little left after its pause
    assert pack.clips[new]["id"] == "vm_y-3+10" and pack.spk_id[new] == pack.spk_id[3]
    for name in ("train", "val"):
        np.testing.assert_array_equal(whole.split(name), pack.split(name))

    a, b = (to_device(pack.batch(np.array([i]), 200, audio=True), CPU) for i in (3, new))
    n, m = int(a["f_mask"].sum()), int(b["f_mask"].sum())
    lead = int(b["durs"][0, 0])
    assert 3 <= lead <= 5 and b["ids"][0, 0] == 0
    # The same frames up to the end of the clip, the last ones of the pause as silence before it.
    for k in ("mcep", "lf0", "voi", "energy"):
        assert torch.equal(b[k][0, :m], a[k][0, n - m : n])
    assert torch.equal(b["wav"][0, : m * 300], a["wav"][0, (n - m) * 300 : n * 300])
    tail = int(b["p_mask"].sum()) - 1
    end = int(a["p_mask"].sum())
    assert torch.equal(b["ids"][0, 1 : tail + 1], a["ids"][0, end - tail : end])
    assert torch.equal(b["durs"][0, 1 : tail + 1], a["durs"][0, end - tail : end])
    # Positions count from the new beginning.
    phone, pos = frame_positions(b["durs"][0, : tail + 1].numpy(), 0, m)
    np.testing.assert_array_equal(b["p2f"][0, :m], phone)
    np.testing.assert_allclose(b["pos"][0, :m], pos)
    # Whole clips are untouched by the extra rows.
    old, same = (p.batch(np.arange(10), 60, np.random.default_rng(1), window=8) for p in (whole, pack))
    assert all(np.array_equal(old[k], same[k]) for k in old)


def test_share_of_beginnings_and_voices():
    pack = types.SimpleNamespace(
        split=lambda name: np.arange(100) if name == "train" else np.arange(100, 160),
        rare_tone_weights=lambda idx: np.ones(len(idx)),
        spk_id=np.array([0] * 100 + [0] * 50 + [1] * 10),
        clips=[{}] * 160,
    )
    idx, weights = training_rows(pack, 1 / 3)
    at = make_sampler(idx, weights, 16, seed=0)
    drawn = np.concatenate([at(s) for s in range(1000)])
    assert (drawn >= 100).mean() == pytest.approx(1 / 3, abs=0.01)
    assert (drawn >= 150).mean() == pytest.approx(1 / 6, abs=0.01)  # both voices equally often
    idx, _ = training_rows(pack, 0.0)
    assert len(idx) == 100


def test_share_of_the_second_round():
    groups = {  # name: (clips, voice, fields of the clip)
        "old": (100, 0, {}), "talk": (64, 0, {"round": 2, "source": "talk"}),
        "single": (4, 0, {"round": 2, "source": "single"}), "other voice": (4, 1, {"round": 2, "source": "talk"}),
        "beginning": (10, 0, {"round": 1}), "new beginning": (5, 0, {"round": 2, "source": "talk"}),
    }
    name = np.repeat(list(groups), [n for n, _, _ in groups.values()])
    pack = types.SimpleNamespace(
        split=lambda split: np.flatnonzero(np.char.endswith(name, "beginning") == (split == "beginning")),
        rare_tone_weights=lambda idx: np.ones(len(idx)),
        spk_id=np.concatenate([[v] * n for n, v, _ in groups.values()]),
        clips=[c for n, _, c in groups.values() for _ in range(n)],
    )

    def shares(*args):
        idx, weights = training_rows(pack, *args)
        assert len(set(idx)) == len(idx)
        return {g: float(weights[name[idx] == g].sum() / weights.sum()) for g in groups if g in name[idx]}

    assert shares(0.5) == pytest.approx({"old": 0.5, "beginning": 0.5})
    # The voices share the 0.3 equally, and 16 times as many clips get 4 times as many rows.
    assert shares(0.5, 0.3) == pytest.approx(
        {"old": 0.35, "beginning": 0.35, "talk": 0.12, "single": 0.03, "other voice": 0.15}
    )
    pack.clips = [{}] * len(name)
    with pytest.raises(ValueError, match="second round"):
        training_rows(pack, 0.5, 0.3)


def test_listed_frames_are_in_no_loss(pack_dir, english):
    pack = Pack(pack_dir)
    first, end = int(pack.durs[pack.tok_off[5]]), int(pack.durs[pack.tok_off[5] :][:4].sum())
    row = {"id": pack.clips[5]["id"], "first_frame": first, "end_frame": end, "wrong": ["tone"]}
    (pack_dir / "first_syllables.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    pack = Pack(pack_dir)
    predictor, vocoder, _ = vi.load_models(vi.get_pt_model_path(), pack, seed=0)

    def losses(spoil):
        b = to_device(pack.batch(np.array([5, 7]), 48, audio=True), CPU)
        assert b["frame_ok"][0, first:end].sum() == 0 and b["frame_ok"][1].equal(b["f_mask"][1])
        assert b["token_ok"][0, :5].tolist() == [1, 0, 0, 0, 1]  # BOS, the syllable, its coda is listed no more
        assert not b["wav"][0, first * 300 : end * 300].any()
        if spoil:  # what the teacher did there must not matter
            for k in ("mcep", "lf0", "voi", "bap", "energy"):
                b[k][0, first:end] = 0.77
            b["durs"][0, 1:4] = 9.0
        log_dur, raw, feats, spk = vi.predict(predictor, b, lambda: torch.autocast("cpu", enabled=False))
        wav = vi.render(vocoder, feats, spk, b)
        assert not wav[0, first * 300 : end * 300].any() and wav[0, end * 300 :].any()
        return vi.predictor_losses(predictor, log_dur, raw, feats, b)

    clean, spoiled = losses(False), losses(True)
    assert all(torch.equal(clean[k], spoiled[k]) for k in clean)


def test_several_listed_syllables_in_one_clip(pack_dir):
    pack = Pack(pack_dir)
    end = np.cumsum(pack.durs[pack.tok_off[5] :][: pack.n_tok[5]]).tolist()
    rows = [{"id": pack.clips[5]["id"], "first_frame": end[a - 1], "end_frame": end[a + 1]} for a in (1, 5)]
    (pack_dir / "wrong_syllables.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    assert Pack(pack_dir).token_ok[pack.tok_off[5] :][:8].tolist() == [1, 0, 0, 1, 1, 0, 0, 1]
    rows = [{**rows[0], "first_frame": end[7], "end_frame": end[8]}]  # both lists count
    (pack_dir / "first_syllables.jsonl").write_text(json.dumps(rows[0]), encoding="utf-8")
    assert Pack(pack_dir).token_ok[pack.tok_off[5] :][:9].tolist() == [1, 0, 0, 1, 1, 0, 0, 1, 0]


def test_sampler_epochs_and_weights():
    idx = np.arange(100, 140)
    at = make_sampler(idx, np.ones(40), 8, seed=1)
    epoch = np.concatenate([at(s) for s in range(5)])
    assert sorted(epoch) == list(idx)
    assert not np.array_equal(epoch, np.concatenate([at(s) for s in range(5, 10)]))
    # A batch depends only on (seed, step).
    np.testing.assert_array_equal(at(3), make_sampler(idx, np.ones(40), 8, seed=1)(3))
    weights = np.ones(40)
    weights[7] = 3.0
    at = make_sampler(idx, weights, 8, seed=1)
    drawn = np.concatenate([at(s) for s in range(5 * 50)])
    assert 2.5 < (drawn == 107).sum() / 50 < 3.1
    # Fewer clips than the batch size still gives full batches.
    assert len(make_sampler(idx[:3], np.ones(3), 8, seed=0)(5)) == 8


def test_rare_tones_are_sampled_more_often(pack_dir):
    pack = Pack(pack_dir)
    train = pack.split("train")
    weights = pack.rare_tone_weights(train)
    assert weights.argmax() == 0  # the only clip with hỏi
    assert weights.min() >= 0.5 and weights.max() <= 3.0


def test_tone_of_covers_nucleus_and_coda(pack_dir):
    pack = Pack(pack_dir)
    at = np.flatnonzero(pack.is_tone)
    assert set(pack.tokens[at]) <= TONE_IDS
    for offset in (1, 2):
        np.testing.assert_array_equal(pack.tone_of[at + offset], pack.tokens[at])
    assert (pack.tone_of > 0).sum() == 2 * len(at)


def test_prefetch_passes_errors_on():
    def make(step):
        if step == 2:
            raise KeyError("broken batch")
        return step * 10

    got = []
    with pytest.raises(KeyError, match="broken batch"):
        for step, value in prefetch(make, 0, 5):
            got.append((step, value))
    assert got == [(0, 0), (1, 10)]


# -- warm start -------------------------------------------------------------------------
def test_warm_start_tokens_voices_and_statistics(pack_dir, english):
    meta = Pack(pack_dir).meta
    model = vi.warm_start(english, BASE_VOCAB, meta, seed=0)
    old, new = english["pred_state_dict"], model.state_dict()
    rows = embedding_warm_start(BASE_VOCAB)
    for row, src in rows.items():
        cos = torch.cosine_similarity(new["emb.weight"][row], old["emb.weight"][src], dim=0)
        assert cos > 0.95
    assert not torch.equal(new["emb.weight"][VI_TOKEN_IDS["<ngang>"]], new["emb.weight"][VI_TOKEN_IDS["<sac>"]])
    kept = [i for i in range(179) if i not in rows]
    torch.testing.assert_close(new["emb.weight"][kept], old["emb.weight"][kept])
    # Female = mean of af_a and bf_c, male = am_b.
    assert model.num_speakers == 2
    female = old["voice_table"][[0, 2]].mean(0)
    assert torch.cosine_similarity(new["voice_table"][0], female, dim=0) > 0.95
    assert torch.cosine_similarity(new["voice_table"][1], old["voice_table"][1], dim=0) > 0.95
    # New statistics, same function.
    torch.testing.assert_close(new["mcep_std"], torch.tensor(meta["mcep_std"]))
    english_model = ViVutPredictor(english["predictor_config"])
    english_model.load_state_dict(old)
    h = torch.randn(1, 5, 16)
    for a, b in zip(model._split_outputs(model.out_head(h)), english_model._split_outputs(english_model.out_head(h))):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


def test_a_widened_vocoder_sounds_the_same_at_first():
    torch.manual_seed(0)
    small = ViVutVocoder({"dim": 12, "mid_dim": 16, "head_mid": 8, "spk_dim": 8, "latent_dim": 4})
    wide = vi.widen(small, head_mid=20, mid_dim=0)
    both = vi.widen(small, head_mid=20, mid_dim=40)
    assert (wide.head_mid, wide.mid_dim, both.head_mid, both.mid_dim) == (20, 16, 20, 40)
    n = 30
    feats = (torch.full((2, n), 5.0), torch.ones(2, n), torch.randn(2, n, 48) * 0.1 - 1, torch.rand(2, n, 5),
             torch.randn(2, n, 4), torch.zeros(2, n), torch.randn(2, 8))
    wav = small(*feats)
    assert wav.abs().max() > 0.01
    torch.testing.assert_close(wide(*feats), wav)
    torch.testing.assert_close(both(*feats), wav)
    both(*feats).square().sum().backward()  # the new units can learn
    assert both.head2.weight.grad[:, 8:].abs().max() > 0 and both.blocks[0].pw2.weight.grad[:, 16:].abs().max() > 0


def _voice(f0, noise, frames=60):
    t = torch.arange(frames * 300) / 24000
    wav = sum(torch.sin(2 * np.pi * k * f0 * t + k * k) for k in range(1, int(8000 / f0))) * 0.02
    return (wav + noise * torch.randn(len(t), generator=torch.Generator().manual_seed(0))).unsqueeze(0)


@pytest.mark.parametrize("f0", [90.0, 230.0])
def test_harmonic_ratio_measures_the_noise_in_the_gaps(f0):
    at = torch.arange(10, 50, 4).unsqueeze(0)
    quiet, loud = (vi.harmonic_ratio(_voice(f0, x), torch.full(at.shape, f0), at) for x in (0.02, 0.06))
    assert quiet.shape == (1, 10, 6) and (quiet > loud).float().mean() > 0.95
    assert (quiet - loud).mean().item() == pytest.approx(np.log(9), abs=0.4)  # 9.5 dB more noise


def test_valley_loss_pulls_the_noise_to_the_level_of_the_teacher():
    n = 60
    b = {"lf0": torch.full((1, n), float(np.log(230.0))), "voi": torch.ones(1, n), "frame_ok": torch.ones(1, n)}
    real, own = _voice(230.0, 0.004), torch.full((1, n), float(np.log(215.0)))
    assert vi.valley_loss(real, real, b["lf0"], b) == 0
    gain = torch.tensor(5.0, requires_grad=True)  # the model has another pitch and five times the noise
    fake = _voice(215.0, 0.0) + gain * (_voice(215.0, 0.004) - _voice(215.0, 0.0))
    loss = vi.valley_loss(fake, real, own, b)
    loss.backward()
    assert loss > 1 and gain.grad > 0
    assert vi.valley_loss(_voice(215.0, 0.004), real, own, b) < 0.4 * loss
    b["voi"][:] = 0  # nothing to compare without a voice
    assert vi.valley_loss(fake, real, own, b) == 0


# -- forward and optimizer --------------------------------------------------------------
@pytest.mark.parametrize("frames", [40, 300])  # below and above the chunk size of the model
def test_run_block_equals_the_model(frames):
    torch.manual_seed(0)
    block = ViVutPredictor({**PREDICTOR, "dec_loops": 2, "dec_window": 20, "dec_lookahead": 3}).decoder
    with torch.no_grad():
        block.loop_emb.normal_()
        block.sink_k.normal_()
    x, film = torch.randn(3, frames, 16), torch.randn(3, 2, 2, 16) * 0.3
    mask = (torch.arange(frames) < torch.tensor([[frames], [frames - 7], [5]])).float()
    x = x * mask.unsqueeze(-1)
    torch.testing.assert_close(vi.run_block(block, x, mask, film), block(x, mask, film), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(vi.run_block(block, x, mask), block(x, mask), atol=1e-5, rtol=1e-5)


def test_a_crop_with_its_start_equals_the_whole_sentence():
    torch.manual_seed(0)
    block = ViVutPredictor({**PREDICTOR, "dec_loops": 2, "dec_window": 20, "dec_lookahead": 3}).decoder
    with torch.no_grad():
        block.loop_emb.normal_()
        block.sink_k.normal_()
    x, film, start = torch.randn(2, 300, 16), torch.randn(2, 2, 2, 16) * 0.3, torch.tensor([150, 60])
    crop = torch.stack([x[i, s : s + 100] for i, s in enumerate(start.tolist())])
    whole = vi.run_block(block, x, torch.ones(2, 300), film)
    whole = torch.stack([whole[i, s : s + 100] for i, s in enumerate(start.tolist())])
    inside = slice(2 * 19, 100 - 2 * 3)  # frames that see nothing outside of the crop
    same = vi.run_block(block, crop, torch.ones(2, 100), film, start)
    torch.testing.assert_close(same[:, inside], whole[:, inside], atol=1e-5, rtol=1e-5)
    from_zero = vi.run_block(block, crop, torch.ones(2, 100), film)
    assert (from_zero - whole)[:, inside].abs().max() > 0.01


@pytest.mark.parametrize("fused", [False, True])
def test_guarded_step_skips_what_is_not_finite(fused):
    w = torch.nn.Parameter(torch.ones(3))
    opt = torch.optim.AdamW([w], lr=0.1, fused=fused)

    def step(target):
        opt.zero_grad()
        loss = (w - target).abs().mean()
        loss.backward()
        return vi.guarded_step(opt, loss, 1.0)

    _, bad = step(torch.zeros(3))
    after, moments = w.detach().clone(), opt.state[w]["exp_avg"].clone()
    assert bad == 0 and (after < 1).all()
    # The gradient of |w - nan| is finite; only the loss shows that something is wrong.
    _, bad = step(torch.tensor([0.0, float("nan"), 0.0]))
    assert bad == 1 and torch.equal(w, after) and torch.equal(opt.state[w]["exp_avg"], moments)
    assert opt.state[w]["step"] == 1
    _, bad = step(torch.zeros(3))
    assert bad == 0 and (w < after).all()


def test_groups_are_clipped_on_their_own():
    a, b = torch.nn.Parameter(torch.zeros(4)), torch.nn.Parameter(torch.zeros(4))
    opt = torch.optim.SGD([{"params": [a]}, {"params": [b]}], lr=1.0, fused=False)
    loss = 0.1 * a.sum() + 1000.0 * b.sum()
    loss.backward()
    norms, bad = vi.guarded_step(opt, loss, 1.0)
    assert bad == 0 and [n.item() for n in norms] == pytest.approx([0.2, 2000.0])
    torch.testing.assert_close(a, torch.full((4,), -0.1))  # not shrunk by the other group
    torch.testing.assert_close(b, torch.full((4,), -0.5), rtol=1e-4, atol=1e-4)


# -- moods ------------------------------------------------------------------------------
def _set_moods(root, moods):
    """Give clips a mood: {clip: mood}, all others are neutral. The voices alternate, vf_x is even.
    "moc" is written the way the teacher script does it: neutral, but made along with the moods."""
    rows = _rows(root / "clips.jsonl")
    for i, row in enumerate(rows):
        row.pop("mood", None)
        row["round"] = 1 + 2 * (i in moods and moods[i] != "neutral")
        if i in moods:
            row["mood"] = None if moods[i] == "moc" else moods[i]
    (root / "clips.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")


MOODS = {1: "neutral", 2: "vui", 3: "vui", 4: "buon", 5: "vui", 6: "moc", 8: "vui"}


def test_a_mood_has_a_voice_vector_of_its_own(pack_dir):
    _set_moods(pack_dir, MOODS)
    pack = Pack(pack_dir, beginnings=True)
    assert pack.rows == ["vf_x", "vm_y", "vf_x-buon", "vf_x-moc", "vf_x-vui", "vm_y-vui"]
    assert pack.row_id[:9].tolist() == [0, 1, 4, 5, 2, 5, 3, 1, 4] and pack.spk_id[:4].tolist() == [0, 1, 0, 1]
    assert pack.batch(np.array([2, 7]), 20)["spk"].tolist() == [4, 1]
    assert not len(pack.split("beginning"))  # the only clip with a long enough part has a mood
    assert set(pack.split("train")) | set(pack.split("mood_val")) == set(range(10))
    idx, _ = training_rows(pack, 1 / 3)
    assert set(idx) == {0, 1, 7, 9}  # moods only if they are asked for
    idx, w = training_rows(pack, 1 / 3, moods=0.6)
    share = np.bincount(pack.row_id[idx], w / w.sum(), 6)
    trained = np.unique(pack.row_id[[i for i in pack.split("train") if i in MOODS and i != 1]])
    np.testing.assert_allclose(share[trained], 0.6 / len(trained))
    np.testing.assert_allclose(share[:2].sum(), 0.4)
    idx, _ = training_rows(pack, 1 / 3, moods=1.0)
    assert set(idx) <= set(MOODS) - {1}
    pack.set_rows(["vf_x", "vm_y", "vm_y-vui", "vf_x-vui", "vf_x-buon", "vf_x-moc"])
    assert pack.row_id[2:7].tolist() == [3, 2, 4, 2, 5]
    _set_moods(pack_dir, {})
    with pytest.raises(ValueError, match="mood"):
        training_rows(Pack(pack_dir), 0.0, moods=0.5)


def test_mood_vectors_share_a_direction():
    rows = ["vf_x", "vm_y", "vf_x-moc", "vf_x-vui", "vm_y-vui", "vm_y-buon"]
    voices = torch.randn(2, 224, generator=torch.Generator().manual_seed(0)) * 0.2
    moods = vi.Moods(rows, 2, voices[[0, 1, 0, 0, 1, 1]])
    assert moods.names == ["buon", "vui"]
    torch.testing.assert_close(moods.table(voices), voices[[0, 1, 0, 0, 1, 1]])  # starts as the voices
    assert moods.penalty() == 0
    with torch.no_grad():
        moods.shared[1] = 0.1  # vui
        moods.own[0] = 0.5  # how the other system speaks vf_x
        moods.own[2, :3] = 0.02
    table = moods.table(voices)
    torch.testing.assert_close(table[3] - table[2], torch.full((224,), 0.1))  # the mood without the other system
    torch.testing.assert_close(table[4] - table[1], moods.shared[1] + moods.own[2])  # vm_y has no such row
    torch.testing.assert_close(table[5], voices[1])
    size = voices.square().mean()
    want = (0.01 + 10 * moods.own[2].square().mean()) / size
    torch.testing.assert_close(moods.penalty(), want)  # the reference row costs nothing
    table.sum().backward()
    assert moods.shared.grad[1].eq(2).all() and moods.own.grad[0].eq(2).all()
    # A later run starts where this one ended.
    again = vi.Moods(rows, 2, table.detach())
    torch.testing.assert_close(again.table(voices), table)
    torch.testing.assert_close(again.shared[1], moods.shared[1] + moods.own[[1, 2]].mean(0))


def test_mood_statistics_compare_averages(pack_dir, english):
    pack = Pack(pack_dir)
    predictor, _, _ = vi.load_models(vi.get_pt_model_path(), pack, seed=0)
    b = to_device(pack.batch(np.arange(4), int(pack.n_frames[:4].max())), CPU)
    raw = torch.zeros(*b["lf0"].shape, predictor.out_dim)
    raw[..., 0] = (b["lf0"] - predictor.lf0_mean) / predictor.lf0_std
    raw[..., 2:50] = (b["mcep"] - predictor.mcep_mean) / predictor.mcep_std
    raw[..., -1] = b["energy"]
    log_dur, one = b["durs"].log(), torch.zeros(4, dtype=torch.long)
    assert vi.mood_statistics(predictor, log_dur, raw, b, one) < 1e-8
    # One semitone too high in one clip and too low in another: right on average.
    step = torch.tensor([1.0, -1.0, 0.0, 0.0]) / vi.SEMITONES / predictor.lf0_std
    off = raw.clone()
    off[..., 0] += step[:, None]
    assert vi.mood_statistics(predictor, log_dur, off, b, one) < 1e-8
    # But not if the two clips are different moods: 1 semitone in two of three groups, 1 of 3 numbers.
    got = vi.mood_statistics(predictor, log_dur, off, b, torch.tensor([2, 3, 0, 0]))
    assert got.item() == pytest.approx(2 / 3 / 3, rel=1e-3)
    # A melody that is 10% narrower and speech that is 5% slower are one unit each.
    flat = raw.clone()
    voiced = b["frame_ok"] * (b["voi"] > 0.5)
    middle = (raw[..., 0] * voiced).sum(1, keepdim=True) / voiced.sum(1, keepdim=True)
    flat[..., 0] = middle + np.exp(-0.1) * (raw[..., 0] - middle)
    assert vi.mood_statistics(predictor, log_dur, flat, b, one).item() == pytest.approx(1 / 3, rel=0.05)
    assert vi.mood_statistics(predictor, log_dur + 0.05, raw, b, one).item() == pytest.approx(1 / 3, rel=0.1)


def test_colour_is_what_the_vectors_leave_out(pack_dir, english):
    _set_moods(pack_dir, MOODS)
    pack, off = Pack(pack_dir), lambda: torch.autocast("cpu", enabled=False)
    model, _, _ = vi.load_models(vi.get_pt_model_path(), pack, seed=0)
    noise = torch.Generator().manual_seed(0)
    voices = model.voice_table.detach()
    moods = voices[[0, 0, 0, 1]] + 0.2 * torch.randn(4, model.voice_dim, generator=noise)
    model.voice_table = torch.nn.Parameter(torch.cat([voices, moods]))  # they change the sound already
    shade = 0.2 * torch.randn(6, 6, generator=noise)
    for i, (a, n) in enumerate(zip(pack.frame_off, pack.n_frames)):
        with torch.no_grad():
            mcep = vi.predict(model, to_device(pack.batch(np.array([i]), int(n)), CPU), off)[2][2][0]
        clip = pack.feats[a : a + n]
        clip[:, :48] = mcep.numpy()
        clip[:, 1:7] += shade[pack.row_id[i]].numpy()
        clip[clip[:, 54] < 0.5, 1:7] += 1.0  # unvoiced frames do not count
    train = pack.split("train")
    colour = vi.fit_colour(model, pack, train, CPU)
    seen = np.isin(np.arange(6), pack.row_id[train])
    assert seen[[0, 1]].all() and seen[2:].sum() >= 3
    # All clips of a voice may be off by the same: that is not the mood.
    torch.testing.assert_close(colour[seen], (shade - shade[[0, 1, 0, 0, 0, 1]])[seen], atol=1e-4, rtol=0)
    assert not colour[:2].any() and not colour[~seen].any()


def test_moods_are_learned_and_nothing_else_moves(pack_dir, english, tmp_path):
    first = tmp_path / "first"
    vi.main(_args("predictor", pack_dir, first, 1))
    ckpt = first / "checkpoints" / "predictor_latest.pt"
    old = torch.load(ckpt, weights_only=True)
    assert old["voices"] == VOICES
    _set_moods(pack_dir, MOODS)
    pack = Pack(pack_dir)
    predictor, _, source = vi.load_models(ckpt, pack, 0)
    table = old["pred_state_dict"]["voice_table"]
    assert torch.equal(predictor.voice_table.detach(), table[[0, 1, 0, 0, 0, 1]]) and source["rows"] == pack.rows

    more = ["--init", str(ckpt), "--lr", "0", "--lr-moods", "0.02", "--mood-share", "1"]
    parts, whole = tmp_path / "parts", tmp_path / "whole"
    vi.main(_args("predictor", pack_dir, parts, 4, *more, "--resume", "--max-minutes", "1e-6"))
    vi.main(_args("predictor", pack_dir, parts, 4, *more, "--resume"))
    vi.main(_args("predictor", pack_dir, whole, 4, *more))
    a, b = (torch.load(d / "resume.pt", weights_only=True) for d in (parts, whole))
    assert _same(a["moods"], b["moods"]) and len(b["ema"]) == 2
    new = torch.load(whole / "checkpoints" / "predictor_latest.pt", weights_only=True)
    assert new["voices"] == pack.rows
    for k, v in new["pred_state_dict"].items():
        assert torch.equal(v[:2] if k == "voice_table" else v, old["pred_state_dict"][k]), k
    moved = (new["pred_state_dict"]["voice_table"] - predictor.voice_table.detach()).abs().amax(1)
    trained = sorted({pack.row_id[i] for i in pack.split("train")} - {0, 1})
    assert (moved[trained] > 1e-3).all()
    log = _rows(whole / "train_log.jsonl")[-1]
    assert log["mood_size"] > 0 and log["mood_stats"] > 0
    assert "grad_norm_moods" in log and "grad_norm" not in log
    assert set(_rows(whole / "eval_log.jsonl")[-1]["mood_size"]) == {"buon", "vui", "own"}

    # The waveform tells the vectors what they do to the vocoder, which stays as it is, too.
    wave = tmp_path / "wave"
    vi.main(_args("e2e", pack_dir, wave, 2, "--init", str(whole / "checkpoints" / "predictor_latest.pt"),
                  *more[2:], "--window-frames", "8", "--w-adv", "0", "--w-fm", "0"))
    end = torch.load(wave / "checkpoints" / "e2e_latest.pt", weights_only=True)
    assert _same(end["vocoder_state_dict"], new["vocoder_state_dict"])
    assert torch.equal(end["pred_state_dict"]["voice_table"][:2], table)
    # Colour is measured after the first phase and goes on from there; the voices themselves have none.
    assert new["colour"].shape == end["colour"].shape == (6, 6)
    assert not new["colour"][:2].any() and not end["colour"][:2].any()
    assert new["colour"][trained].abs().amax(1).min() > 0
    assert (end["colour"] - new["colour"])[trained].abs().amax(1).min() > 0
    vi.main(_args("e2e", pack_dir, tmp_path / "more", 1, "--init", str(wave / "checkpoints" / "e2e_latest.pt"),
                  "--lr", "0", "--lr-moods", "1e-12", *more[6:], "--window-frames", "8", "--w-adv", "0", "--w-fm", "0"))
    kept = torch.load(tmp_path / "more" / "checkpoints" / "e2e_latest.pt", weights_only=True)
    torch.testing.assert_close(kept["colour"], end["colour"], atol=1e-6, rtol=0)  # a later run goes on from it
    # What the training hears is what a voice with a colour sounds like.
    model, _, source = vi.load_models(wave / "checkpoints" / "e2e_latest.pt", pack, 0)
    b = to_device(pack.batch(np.array([2, 3]), 30), CPU)
    off = lambda: torch.autocast("cpu", enabled=False)
    plain = vi.predict(model, b, off)[2]
    full = vi.predict(model, b, off, torch.cat([model.voice_table, source["colour"]], dim=1))[2]
    moved = (full[2] - plain[2])[:, 0]
    torch.testing.assert_close(moved[:, 1:7], plain[1][:, :1] * source["colour"][b["spk"]], atol=1e-5, rtol=0)
    assert not moved[:, 7:].any() and all(torch.equal(full[k], plain[k]) for k in (0, 1, 3, 4, 5))
    assert not torch.equal(end["pred_state_dict"]["voice_table"], new["pred_state_dict"]["voice_table"])
    assert "disc" not in _rows(wave / "train_log.jsonl")[-1]

    # With a rate for the other weights they learn as well, but the voices keep their vectors.
    vi.main(_args("predictor", pack_dir, tmp_path / "all", 2, *more[:2], "--lr", "0.001", *more[4:-1], "0.5"))
    end = torch.load(tmp_path / "all" / "checkpoints" / "predictor_latest.pt", weights_only=True)["pred_state_dict"]
    assert torch.equal(end["voice_table"][:2], table) and not torch.equal(end["emb.weight"], old["pred_state_dict"]["emb.weight"])

    # A pack without moods can use the checkpoint, and keeps all of its rows.
    _set_moods(pack_dir, {})
    model, _, source = vi.load_models(whole / "checkpoints" / "predictor_latest.pt", Pack(pack_dir), 0)
    assert len(model.voice_table) == 6 and source["rows"] == pack.rows
    with pytest.raises(ValueError, match="moods"):
        vi.main(_args("predictor", pack_dir, tmp_path / "none", 1, *more[:-2]))


# -- losses -----------------------------------------------------------------------------
def test_duration_loss_keeps_the_total_length():
    """The best constant for skewed durations is their mean, not their (shorter) geometric mean."""
    durs, mask = torch.tensor([[1.0, 2.0, 3.0, 30.0]]), torch.ones(1, 4)

    def slope(constant):
        x = torch.tensor(constant).log().requires_grad_()
        vi.duration_loss(x.expand(1, 4), durs, mask).backward()
        return x.grad.item()

    assert slope(9.0) == pytest.approx(0.0, abs=1e-5)  # the mean
    assert slope(3.66) < 0 < slope(12.0)  # the geometric mean is too short
    assert vi.duration_loss(durs.log(), durs, mask).item() == pytest.approx(0.0, abs=1e-6)


def test_contour_loss_sees_a_wrong_movement():
    """Same level error everywhere, but one contour moves the wrong way: a different tone."""
    t = torch.linspace(-1, 1, 40)[None]
    mask = torch.ones(1, 40)
    shifted, turned = t + 0.5, t + 0.5 * torch.where(torch.arange(40) % 24 < 12, 1.0, -1.0)
    assert (shifted - t).abs().mean() == (turned - t).abs().mean()
    assert vi.contour_loss(turned, t, mask) > 1.5 * vi.contour_loss(shifted, t, mask)


def test_teacher_mix_and_cqt_discriminator(pack_dir, english):
    pack = Pack(pack_dir)
    predictor, vocoder, _ = vi.load_models(vi.get_pt_model_path(), pack, seed=0)
    b = to_device(pack.batch(np.array([1, 2]), 40, np.random.default_rng(0), window=8), CPU)
    _, _, feats, spk = vi.predict(predictor, b, lambda: torch.autocast("cpu", enabled=False))
    plain, mixed = (vi.render(vocoder, feats, spk, b, mix) for mix in (0.0, 0.5))
    assert not torch.allclose(plain[0], mixed[0]) and torch.equal(plain[1], mixed[1])
    # A 440 Hz tone peaks in its own constant-Q bin.
    wav = torch.sin(2 * torch.pi * 440 * torch.arange(9600) / 24000)[None]
    bins = vi.SpecDiscriminator(0, channels=4).magnitudes(wav)[0].mean(1)
    assert abs(80.0 * 2 ** (int(bins.argmax()) / 24) / 440 - 1) < 0.03


# -- training ---------------------------------------------------------------------------
def test_predictor_phase_learns_and_resumes_exactly(pack_dir, english, tmp_path):
    whole, parts = tmp_path / "whole", tmp_path / "parts"
    vi.main(_args("predictor", pack_dir, whole, 12, "--lr", "0.01"))
    # The budget is used up after the first step; the same command then finishes the run.
    vi.main(_args("predictor", pack_dir, parts, 12, "--lr", "0.01", "--resume", "--max-minutes", "1e-6"))
    assert torch.load(parts / "resume.pt", weights_only=False)["step"] == 1
    vi.main(_args("predictor", pack_dir, parts, 12, "--lr", "0.01", "--resume"))

    a, b = (torch.load(d / "resume.pt", weights_only=False) for d in (whole, parts))
    assert a["step"] == b["step"] == 12
    assert _same(a["predictor"], b["predictor"])
    assert all(torch.equal(x, y) for x, y in zip(a["ema"], b["ema"]))
    # The learning rate continues on the same curve, down to 5% at the end.
    lr = [[r["lr"] for r in _rows(d / "train_log.jsonl") if "lr" in r] for d in (whole, parts)]
    assert lr[0] == lr[1] and len(lr[0]) == 12 and max(lr[0]) == 0.01 and lr[0][-1] < 0.001
    log = _rows(whole / "train_log.jsonl")
    assert log[0]["event"] == "start" and log[0]["args"]["lr"] == 0.01 and "--phase predictor" in log[0]["command"]
    assert log[-1]["loss"] < 0.9 * log[1]["loss"]
    evals = _rows(whole / "eval_log.jsonl")
    assert [e["step"] for e in evals] == [0, 12]
    assert set(VOICES) < set(evals[0]) and {"f0", "tf_f0", "mcd", "mel", "dur_mae", "dur_ratio"} < set(evals[0]["all"])
    assert len(list((whole / "samples").glob("step000012_*.wav"))) == 2
    # The vocoder is not trained in this phase.
    assert _same(a["vocoder"], english["vocoder_state_dict"])


@pytest.fixture()
def fake_recognizer(monkeypatch):
    module = types.ModuleType("training.vi.recognizer")
    seen = {}

    def load_recognizer(path, device):
        return path

    def token_labels(ids):
        return ids % 5, torch.where(ids > 0, ids % 6, -100)

    def phonetic_loss(model, fake, real, seg, tone):
        assert fake.shape == real.shape and seg.shape == tone.shape == (fake.shape[0], fake.shape[1] // 300)
        seen.update(model=model, seg=seg)
        return {"seg": (fake - real).abs().mean(), "tone": (fake - real).square().mean()}

    module.load_recognizer, module.token_labels, module.phonetic_loss = load_recognizer, token_labels, phonetic_loss
    monkeypatch.setitem(sys.modules, "training.vi.recognizer", module)
    monkeypatch.setattr("training.vi.recognizer", module, raising=False)
    return seen


class TinyDiscriminators(vi.Discriminators):
    """The production classes with a few channels, to keep the CPU runs short."""

    def __init__(self, cqt=False):
        torch.nn.Module.__init__(self)
        self.period = vi.MultiPeriodDiscriminator((2,), (4,))
        self.spec = torch.nn.ModuleList([vi.SpecDiscriminator(512, channels=4)])


def test_discriminators_have_one_output_per_view():
    with torch.no_grad():
        outs, maps = vi.Discriminators(cqt=True)(torch.randn(1, 4800) * 0.1)
    assert len(outs) == len(maps) == 5 + 3 + 1 and all(torch.isfinite(o).all() for o in outs)


def test_e2e_phase_resume_phonetic_loss_and_release(
    pack_dir, english, tmp_path, fake_recognizer, monkeypatch
):
    monkeypatch.setattr(vi, "Discriminators", TinyDiscriminators)
    first = tmp_path / "predictor"
    vi.main(_args("predictor", pack_dir, first, 1))
    more = [
        "--init", str(first / "checkpoints" / "predictor_latest.pt"), "--window-frames", "8",
        "--adv-start", "1", "--adv-ramp", "2", "--phonetic", "loss.pt", "--w-phon", "0.5", "--w-valley", "1",
    ]
    whole, parts = tmp_path / "whole", tmp_path / "parts"
    vi.main(_args("e2e", pack_dir, whole, 4, *more))
    vi.main(_args("e2e", pack_dir, parts, 4, *more, "--resume", "--max-minutes", "1e-6"))
    vi.main(_args("e2e", pack_dir, parts, 4, *more, "--resume"))
    a, b = (torch.load(d / "resume.pt", weights_only=False) for d in (whole, parts))
    for k in ("predictor", "vocoder", "disc"):
        assert _same(a[k], b[k]), k

    before = torch.load(first / "checkpoints" / "predictor_latest.pt", weights_only=True)["pred_state_dict"]
    for k, v in a["predictor"].items():
        if k.startswith(vi.FIXED_IN_E2E):
            assert torch.equal(v, before[k]), k
    assert not torch.equal(a["predictor"]["decoder.qkv.weight"], before["decoder.qkv.weight"])

    log = _rows(whole / "train_log.jsonl")
    assert log[0]["init"]["lang"] == "vi" and log[0]["weights"]["seg"] == 0.5
    assert "adv" not in log[2] and "seg" not in log[2]  # the discriminators learn alone first
    assert {"disc", "adv", "fm", "mel", "seg", "tone"} <= set(log[-1])
    assert fake_recognizer["model"] == "loss.pt" and (fake_recognizer["seg"] == -100).any()

    # The way TorchBackend loads and runs a checkpoint.
    ck = torch.load(whole / "checkpoints" / "e2e_latest.pt", map_location="cpu", weights_only=False)
    assert ck["lang"] == "vi" and ck["voices"] == VOICES and ck["step"] == 4
    predictor, vocoder = ViVutPredictor(ck["predictor_config"]), ViVutVocoder(ck["vocoder_config"])
    predictor.load_state_dict(ck["pred_state_dict"], strict=True)
    vocoder.load_state_dict(ck["vocoder_state_dict"], strict=True)
    voice = predictor.voice_table[:1].detach()
    ids = torch.tensor([[0, BASE_VOCAB["m"], VI_TOKEN_IDS["<hoi>"], BASE_VOCAB["a"], 0]])
    with torch.inference_mode():
        _, *feats = predictor.infer_from_voice(ids, voice)
        wav = vocoder(*feats, voice[:, predictor.enc_dim :])
    assert wav.shape[1] >= 5 * 300 and torch.isfinite(wav).all()

    # A second run that goes on with the discriminators of the first one, here without changing them.
    again = tmp_path / "again"
    more += ["--init-disc", str(whole / "resume.pt"), "--lr-d", "0", "--voc-head-mid", "60", "--resume",
             "--f0-glide", "--noise-stream"]
    vi.main(_args("e2e", pack_dir, again, 1, *more))
    vi.main(_args("e2e", pack_dir, again, 1, *more))  # a widened run can be resumed, too
    ck = torch.load(again / "checkpoints" / "e2e_latest.pt", weights_only=True)
    assert ck["vocoder_config"]["head_mid"] == 60 and ck["vocoder_state_dict"]["head0.weight"].shape[0] == 60
    vocoder = vi.load_models(again / "checkpoints" / "e2e_latest.pt", Pack(pack_dir), 0)[1]
    assert vocoder.f0_glide and vocoder.noise_stream
    assert not torch.equal(vocoder.noise_re, a["vocoder"]["noise_re"])  # not the noise of the first run
    assert _same(torch.load(again / "resume.pt", weights_only=True)["disc"], a["disc"])
    assert "step 4" in _rows(again / "train_log.jsonl")[0]["init"]["disc"]
    assert not (again / "checkpoints" / "e2e_best.pt").exists()


def test_a_checkpoint_for_other_voices_is_refused(pack_dir, english, tmp_path):
    torch.save({**english, "lang": "vi", "voices": ["vf_z"]}, tmp_path / "other.pt")
    with pytest.raises(ValueError, match="voices"):
        vi.main(_args("e2e", pack_dir, tmp_path / "run", 1, "--init", str(tmp_path / "other.pt")))


def test_non_finite_steps_are_skipped_and_counted(pack_dir, english, tmp_path):
    feats = np.load(pack_dir / "feats.npy")
    feats[: Pack(pack_dir).n_frames[0], 0] = np.nan  # clip 0 is corrupt
    np.save(pack_dir / "feats.npy", feats)
    out = tmp_path / "run"
    vi.main(_args("predictor", pack_dir, out, 8))
    state = torch.load(out / "resume.pt", weights_only=False)
    assert 0 < state["skipped"] < 8 and _rows(out / "train_log.jsonl")[-1]["skipped"] == state["skipped"]
    assert all(torch.isfinite(v).all() for v in state["predictor"].values())


def test_a_new_learning_rate_is_used_after_a_restart(pack_dir, english, tmp_path):
    out = tmp_path / "run"
    vi.main(_args("predictor", pack_dir, out, 6, "--lr", "0.01", "--resume", "--max-minutes", "1e-6"))
    vi.main(_args("predictor", pack_dir, out, 6, "--lr", "0.001", "--resume"))
    lr = [r["lr"] for r in _rows(out / "train_log.jsonl") if "lr" in r]
    state = torch.load(out / "resume.pt", weights_only=True)
    assert max(lr[1:]) <= 0.001 and state["opt"]["param_groups"][0]["base_lr"] == 0.001
    assert state["opt"]["param_groups"][0]["lr"] == pytest.approx(lr[-1])


def test_best_checkpoint_survives_a_restart(pack_dir, english, tmp_path, monkeypatch):
    mel = iter([9.0, 3.0, 2.0, 2.5, 2.2])  # step 0 and after each step
    monkeypatch.setattr(vi, "evaluate", lambda *a, **k: {"all": {"mel": next(mel)}})
    out, more = tmp_path / "run", ["--eval-every", "1", "--save-every", "1", "--resume"]
    vi.main(_args("predictor", pack_dir, out, 4, *more, "--max-minutes", "1e-6"))
    vi.main(_args("predictor", pack_dir, out, 4, *more))
    ckpts = out / "checkpoints"
    step = {n: torch.load(ckpts / f"predictor_{n}.pt", weights_only=True)["step"] for n in ("best", "latest")}
    assert step == {"best": 2, "latest": 4}
    assert len(list(ckpts.glob("predictor_step*.pt"))) == 4  # all are kept


def test_a_stop_file_saves_and_ends_the_run(pack_dir, english, tmp_path, monkeypatch):
    out, seen = tmp_path / "run", []
    real = vi.guarded_step

    def step(*args):
        seen.append(1)
        if len(seen) == 3:
            (out / "STOP").touch()
        return real(*args)

    monkeypatch.setattr(vi, "guarded_step", step)
    vi.main(_args("predictor", pack_dir, out, 6, "--resume"))
    assert len(seen) == 3 and torch.load(out / "resume.pt", weights_only=True)["step"] == 3
    vi.main(_args("predictor", pack_dir, out, 6, "--resume"))  # the file does not stop the next run
    assert len(seen) == 6 and not (out / "STOP").exists()
    whole = tmp_path / "whole"
    vi.main(_args("predictor", pack_dir, whole, 6))
    a, b = (torch.load(d / "resume.pt", weights_only=True) for d in (out, whole))
    assert _same(a["predictor"], b["predictor"])


def test_keep_alive_restarts_after_progress_and_gives_up_without(tmp_path, monkeypatch):
    out, calls = tmp_path / "run", []
    out.mkdir()
    # (does this attempt save before it ends, exit code)
    plan = [(True, 1), (False, 1), (False, 1), (True, 1), (True, 0)]

    def run(cmd, check):
        saves, code = plan[len(calls)]
        calls.append(cmd)
        if saves:
            (out / "resume.pt").write_text(str(len(calls)), encoding="utf-8")
            os.utime(out / "resume.pt", (len(calls), len(calls)))
        return types.SimpleNamespace(returncode=code)

    monkeypatch.setattr(vi.subprocess, "run", run)
    monkeypatch.setattr(vi, "RESTART_DELAY_S", 0)
    argv = ["--phase", "predictor", "--pack", "p", "--out-dir", str(out), "--keep-alive"]
    assert vi.main(argv) == 0 and len(calls) == 5
    assert calls[0][-1] == "--resume" and "--keep-alive" not in calls[0]

    calls.clear()
    plan[:] = [(False, 7)] * 5
    assert vi.main(argv) == 7 and len(calls) == 3


def test_waveform_losses_do_not_move_the_pitch(pack_dir, english, tmp_path, monkeypatch):
    """Only the explicit loss trains F0: with its weight at 0 the F0 output row stays put."""
    monkeypatch.setitem(vi.PREDICTOR_WEIGHTS, "lf0", 0.0)
    monkeypatch.setattr(vi, "Discriminators", TinyDiscriminators)
    out = tmp_path / "run"
    vi.main(_args("e2e", pack_dir, out, 2, "--window-frames", "8", "--adv-start", "0", "--weight-decay", "0"))
    before = vi.warm_start(english, BASE_VOCAB, Pack(pack_dir).meta, seed=0).out_head.weight
    after = torch.load(out / "resume.pt", weights_only=False)["predictor"]["out_head.weight"]
    torch.testing.assert_close(after[0], before[0].detach())
    assert not torch.allclose(after[2:50], before[2:50])


# -- evaluation -------------------------------------------------------------------------
def test_evaluation_aligns_tokens_of_different_length(pack_dir, english, monkeypatch):
    """A model that speaks the teacher's features at half speed has no F0 or spectral error."""
    pack = Pack(pack_dir)
    predictor, vocoder, _ = vi.load_models(vi.get_pt_model_path(), pack, seed=0)
    clip = {tuple(pack.tokens[o : o + n]): i for i, (o, n) in enumerate(zip(pack.tok_off, pack.n_tok))}

    def infer_single(ids, spk):
        i = clip[tuple(ids[0].tolist())]
        f = torch.from_numpy(pack.feats[pack.frame_off[i] :][: pack.n_frames[i]]).repeat_interleave(2, 0)[None]
        durs = torch.from_numpy(pack.durs[pack.tok_off[i] :][: pack.n_tok[i]]).long() * 2
        return durs, f[..., 53], f[..., 54], f[..., :48], f[..., 48:53], torch.zeros(1, f.shape[1], 32), f[..., 55]

    monkeypatch.setattr(predictor, "infer_single", infer_single)
    m = vi.evaluate(predictor, vocoder, pack, vi.fixed_clips(pack, "val", 2), CPU)
    assert m["all"]["f0"] == pytest.approx(0.0, abs=1e-3) and m["all"]["mcd"] == pytest.approx(0.0, abs=1e-3)
    assert m["all"]["dur_ratio"] == pytest.approx(2.0) and m["all"]["dur_r"] == pytest.approx(1.0, abs=1e-3)
    assert m["all"]["tf_f0"] > 0 and set(m) == {"all", *VOICES}
