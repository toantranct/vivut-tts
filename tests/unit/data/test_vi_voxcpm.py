"""The batched VoxCPM2 against the loop of its package, with a tiny model of random weights.

The package is not in our environment, only in the one that generates the moods, so here this is skipped.
Run it there with: python tests/unit/data/test_vi_voxcpm.py
"""
from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":  # that environment has another package with the name "data"
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "data/vi"))
    from voxcpm_batch import VoxCPMBatch, longest
else:
    from data.vi.voxcpm_batch import VoxCPMBatch, longest

JOBS = [{"text": "(sad)Xin chào.", "wav": "a", "seed": 1}, {"text": "Ừ.", "wav": "b", "seed": 2},
        {"text": "(very happy)Vui quá!", "wav": "b", "seed": 3},
        {"text": "(an old man, deep voice)Chào cháu.", "seed": 4}]  # nobody to clone: an invented voice


def tiny_model():
    import torch
    from voxcpm.model.voxcpm2 import VoxCPM2Model, VoxCPMConfig
    from voxcpm.modules.audiovae import AudioVAEConfigV2, AudioVAEV2

    class Letters:
        vocab: dict = {}

    rope = {"type": "longrope", "long_factor": [1.0] * 4, "short_factor": [1.0] * 4,
            "original_max_position_embeddings": 512}
    lm = {"bos_token_id": 1, "eos_token_id": 2, "hidden_size": 32, "intermediate_size": 64,
          "max_position_embeddings": 512, "num_attention_heads": 4, "num_hidden_layers": 2,
          "num_key_value_heads": 2, "rms_norm_eps": 1e-5, "rope_scaling": rope, "vocab_size": 200,
          "use_mup": False, "scale_emb": 1.0, "dim_model_base": 32, "scale_depth": 1.4,
          "rope_theta": 10000.0, "kv_channels": 8}
    small = {"hidden_dim": 32, "ffn_dim": 64, "num_heads": 4, "num_layers": 1, "kv_channels": 8}
    config = VoxCPMConfig(
        lm_config=lm, patch_size=4, feat_dim=8, residual_lm_num_layers=2, residual_lm_no_rope=True,
        scalar_quantization_latent_dim=16, encoder_config=small, dit_config={**small, "cfm_config": {}},
        max_length=512, device="cpu", dtype="float32")
    vae = AudioVAEV2(AudioVAEConfigV2(encoder_dim=4, encoder_rates=[2, 4], latent_dim=8, decoder_dim=16,
                                      decoder_rates=[4, 2]))
    torch.manual_seed(0)
    model = VoxCPM2Model(config, Letters(), vae, device="cpu").float().eval()
    model.text_tokenizer = lambda text: [5 + ord(c) % 90 for c in text]
    clips = {name: torch.randn(n, 4, 8) for name, n in (("a", 7), ("b", 3))}
    model._encode_wav = lambda wav, **_: clips[wav]
    return model


def alone(model, job: dict):
    """The clip as the package makes it, with the noise of the job."""
    import torch

    n = longest(len(model.text_tokenizer(job["text"])))
    noise = iter(torch.randn(n, 8, 4, generator=torch.Generator().manual_seed(job["seed"])))
    cfm = model.feat_decoder

    def forward(mu, n_timesteps, patch_size, cond, temperature=1.0, cfg_value=1.0):
        t = torch.linspace(1, 0, n_timesteps + 1)
        t = t + (torch.cos(torch.pi / 2 * t) - 1 + t)
        return cfm.solve_euler(x=next(noise)[None], t_span=t, mu=mu, cond=cond, cfg_value=cfg_value)

    cfm.forward = forward
    try:
        return model.generate(target_text=job["text"], reference_wav_path=job.get("wav", "")).flatten().numpy()
    finally:
        del cfm.forward


def test_a_clip_is_the_same_in_a_batch_and_alone():
    if __name__ != "__main__":
        import pytest

        pytest.importorskip("voxcpm")
    import numpy as np
    import torch

    model = tiny_model()
    expected = [alone(model, job) for job in JOBS]
    model.base_lm.setup_cache(1, 1, "cpu", torch.float32)
    batch = VoxCPMBatch(model)(JOBS)
    single = [VoxCPMBatch(model)([job])[0] for job in JOBS]
    assert len({len(x) for x in expected}) > 1  # some end earlier than others
    for want, got, one in zip(expected, batch, single):
        assert want.shape == got.shape == one.shape
        assert np.abs(want - got).max() < 1e-3 * np.abs(want).max()
        assert np.abs(want - one).max() < 1e-3 * np.abs(want).max()


def test_the_longest_clip():
    assert longest(5) == 40 and longest(10_000) == 2000


if __name__ == "__main__":
    test_a_clip_is_the_same_in_a_batch_and_alone()
    test_the_longest_clip()
    print("ok")
