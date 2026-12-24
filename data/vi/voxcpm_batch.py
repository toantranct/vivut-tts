"""VoxCPM2 for many clips at once, the teacher that can act.

VoxCPM2 (OpenBMB, Apache-2.0) clones a voice from a few seconds of it and follows an instruction in
front of the text: "(sad, disappointed, soft and slow voice)Mình lại không được đi rồi.". Its package
makes one clip at a time and is then as slow as real time on our GPU, because every small step waits for
Python. Here all clips of a batch share each step. A clip has its own noise, its own positions and its
own end, and it never sees the padding of the others, so it is the same clip as alone: in float32 the
difference to the package was between -54 and -113 dB in a test of three clips.

It needs the environment in which voxcpm is installed, not ours. That one has another package with the
name "data", so this file is started as a script (mood_takes does it):

    ENV/python data/vi/voxcpm_batch.py --model DIR --jobs jobs.jsonl --out DIR

A row of the jobs has "id", "text", "wav" (the reference), "seed" and "path" (below --out). Without "wav" the
model invents a voice, one that fits the description in front of the text (data.vi.speakers). The clips
are trimmed and set to the level of all our clips; made.jsonl gets a row for each, and clips that have
one are skipped, so a run can be stopped and started again.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SR = 48000
LONGEST = 6.0  # steps per token of the text and its instruction, the limit of the package
MIN_STEPS = 2
DECODE_AT_ONCE = 8  # clips in the audio decoder, which needs more memory than the rest


def longest(n_tokens: int) -> int:
    """Steps of 0.16 s after which a clip is cut off."""
    return min(int(n_tokens * LONGEST + 10), 2000)


def load(model_dir: str | Path, device: str = "cuda") -> "VoxCPMBatch":
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    from voxcpm import VoxCPM

    model = VoxCPM.from_pretrained(str(model_dir), load_denoiser=False, optimize=False, device=device).tts_model
    # Three times faster than bfloat16 on a processor that has to imitate that.
    return VoxCPMBatch(model.float() if device == "cpu" else model)


class VoxCPMBatch:
    def __init__(self, model) -> None:
        """``model``: a VoxCPM2Model of the package."""
        import torch

        self.torch, self.m = torch, model
        for lm in (model.base_lm, model.residual_lm):
            lm.kv_cache = None  # made for one clip of 8192 steps
        weight = next(model.base_lm.parameters())
        self.device, self.dtype = weight.device, weight.dtype
        self.refs: dict[str, object] = {}

    def __call__(self, jobs: list[dict], cfg: float = 2.0, steps: int = 10) -> list[np.ndarray]:
        """48 kHz audio of {"text": instruction and text, "wav": reference clip or nothing, "seed": int}."""
        with self.torch.inference_mode():
            return self.decode(self.latents(jobs, cfg, steps))

    # -- the prompt --------------------------------------------------------------------------------
    def reference(self, wav: str):
        if wav not in self.refs:
            self.refs[wav] = self.m._encode_wav(wav, padding_mode="right").float()
        return self.refs[wav]

    def prompt(self, text: str, wav: str | None):
        """(token ids [T], audio features [T, patch, dim], which of the T are audio)."""
        torch, m = self.torch, self.m
        words = [*m.text_tokenizer(text), m.audio_start_token]
        if not wav:
            shape = len(words), m.patch_size, m.audio_vae.latent_dim
            return torch.tensor(words), torch.zeros(shape), torch.zeros(len(words), dtype=torch.bool)
        ref = self.reference(wav)
        tokens = [m.ref_audio_start_token, *[0] * len(ref), m.ref_audio_end_token, *words]
        feats = torch.zeros(len(tokens), *ref.shape[1:])
        feats[1 : 1 + len(ref)] = ref
        audio = torch.zeros(len(tokens), dtype=torch.bool)
        audio[1 : 1 + len(ref)] = True
        return torch.tensor(tokens), feats, audio

    # -- generation --------------------------------------------------------------------------------
    def latents(self, jobs: list[dict], cfg: float, steps: int) -> list:
        """The latent frames [n, patch, dim] of every clip."""
        torch, m, dev, B = self.torch, self.m, self.device, len(jobs)
        prompts = [self.prompt(j["text"], j.get("wav")) for j in jobs]
        limit = [longest(len(m.text_tokenizer(j["text"]))) for j in jobs]
        T, S = max(len(p[0]) for p in prompts), max(limit)
        patch, dim = prompts[0][1].shape[1:]
        tokens = torch.zeros(B, T, dtype=torch.long)
        feats, audio = torch.zeros(B, T, patch, dim), torch.zeros(B, T, dtype=torch.bool)
        seen, at = torch.zeros(B, T + S, dtype=torch.bool), torch.zeros(B, T, dtype=torch.long)
        noise = torch.zeros(B, S, dim, patch)
        for b, (t, f, a) in enumerate(prompts):  # padded on the left, so that all prompts end together
            n = T - len(t)
            tokens[b, n:], feats[b, n:], audio[b, n:] = t, f, a
            seen[b, n:], at[b, n:] = True, torch.arange(len(t))  # what comes after is seen too
            own = torch.Generator().manual_seed(int(jobs[b]["seed"]))
            noise[b, : limit[b]] = torch.randn(limit[b], dim, patch, generator=own)
        tokens, audio, seen, at = (x.to(dev) for x in (tokens, audio, seen, at))
        feats, noise = feats.to(dev, self.dtype), noise.to(dev, self.dtype)

        said = m.enc_to_lm_proj(m.feat_encoder(feats))
        is_audio = audio[..., None].to(self.dtype)
        x = (1 - is_audio) * m.base_lm.embed_tokens(tokens) + is_audio * said
        past = torch.ones(T, T, dtype=torch.bool, device=dev).tril()
        # A place of the padding sees itself, otherwise its attention would be 0 / 0.
        mask = (seen[:, None, None, :T] & past) | torch.eye(T, dtype=torch.bool, device=dev)
        base, rest = self.cache(m.base_lm, B, T + S), self.cache(m.residual_lm, B, T + S)
        h = self.layers(m.base_lm, x, at, mask, base, 0)
        h = m.fsq_layer(h) * is_audio + h * (1 - is_audio)
        r = self.layers(m.residual_lm, m.fusion_concat_proj(torch.cat([h, is_audio * said], -1)), at,
                        mask, rest, 0)
        h, r, before, at = h[:, -1], r[:, -1], feats[:, -1], at[:, -1]

        out: list[list] = [[] for _ in jobs]
        rows = list(range(B))  # the clips that go on
        for i in range(S):
            mu = torch.cat([m.lm_to_dit_proj(h), m.res_to_dit_proj(r)], -1)
            y = self.flow(noise[:, i], mu, before.transpose(1, 2).contiguous(), steps, cfg).transpose(1, 2)
            for k, b in enumerate(rows):
                out[b].append(y[k])
            stop = m.stop_head(m.stop_actn(m.stop_proj(h))).argmax(-1).tolist()
            stay = [k for k, b in enumerate(rows)
                    if not (i > MIN_STEPS and stop[k] == 1) and i + 1 < limit[b]]
            if not stay:
                break
            if len(stay) < len(rows):
                rows, keep = [rows[k] for k in stay], torch.tensor(stay, device=dev)
                y, at, seen, noise = y[keep], at[keep], seen[keep], noise[keep]
                base, rest = base[:, :, keep], rest[:, :, keep]
            said, at, before = m.enc_to_lm_proj(m.feat_encoder(y[:, None])), at + 1, y
            mask = seen[:, None, None, : T + i + 1]
            h = m.fsq_layer(self.layers(m.base_lm, said, at[:, None], mask, base, T + i))
            r = self.layers(m.residual_lm, m.fusion_concat_proj(torch.cat([h, said], -1)), at[:, None],
                            mask, rest, T + i)[:, 0]
            h = h[:, 0]
        return [torch.stack(x) for x in out]

    def cache(self, lm, B: int, S: int):
        a = lm.layers[0].self_attn
        return self.torch.zeros(2, len(lm.layers), B, a.num_key_value_heads, S, a.head_dim,
                                device=self.device, dtype=self.dtype)

    def layers(self, lm, x, at, mask, cache, start: int):
        """The layers of a MiniCPMModel with positions and a mask for every row. The new keys go to
        cache[start:]."""
        from voxcpm.modules.minicpm4.model import apply_rotary_pos_emb

        rope = None if lm.rope_emb is None else [e[:, None] for e in lm.rope_emb(at)]
        B, T, _ = x.shape
        for i, layer in enumerate(lm.layers):
            a, n = layer.self_attn, layer.input_layernorm(x)
            q = a.q_proj(n).view(B, T, a.num_heads, a.head_dim).transpose(1, 2)
            k = a.k_proj(n).view(B, T, a.num_key_value_heads, a.head_dim).transpose(1, 2)
            v = a.v_proj(n).view(B, T, a.num_key_value_heads, a.head_dim).transpose(1, 2)
            if rope is not None:
                q, k = apply_rotary_pos_emb(q, k, *rope)
            cache[0, i, :, :, start : start + T], cache[1, i, :, :, start : start + T] = k, v
            y = self.torch.nn.functional.scaled_dot_product_attention(
                q.contiguous(), cache[0, i, :, :, : start + T], cache[1, i, :, :, : start + T],
                attn_mask=mask, enable_gqa=True)
            x = x + a.o_proj(y.transpose(1, 2).reshape(B, T, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return lm.norm(x)

    def flow(self, noise, mu, before, steps: int, cfg: float):
        """UnifiedCFM.forward with noise from outside: the next patch of every row."""
        torch = self.torch
        t = torch.linspace(1, 0, steps + 1, device=mu.device, dtype=mu.dtype)
        t = t + (torch.cos(torch.pi / 2 * t) - 1 + t)
        return self.m.feat_decoder.solve_euler(x=noise, t_span=t, mu=mu, cond=before, cfg_value=cfg)

    def decode(self, latents: list) -> list[np.ndarray]:
        """The decoder looks only back, so zeros after the end of a clip do not change it."""
        torch, m, out = self.torch, self.m, []
        for k in range(0, len(latents), DECODE_AT_ONCE):
            part = [x.reshape(-1, x.shape[-1]).float() for x in latents[k : k + DECODE_AT_ONCE]]
            z = torch.nn.utils.rnn.pad_sequence(part, batch_first=True).transpose(1, 2)
            audio = m.audio_vae.decode(z)[:, 0].float().cpu().numpy()
            out += [x[: len(p) * m._decode_chunk_size] for x, p in zip(audio, part)]
        return out


def save(path: Path, audio: np.ndarray, raw: Path | None = None) -> dict:
    """Write the finished clip, and to ``raw`` the audio as it was; its duration, and how loud the voice was."""
    from synthesize_vieneu import active_rms, save_clip

    path.parent.mkdir(parents=True, exist_ok=True)
    if raw:
        import soundfile as sf

        raw.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(raw), np.clip(audio, -1, 1), SR, subtype="PCM_16")
    level = 20 * np.log10(max(active_rms(audio[:: SR // 24000]), 1e-6))
    return {"duration_s": save_clip(path, audio), "level_db": round(float(level), 2)}


def main() -> int:
    from synthesize_vieneu import open_append, read_jsonl

    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Clips with VoxCPM2 in batches")
    ap.add_argument("--model", type=Path, required=True, help="directory of openbmb/VoxCPM2")
    ap.add_argument("--jobs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--raw", type=Path, help="also keep the audio as it was, 48 kHz, in this directory")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--cfg", type=float, default=2.0, help="how closely it follows the prompt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--minutes", type=float, default=0, help="stop after this time, without an error")
    args = ap.parse_args()

    made = args.out / "made.jsonl"
    done = {r["id"] for r in read_jsonl(made)}
    jobs = [j for j in read_jsonl(args.jobs) if j["id"] not in done]
    print(f"{len(done)} clips done, {len(jobs)} to make", flush=True)
    if not jobs:
        return 0
    teacher = load(args.model, args.device)
    count, seconds, t0 = 0, 0.0, time.time()
    pending: deque = deque()
    with open_append(made) as f, ThreadPoolExecutor(6) as pool:

        def collect() -> None:
            nonlocal count, seconds
            for job, saved in pending.popleft():
                row = {"id": job["id"], **saved.result()}
                f.write(json.dumps(row) + "\n")
                count, seconds = count + 1, seconds + row["duration_s"]
            f.flush()

        def make(part: list[dict]) -> list[np.ndarray]:
            try:
                return teacher(part, args.cfg)
            except teacher.torch.OutOfMemoryError:
                if len(part) == 1:
                    raise
            teacher.torch.cuda.empty_cache()  # outside of "except", which holds on to the tensors
            half = len(part) // 2
            return make(part[:half]) + make(part[half:])

        for k in range(0, len(jobs), args.batch_size):
            part = jobs[k : k + args.batch_size]
            pending.append([(j, pool.submit(save, args.out / j["path"], x, args.raw and args.raw / j["path"]))
                            for j, x in zip(part, make(part))])
            late = args.minutes and time.time() - t0 > 60 * args.minutes
            last = late or k + args.batch_size >= len(jobs)
            # A clip that is noted is never made again, so note what is written as soon as possible.
            while pending and (last or len(pending) > 3 or all(f.done() for _, f in pending[0])):
                collect()
            if last or (k // args.batch_size) % 5 == 4:
                dt = time.time() - t0
                print(f"{count}/{len(jobs)} clips, {seconds / 3600:.2f} h of audio, RTF {dt / max(seconds, 0.1):.3f}, "
                      f"{(len(jobs) - count) / max(count, 1) * dt / 60:.1f} min left", flush=True)
            if last:
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
