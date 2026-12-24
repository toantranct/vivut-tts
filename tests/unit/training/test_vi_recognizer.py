from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from torch import nn

from vivut.text.textnorm_vi import TONE_TOKENS, VI_TOKEN_IDS, build_vi_vocab, tokenize_ipa
from training.vi import recognizer as R

IGN = R.IGNORE
IDS = {**R._ID, " ": 16, ",": 3, "ˈ": 156, "ʤ": 82}
# "toàn học Mary,": # t̪ w <huyen> aː -n | h <nang_nhap> ɔ -k | m ˈ ɛ ɹ i , #   (Mary is foreign)
WORDS = [0, *(IDS[t] for t in tokenize_ipa("t̪wˌaː2n hˈɔ6k mˈɛɹi,")), 0]


def _token_labels(ids: list[int]) -> list[np.ndarray]:
    return [y[0].numpy().copy() for y in R.token_labels(torch.tensor([ids]))]


# -- labels -----------------------------------------------------------------------------
def test_token_labels_follow_the_syllable():
    seg, tone = _token_labels([*WORDS, 178, 178])  # 178 is padding
    assert [R.SEG_CLASSES[c] if c >= 0 else None for c in seg] == [
        "sil", "t̪", "w", None, "aː", "-n", "sil", "h", None, "ɔ", "-k", "sil",
        "m", None, "ɛ", "ɹ", "i", "sil", "sil", None, None,
    ]
    # Only the nucleus and the coda carry the tone; "Mary" has none.
    assert [R.TONE_CLASSES[c] if c >= 0 else None for c in tone] == [
        None, None, None, None, "huyen", "huyen", None, None, None, "nang", "nang", *[None] * 10,
    ]


def test_every_vietnamese_token_has_a_class():
    build_vi_vocab(R._BASE_IDS)  # raises if a hard-coded English id is taken by a new token
    ids = torch.tensor([[i for t, i in VI_TOKEN_IDS.items() if t not in TONE_TOKENS]])
    assert (R.token_labels(ids)[0] > 0).all()
    assert len({R._ID[c] for c in R.SEG_CLASSES[1:]}) == R.N_SEG - 1
    assert set(R._TONE_CLASS) == set(TONE_TOKENS)
    assert R._TONE_CLASS["<sac_nhap>"] == R._TONE_CLASS["<sac>"]
    assert R._TONE_CLASS["<nang_nhap>"] == R._TONE_CLASS["<nang>"]
    assert sorted(set(R._TONE_CLASS.values())) == list(range(R.N_TONES))


def test_clean_labels_drops_boundaries_and_unreal_pauses():
    lab = torch.tensor([[0, 0, 0, 0, 0, 7, 7, 0, 9, 9, 9, 9, IGN, 3]])
    out, weight = R.clean_labels(lab, pauses=True)
    assert out[0].tolist() == [IGN, 0, 0, 0, IGN, 7, 7, IGN, IGN, 9, 9, IGN, IGN, 3]
    third, half = 1 / 3, 1 / 2  # every segment that is left has the total weight 1
    np.testing.assert_allclose(
        weight[0], [0, third, third, third, 0, half, half, 0, 0, half, half, 0, 0, 1]
    )


# -- models -----------------------------------------------------------------------------
@pytest.mark.parametrize("role", ["loss", "judge"])
def test_frames_are_centred(role):
    """Frame t is centred on sample 300 t + 150: reversed audio gives reversed frames."""
    torch.manual_seed(0)
    wav = torch.randn(1, 40 * R.HOP) * 0.05 * torch.linspace(0, 1, 40 * R.HOP)
    model = R.PhoneRecognizer(role).eval()
    seg, tone = model.segments.features, model.tones.features
    torch.testing.assert_close(seg(wav.flip(1)).flip(1, 2), seg(wav), atol=1e-3, rtol=1e-3)
    pitch = slice(len(R.F0_GRID))
    there, back = tone(wav)[..., pitch], tone(wav.flip(1)).flip(1)[..., pitch]
    torch.testing.assert_close(back, there, atol=1e-3, rtol=1e-3)
    assert [z.shape for z in model(wav)] == [(1, 40, R.N_SEG), (1, 40, R.N_TONES)]


@pytest.mark.parametrize("role", ["loss", "judge"])
def test_context_is_too_short_for_words(role):
    """The segment stream must not reach far enough to guess a word from its neighbours."""
    model = R.PhoneRecognizer(role).eval()
    wav = (torch.randn(1, 160 * R.HOP) * 0.05).requires_grad_()
    for logits, reach in zip(model(wav), (0.55, 0.75)):
        grad = torch.autograd.grad(logits[0, 80].sum(), wav, retain_graph=True)[0][0]
        at = torch.nonzero(grad)[:, 0] - (80 * R.HOP + 150)
        assert at.abs().max() < reach * R.FS


def test_tone_stream_finds_the_pitch():
    """The strongest pitch candidate follows the F0 of a harmonic sound at any level."""
    t = torch.arange(30 * R.HOP) / R.FS
    model = R.CombConvTones()
    for f0 in (90.0, 150.0, 330.0):
        wav = sum(torch.sin(2 * np.pi * h * f0 * t) / h for h in range(1, 12)) * 0.02
        for level in (1.0, 0.1):
            comb = model.features(level * wav[None])[0, 15, : len(R.F0_GRID)]
            assert abs(12 * np.log2(R.F0_GRID[int(comb.argmax())] / f0)) < 0.5


@pytest.mark.parametrize("role", ["loss", "judge"])
def test_phonetic_loss(role):
    torch.manual_seed(0)
    model = R.PhoneRecognizer(role).eval().requires_grad_(False)
    real = torch.randn(2, 32 * R.HOP) * 0.05
    seg = torch.randint(0, R.N_SEG, (2, 8)).repeat_interleave(4, 1)
    tone = torch.randint(0, R.N_TONES, (2, 4)).repeat_interleave(8, 1)
    same = R.phonetic_loss(model, real, real, seg, tone)
    assert set(same) == {"seg", "tone"} and all(abs(v.item()) < 1e-6 for v in same.values())
    for fake in (torch.zeros_like(real), torch.randn_like(real), real * 0.5):
        fake = fake.clone().requires_grad_()  # silence, clipping and a lower level
        out = R.phonetic_loss(model, fake, real, seg, tone)
        (out["seg"] + out["tone"]).backward()
        assert all(torch.isfinite(v) and v > 0 for v in out.values())
        assert torch.isfinite(fake.grad).all()
    none = R.phonetic_loss(model, fake, real, torch.full_like(seg, IGN), torch.full_like(tone, IGN))
    assert none["seg"].item() == none["tone"].item() == 0.0


# -- scoring ----------------------------------------------------------------------------
class Listener(nn.Module):
    """Hears the given token labels where every sample is 1 or -1, and "sil" elsewhere."""

    def __init__(self, seg: np.ndarray, tone: np.ndarray, durs: np.ndarray) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.labels = [torch.from_numpy(np.repeat(np.maximum(y, 0), durs)) for y in (seg, tone)]

    def forward(self, wav: torch.Tensor):
        audible = (wav.view(-1, R.HOP).abs() == 1).all(1)
        assert len(audible) == len(self.labels[0])
        return [
            8.0 * nn.functional.one_hot(y * audible, n)[None].float()
            for y, n in zip(self.labels, (R.N_SEG, R.N_TONES))
        ]


def test_score_segments_reports_a_wrong_coda():
    durs = np.array([3, 2, 2, 1, 5, 4, 1, 3, 1, 4, 3, 1, 2, 1, 3, 2, 3, 2, 2])
    seg, tone = _token_labels(WORDS)
    seg[5] = R.SEG_CLASSES.index("-ŋ")  # the voice says "toàng"
    wav = np.ones(durs.sum() * R.HOP - 77)  # a few samples may be missing at the end
    rows = R.score_segments(Listener(seg, tone, durs), wav, WORDS, durs)
    assert [(r["syllable"], r["token"], r["role"], r["target"], r["pred"]) for r in rows] == [
        (0, 1, "onset", "t̪", "t̪"), (0, 2, "glide", "w", "w"), (0, 4, "nucleus", "aː", "aː"),
        (0, 5, "coda", "-n", "-ŋ"), (0, 4, "tone", "huyen", "huyen"),
        (1, 7, "onset", "h", "h"), (1, 9, "nucleus", "ɔ", "ɔ"), (1, 10, "coda", "-k", "-k"),
        (1, 9, "tone", "nang", "nang"),
    ]
    assert rows[3]["p"] < 0.01 and rows[0]["p"] > 0.9
    assert all(abs(r["post"].sum() - 1) < 1e-5 for r in rows)
    assert R.accuracy(rows) == {"onset": 1, "glide": 1, "nucleus": 1, "coda": 0.5, "tone": 1}


def test_score_segments_with_incomplete_syllables():
    """No onset, a foreign symbol before the tone, a tone without a vowel, a glide alone."""
    text = "<ngang> a | ʤ <sac> i -j | k <nang> k | w <nga> e".replace("|", " | ").split()
    ids = [0, *(IDS[" " if t == "|" else t] for t in text), 0]
    durs = np.full(len(ids), 3)
    wav = np.ones(durs.sum() * R.HOP)
    rows = R.score_segments(Listener(*_token_labels(ids), durs), wav, ids, durs)
    assert [(r["syllable"], r["role"], r["pred"]) for r in rows] == [
        (0, "nucleus", "a"), (0, "tone", "ngang"),
        (1, "nucleus", "i"), (1, "coda", "-j"), (1, "tone", "sac"),
        (2, "glide", "w"), (2, "nucleus", "e"), (2, "tone", "nga"),
    ]
    pause, one = [0, 16, 0], np.ones(3, int)
    assert R.score_segments(Listener(*_token_labels(pause), one), np.ones(900), pause, one) == []


def test_score_segments_accepts_missing_segments():
    """An aligner gives tone tokens no time, and in cut-off audio not even the last sounds."""
    durs = np.array([3, 2, 2, 0, 5, 4, 0, 3, 0, 4, *[0] * 9])
    listener = Listener(*_token_labels(WORDS), durs)
    rows = R.score_segments(listener, np.ones(durs.sum() * R.HOP), WORDS, durs)
    assert all(np.isfinite(r["post"]).all() for r in rows)
    wrong = [(r["role"], r["target"], r["pred"]) for r in rows if r["pred"] != r["target"]]
    assert wrong == [("coda", "-k", "ɔ")]


@pytest.mark.parametrize("role", ["loss", "judge"])
def test_score_clips_batches_without_changing_the_result(role):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = R.PhoneRecognizer(role).eval()
    sizes, forward = [], model.forward
    model.forward = lambda wav: sizes.append(tuple(wav.shape)) or forward(wav)
    clips = []
    for extra in (0, 9, 3, 1, 6):  # different lengths, not sorted
        durs = rng.integers(1, 4 + extra, len(WORDS))
        durs[-1] += 45  # beyond the reach of the models: a batch is silent after the shorter clips
        clips.append((rng.normal(size=durs.sum() * R.HOP).astype(np.float32) * 0.05, WORDS, durs))
    single = [R.score_segments(model, *c) for c in clips]
    longest = max(int(c[2].sum()) for c in clips)
    sizes.clear()
    batched = list(R.score_clips(model, iter(clips), max_frames=2 * longest, ahead=4))
    assert len(sizes) < len(clips) and all(b * n <= 2 * longest * R.HOP for b, n in sizes)
    for a, b in zip(single, batched, strict=True):
        assert [r["token"] for r in a] == [r["token"] for r in b]
        for x, y in zip(a, b, strict=True):
            np.testing.assert_allclose(x["post"], y["post"], atol=1e-4)


def test_guessing_only_counts_what_is_inaudible(monkeypatch):
    monkeypatch.setattr(R, "flatten_pitch", np.zeros_like)  # nothing is left of the tones
    durs = np.array([4, 3, 3, 1, 9, 5, 1, 4, 1, 9, 4, 1, 2, 1, 3, 2, 3, 2, 2])
    wav = np.random.default_rng(0).choice([-1.0, 1.0], durs.sum() * R.HOP).astype(np.float32)
    clip = wav, np.array(WORDS), durs
    listener = Listener(*_token_labels(WORDS), durs)
    assert R.accuracy(R.score_segments(listener, *clip))["coda"] == 1.0
    assert R.guessing(listener, [clip]) == {"onset": 0.0, "coda": 0.0, "tone": 0.0}
    listener.forward = lambda x: Listener.forward(listener, torch.ones_like(x))  # a guesser
    assert R.guessing(listener, [clip]) == {"onset": 1.0, "coda": 1.0, "tone": 1.0}


# -- training ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    """Six short clips of noise and tones in the pack format."""
    root = tmp_path_factory.mktemp("pack")
    rng = np.random.default_rng(0)
    short = np.isin(WORDS, [IDS[t] for t in (*TONE_TOKENS, "ˈ")])
    clips, durs, audio = [], [], []
    for i in range(6):
        d = np.where(short, 1, rng.integers(2, 6, len(WORDS)))
        n = int(d.sum())
        wav = np.sin(np.arange(n * R.HOP) * (0.03 + 0.01 * i)) * 4000
        clips.append(
            {"id": f"vf_x-s{i:04d}", "split": "val" if i == 5 else "train", "n_tok": len(WORDS),
             "tok_off": i * len(WORDS), "frame_off": int(sum(map(sum, durs))), "n_frames": n}
        )
        durs.append(d)
        audio.append((wav + rng.normal(size=n * R.HOP) * 500).astype(np.int16))
    np.save(root / "tokens.npy", np.tile(WORDS, 6).astype(np.int16))
    np.save(root / "durs.npy", np.concatenate(durs).astype(np.int16))
    np.save(root / "audio.npy", np.concatenate(audio))
    (root / "clips.jsonl").write_text("\n".join(map(json.dumps, clips)) + "\n", encoding="utf-8")
    return root


def test_the_two_models_never_share_a_sentence(pack):
    loss, judge = R.Pack(pack, "loss"), R.Pack(pack, "judge")
    assert len(loss.off) + len(judge.off) == 5 and not set(loss.off) & set(judge.off)
    assert [c["id"] for c in loss.val] == [c["id"] for c in judge.val] == ["vf_x-s0005"]
    assert {c["frame_off"] for c in loss.clips[:5] if R.half_of(c["id"]) == "loss"} == set(loss.off)
    assert R.half_of("vf_x-tatoeba_7") == R.half_of("vm_y-tatoeba_7")  # by sentence, not by voice


def test_tone_offsets_are_log_frequencies(pack):
    offsets = R.Pack(pack, "loss").tone_offsets  # the clips only have huyền and nặng
    assert set(offsets.topk(2).indices.tolist()) == {1, 5} and offsets[1] == offsets[5] > 0
    torch.testing.assert_close(offsets.exp().mean(), torch.tensor(1.0))


def test_augment_gives_all_versions_of_a_clip_the_same_recording():
    torch.manual_seed(0)
    a, b = torch.randn(2, 3, 3000) * 0.05
    same = R.augment(torch.cat([a, a]), copies=2)
    torch.testing.assert_close(same[:3], same[3:])
    other = R.augment(torch.cat([a, a]))
    assert (other[:3] - other[3:]).abs().max() > 0.01
    assert R.augment(torch.cat([a, b]), copies=2).shape == (6, 3000)


def test_crops_match_audio_and_labels(pack):
    data = R.Pack(pack, "loss")
    wav, frames = data.crops(np.random.default_rng(0), 4, 24)
    assert wav.shape == (4, 24 * R.HOP) and frames.shape == (2, 4, 24)
    windows = np.lib.stride_tricks.sliding_window_view(data.audio, 24 * R.HOP)[:: R.HOP]
    for x, y in zip(wav, frames.swapaxes(0, 1)):
        at = int(np.flatnonzero((windows == x).all(1))[0])
        np.testing.assert_array_equal(y, data.frames[:, at : at + 24])


def test_crops_can_be_longer_than_a_clip(pack):
    """ "Dạ." is shorter than a crop: the rest is silent and has no labels."""
    data = R.Pack(pack, "judge")
    wav, frames = data.crops(np.random.default_rng(0), 3, 200)
    for x, (seg, tone) in zip(wav, frames.swapaxes(0, 1)):
        n = int(np.flatnonzero(seg != IGN)[-1]) + 1
        assert n in data.n and x[: n * R.HOP].any()
        assert not x[n * R.HOP :].any() and (tone[n:] == IGN).all()


def test_training_can_be_split_and_the_model_loads_frozen(pack, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(R, "flatten_pitch", lambda wav: wav)  # needs pyworld
    out, state = tmp_path / "loss.pt", tmp_path / "loss.pt.state"
    args = ["--pack", str(pack), "--role", "loss", "--out", str(out), "--steps", "2"]
    args += ["--batch-size", "2", "--crop-frames", "24", "--device", "cpu"]
    assert R.main([*args, "--max-minutes", "1e-9"]) == 0
    assert state.exists() and not out.exists()
    assert R.main(args) == 0
    assert "from step 1" in capsys.readouterr().out and not state.exists()
    model = R.load_recognizer(out, "cpu")
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    assert set(torch.load(out, weights_only=True)["guesses"]) == {"onset", "coda", "tone"}
    data = R.Pack(pack, "loss")
    rows = R.score_segments(model, *data.clip(data.val[0]))
    assert {r["role"] for r in rows} == {"onset", "glide", "nucleus", "coda", "tone"}
