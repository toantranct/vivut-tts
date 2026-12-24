"""Vietnamese speech with a small random model: streaming, speed and long sentences."""
from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vivut.text.split import LOOKAHEAD_TOKENS  # noqa: E402
from vivut.text.textnorm_vi import TONE_IDS, VI_TOKEN_IDS  # noqa: E402
from vivut.engine.base import EXACT_STREAM, EXACT_WHOLE  # noqa: E402
from vivut.engine.style import Style  # noqa: E402
from training.torch_backend import TorchBackend  # noqa: E402
from training.models import ViVutPredictor, ViVutVocoder  # noqa: E402

TONE = VI_TOKEN_IDS["<sac>"]


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    torch.manual_seed(0)
    small = {"enc_dim": 32, "enc_heads": 2, "dec_dim": 32, "dec_heads": 2, "film_hidden": 4}
    pred = ViVutPredictor({"num_speakers": 2, "voice_dim": 160, **small})
    voc = ViVutVocoder({"dim": 16, "mid_dim": 16, "head_mid": 8, "film_hidden": 4})
    with torch.no_grad():
        pred.dur_head[2].weight *= 8  # durations that depend on the context
        pred.mcep_std.fill_(0.2)  # keep the random speech from clipping
        pred.mcep_mean[0] = -3.0
    path = tmp_path_factory.mktemp("model")
    torch.save(
        {
            "pred_state_dict": pred.state_dict(),
            "vocoder_state_dict": voc.state_dict(),
            "predictor_config": pred.config(),
            "vocoder_config": voc.config(),
            "voices": ["vf_a", "vm_b"],
            "lang": "vi",
        },
        path / "model.pt",
    )
    vocab = {" ": 16, ",": 3, ".": 4, **VI_TOKEN_IDS}
    (path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    return path


@pytest.fixture()
def backend(model):
    return TorchBackend(str(model / "model.pt"), vocab_path=model / "vocab.json")


def _run(backend, ids, schedule, speed=1.0, **kwargs):
    voice = backend._voice_input(backend._load_voice("vf_a", {}), speed)
    return list(backend._run_ids(ids, voice, schedule, **kwargs))


def _set_mean_duration(backend, frames):
    with torch.no_grad():
        backend.predictor.dur_head[2].bias.fill_(float(np.log(frames)))


def _ids(n, seed=0):
    return [0, *np.random.default_rng(seed).integers(1, 178, n).tolist(), 0]


@pytest.mark.parametrize("speed", [0.8, 1.0, 1.25])
@pytest.mark.parametrize("frames", [1e-6, 3.0])  # 1e-6: every token lasts the minimum of one frame
def test_streaming_equals_synthesis(backend, frames, speed):
    _set_mean_duration(backend, frames)
    ids = _ids(150)
    whole = np.concatenate(_run(backend, ids, EXACT_WHOLE, speed))
    stream = np.concatenate(_run(backend, ids, EXACT_STREAM, speed))
    assert len(stream) == len(whole)
    # The phase is a sum over half a minute: how it is rounded depends on the processor. A real mistake is far larger.
    assert np.abs(stream - whole).max() < 0.03 and np.std(stream - whole) < 1e-2 * np.std(whole)
    # The test can fail: with a short look-ahead the audio is another one.
    short = np.concatenate(_run(backend, ids, (8, 16, 2), speed))
    assert len(short) != len(whole) or np.abs(short - whole).max() > 0.05


def test_the_look_ahead_is_long_enough_and_not_longer(backend):
    _set_mean_duration(backend, 1e-6)  # the worst case: 17 frames are 17 tokens
    voice = backend._voice_input(backend._load_voice("vf_a", {}), 1.0)
    states = backend._init_states()

    def first_chunk(lookahead, seed=0):
        return backend._step(_ids(60, seed)[: 8 + lookahead], 8, voice, states)[0]

    np.testing.assert_allclose(first_chunk(LOOKAHEAD_TOKENS), first_chunk(50), atol=1e-7)
    # How much the last tokens matter to random weights depends on the tokens: some have to feel them.
    assert max(np.abs(first_chunk(16, seed) - first_chunk(50, seed)).max() for seed in range(6)) > 1e-6


def test_speed_scales_everything_but_the_tone_tokens(backend):
    _set_mean_duration(backend, 8.0)
    ids = _ids(20)
    ids[5] = ids[12] = TONE

    def frames(speed):  # one token per step, so the audio of a step is its duration
        steps = _run(backend, ids, (1, 0, LOOKAHEAD_TOKENS), speed)
        return np.array([len(audio) // 300 for audio in steps])

    tone = np.array([i in TONE_IDS for i in ids])
    normal, slow, fast = frames(1.0), frames(0.5), frames(2.0)
    np.testing.assert_array_equal(normal[tone], slow[tone])
    np.testing.assert_array_equal(normal[tone], fast[tone])
    np.testing.assert_allclose(slow[~tone].sum() / normal[~tone].sum(), 2.0, rtol=0.05)
    np.testing.assert_allclose(fast[~tone].sum() / normal[~tone].sum(), 0.5, rtol=0.1)


def test_a_cut_sentence_goes_on_without_a_click(backend):
    """The second part starts with the vocoder states of the first, not with silence."""
    _set_mean_duration(backend, 3.0)
    ids, sound = _ids(100), {}
    left = np.concatenate(_run(backend, ids[:80], EXACT_WHOLE, start=0, stop=50, sound=sound))
    phase = float(sound["phase_state"])
    right = np.concatenate(_run(backend, [0, *ids[20:]], EXACT_WHOLE, start=31, sound=sound))
    fresh = np.concatenate(_run(backend, [0, *ids[20:]], EXACT_WHOLE, start=31))
    assert phase != 0.0 and len(right) == len(fresh)
    assert np.abs(right[:300] - fresh[:300]).max() > 1e-3  # the start depends on what came before
    whole = np.concatenate(_run(backend, ids, EXACT_WHOLE))
    np.testing.assert_allclose(whole[: len(left)], left, atol=5e-3)  # the right context was enough


def test_text_to_speech(backend):
    pytest.importorskip("sea_g2p")
    _set_mean_duration(backend, 3.0)
    text = "Hôm nay trời đẹp quá trời. Chúng ta cùng nhau đi chơi nhé!"
    with pytest.warns(UserWarning, match="no token"):  # the test vocabulary has no consonants
        whole = backend.synthesize(text, "vm_b")
    stream = np.concatenate(list(backend.stream(text, "vm_b")))
    np.testing.assert_allclose(stream, whole, atol=5e-3)
    assert (whole == 0).sum() >= 0.35 * 24000  # the pause between the sentences
    assert len(backend.synthesize(text, "vm_b", speed=0.7)) > 1.2 * len(whole)


@pytest.mark.filterwarnings("ignore:The model has no token")
def test_a_style_uses_the_files_next_to_the_model(backend, model):
    pytest.importorskip("sea_g2p")
    _set_mean_duration(backend, 3.0)
    (model / "voices").mkdir(exist_ok=True)
    vector = backend._load_voice("vf_a", {})
    for name, value in (("vf_a", vector), ("vf_a-vui", vector + 1)):
        value.astype(np.float32).tofile(model / "voices" / f"{name}.bin")
    first, second = "Hôm nay trời đẹp quá trời.", "Chúng ta cùng nhau đi chơi nhé!"
    whole = backend.synthesize(f"{first} [vui] {second}", "vf_a")
    happy = backend.synthesize(second, "vf_a", style=Style(mood="vui"))
    np.testing.assert_allclose(whole[: len(whole) - len(happy) - 8400], backend.synthesize(first, "vf_a"), atol=5e-3)
    np.testing.assert_allclose(whole[-len(happy) :], happy, atol=5e-3)
    neutral = backend.synthesize(second, "vf_a")
    assert len(neutral) != len(happy) or np.abs(neutral - happy).max() > 1e-3
    stream = np.concatenate(list(backend.stream(second, "vf_a", style=Style(mood="vui"))))
    np.testing.assert_allclose(stream, happy, atol=5e-3)


@pytest.mark.filterwarnings("ignore:The model has no token")
def test_a_mood_has_a_colour(backend, model, tmp_path):
    pytest.importorskip("sea_g2p")
    _set_mean_duration(backend, 3.0)
    vector = backend._load_voice("vf_a", {}).astype(np.float32)
    for name in ("vf_a", "vf_a-vui", "vf_a-moc"):  # all the same, so that only the colour differs
        vector.tofile(tmp_path / f"{name}.bin")
    text, bright, moc = "Hôm nay trời đẹp quá trời.", [-0.2, 0.1, 0.1, 0.0, 0.1, 0.0], [0.1, 0.0, 0.0, 0.0, 0.0, 0.0]

    def speak(strength, colours, how=backend.synthesize):
        index = {name: {"colour": c} for name, c in colours.items()}
        (tmp_path / "index.json").write_text(json.dumps(index), encoding="utf-8")
        audio = how(text, "vf_a", voice_path=tmp_path / "vf_a.bin", style=Style(mood="vui", strength=strength))
        return audio if isinstance(audio, np.ndarray) else np.concatenate(list(audio))

    both = {"vf_a-vui": bright, "vf_a-moc": moc}
    neutral = backend.synthesize(text, "vf_a")
    happy = speak(1.0, both)
    assert len(happy) == len(neutral) and np.abs(happy - neutral).max() > 0.01
    np.testing.assert_allclose(speak(1.0, both, backend.stream), happy, atol=5e-3)
    np.testing.assert_allclose(speak(1.0, {}), neutral, atol=5e-3)
    # Half of the strength is half of the difference to the reference.
    half = {"vf_a-vui": [(b - m) / 2 for b, m in zip(bright, moc)]}
    np.testing.assert_allclose(speak(0.5, both), speak(1.0, half), atol=1e-4)
