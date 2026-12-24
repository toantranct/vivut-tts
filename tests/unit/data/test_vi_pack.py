from __future__ import annotations

import itertools
import json

import numpy as np
import pytest

pytest.importorskip("numba")
torch = pytest.importorskip("torch")
sf = pytest.importorskip("soundfile")

from vivut.text.textnorm_vi import TONE_IDS, VI_TOKEN_IDS, build_vi_vocab
from data.features import estimate_f0_autocorr, extract_80hz_features, n_frames_80hz
from data.vi import align as A

IPA = "ɲˈyŋ, t̪ˈoj ɗˌaː5 mˈa6t̪ kwˈaː."
SYMBOLS = " ;:,.!?—…aebfhijklmnopstuvwxzŋɲɔəɛɣʧɡɹˈ"
VOCAB = build_vi_vocab({t: i for i, t in enumerate(SYMBOLS, start=101)})


def _tokens(ipa: str = IPA) -> list[str]:
    return A.model_tokens(ipa, VOCAB)


# -- units and durations ---------------------------------------------------------------------
def test_units_leave_out_tones_and_merge_silence():
    tokens = _tokens()
    units = A.plan_units(tokens)
    covered = [i for first, last, _ in units for i in range(first, last + 1)]
    assert covered == list(range(len(tokens)))
    sounds = A.unit_sounds(tokens, units)
    assert sounds[0] == A.BOS and sounds[-1] == A.EOS and sounds.count(A.SIL) == 4
    assert not A.MUTE & set(sounds)
    assert [tokens[i] for i in range(units[-1][0], units[-1][1] + 1)] == [".", A.EOS]


@pytest.mark.parametrize("extra", [0, 1, 7])
def test_token_durations_keep_the_contract(extra):
    tokens = _tokens()
    units = A.plan_units(tokens)
    frames = [n + extra for n in A.least_frames(units, 10_000)]
    durs = A.token_durations(tokens, units, frames)
    assert durs.sum() == sum(frames) and durs.min() >= 1
    assert all(d == 1 for t, d in zip(tokens, durs) if t in A.MUTE)
    if extra:
        assert durs[-1] == 2  # EOS is constant, the full stop takes the rest


def test_boundaries_are_repaired_to_the_least_number_of_frames():
    out = A.enforce_least(np.array([5, 1, 9, 0, 1]), [1, 3, 2, 2, 3])
    assert out.sum() == 16 and (out >= [1, 3, 2, 2, 3]).all()
    keep = np.array([4, 4, 4])
    assert (A.enforce_least(keep, [1, 1, 1]) == keep).all()


def test_minimum_durations_are_relaxed_for_short_clips():
    units = A.plan_units(_tokens())
    full, bare = A.least_frames(units, 10_000), A.least_frames(units, len(_tokens()))
    assert sum(bare) == len(_tokens()) < sum(full)


# -- search ----------------------------------------------------------------------------------
def _paths(gap, need, n_t):
    """All legal state sequences of a small problem: [(unit, state)] * n_t."""

    def grow(path):
        if len(path) == n_t:
            if path[-1][0] == len(gap) - 1 and path[-1][1] >= need[-1] - 1:
                yield path
            return
        i, s = path[-1]
        nxt = [(i, k) for k in range(s, 3) if not (k == s == 0 and gap[i])]
        if need[i] == 3 and s == 0:
            nxt = [n for n in nxt if n != (i, 2)]
        if s >= need[i] - 1 and i + 1 < len(gap):
            nxt.append((i + 1, 0))
        for n in nxt:
            yield from grow([*path, n])

    return list(grow([(0, 0)]))


def test_search_matches_brute_force():
    gap, need, n_t = [False, True, False], [2, 1, 3], 8
    e = np.random.default_rng(0).normal(size=(1, n_t, 3, 3)).astype(np.float32)
    paths = _paths(gap, need, n_t)
    score = np.array([sum(e[0, t, i, s] for t, (i, s) in enumerate(p)) for p in paths])
    args = np.array([gap]), np.array([need]), np.array([3]), np.array([n_t])

    durs = np.zeros((1, 3), dtype=np.int64)
    A._viterbi(e, *args, durs)
    best = paths[int(score.argmax())]
    assert durs[0].tolist() == [sum(i == k for i, _ in best) for k in range(3)]

    gamma = np.zeros_like(e)
    A._posteriors(e, *args, gamma)
    weight = np.exp(score - np.logaddexp.reduce(score))
    want = np.zeros_like(e)
    for p, w in zip(paths, weight):
        for t, (i, s) in enumerate(p):
            want[0, t, i, s] += w
    np.testing.assert_allclose(gamma, want, atol=1e-5)


def test_segment_search_matches_brute_force():
    """The second search, with duration scores and a gap that may be long only inside a pause."""
    rng = np.random.default_rng(0)
    n_t, need = 9, np.array([1, 2, 1, 2, 1])
    gap = np.array([False, False, True, False, False])
    for _ in range(10):
        first, rest = rng.normal(size=(2, 1, n_t, 5)).astype(np.float32)
        prior = rng.normal(size=(1, 5, A.LONGEST + 1)).astype(np.float32)
        pause = rng.random((1, n_t, 5)) < 0.6
        best = (-np.inf, None)
        for d in itertools.product(range(1, 6), repeat=5):
            if sum(d) != n_t or any(x < n for x, n in zip(d, need)):
                continue
            at = np.concatenate([[0], np.cumsum(d)])
            if not pause[0, at[2] + 1 : at[3], 2].all():
                continue
            score = sum(
                first[0, at[i], i] + rest[0, at[i] + 1 : at[i + 1], i].sum() for i in range(5)
            )
            best = max(best, (score + prior[0, 1, d[1]] + prior[0, 3, d[3]], d))
        durs = np.zeros((1, 5), dtype=np.int64)
        A._segment_viterbi(first, rest, prior, pause, gap[None], need[None], np.array([5]),
                           np.array([n_t]), durs)
        assert tuple(durs[0]) == best[1]


def _synthetic_clip(rng, tokens):
    """Every sound is noise with its own spectrum; returns the audio and the frames per unit."""
    units = A.plan_units(tokens)
    parts, frames = [], []
    for sound in A.unit_sounds(tokens, units):
        n = {A.BOS: 6, A.EOS: 12, A.SIL: 1}.get(sound) or int(rng.integers(5, 12))
        t = np.arange(n * 300) / 24000
        centre = {"m": 300, "a": 900, "s": 6000, "i": 2500, "l": 1500}.get(sound)
        x = 1e-4 * rng.standard_normal(len(t))
        if centre and sound != "s":
            partials = 150 * np.round(np.linspace(0.8, 1.2, 5) * centre / 150)
            x += sum(0.05 * np.sin(2 * np.pi * f * t + p)
                     for f, p in zip(partials, rng.uniform(0, 6, 5)))
        elif centre:
            x += 0.1 * rng.standard_normal(len(t)) * np.sin(2 * np.pi * centre * t)
        parts.append(x)
        frames.append(n)
    return np.concatenate(parts).astype(np.float32), frames


def _write_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_aligner_finds_known_boundaries_and_redoes_only_changed_clips(tmp_path, capsys):
    rng = np.random.default_rng(1)
    words = ["ma", "sa", "li", "si", "la", "mi"]
    rows, truth = [], {}

    def add(clip_id, attempt=0):
        ipa = " ".join(rng.choice(words, 3)) + "."
        wav, truth[clip_id] = _synthetic_clip(rng, _tokens(ipa))
        sf.write(tmp_path / f"{clip_id}.wav", wav, 24000, subtype="PCM_16")
        return {"id": clip_id, "voice": "vf_x", "ipa": ipa, "audio_path": f"{clip_id}.wav",
                "duration_s": len(wav) / 24000, "attempt": attempt}

    def off_by():
        out = []
        for r in A.read_jsonl(tmp_path / "durations.jsonl"):
            units = A.plan_units(_tokens(r["ipa"]))
            got = [sum(r["durs"][a : b + 1]) for a, b, _ in units]
            assert sum(got) == sum(truth[r["id"]]) and min(r["durs"]) >= 1
            out.append(np.cumsum(got)[:-1] - np.cumsum(truth[r["id"]])[:-1])
        return np.abs(np.concatenate(out))

    rows = [add(f"c{k}") for k in range(24)]
    # Clips that cannot be aligned are left out: no file, no phonemes, too short, failed QC.
    (tmp_path / "text.wav").write_text("not audio")
    sf.write(tmp_path / "short.wav", np.zeros(900, dtype=np.float32), 24000)
    bad = [{**rows[0], "id": name, "ipa": ipa, "audio_path": path} for name, ipa, path in (
        ("a", "ma.", "none.wav"), ("b", "ma.", "text.wav"), ("c", "@.", "c0.wav"),
        ("d", "ma.", "short.wav"), ("e", "ma.", "c0.wav"))]
    _write_rows(tmp_path / "metadata.jsonl", rows + bad)
    verdicts = [{"id": r["id"], "ok": r["id"] != "e"} for r in rows[9:] + bad]
    _write_rows(tmp_path / "qc.jsonl", verdicts)
    (tmp_path / "vocab.json").write_text(json.dumps(VOCAB), encoding="utf-8")
    command = ["--meta", str(tmp_path / "metadata.jsonl"), "--vocab", str(tmp_path / "vocab.json"),
               "--steps", "80", "--threads", "2"]
    A.main(command)
    first = capsys.readouterr().out
    assert "24 clips aligned" in first and "'rejected by QC': 1" in first and "hmm step 0" in first
    off = off_by()
    assert np.mean(off <= 1) > 0.95, np.bincount(off)

    # One clip was read again, one was given up, and half a line is left of an interrupted run.
    rows = [add("c0", attempt=1), *rows[2:]]
    _write_rows(tmp_path / "metadata.jsonl", rows)
    with (tmp_path / "durations.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"id": "c5", "du')
    A.main(command)
    second = capsys.readouterr().out
    assert "1 of 23 clips to align" in second and "23 clips aligned" in second
    assert "hmm step" not in second
    assert np.mean(off_by() <= 1) > 0.95


# -- pauses and punctuation ------------------------------------------------------------------
def test_stops_next_to_a_pause_get_a_normal_closure():
    sounds = [A.BOS, "a", "-t", A.SIL, "k", "a", A.EOS]
    #          0-3    4-9  10-11 12-31  32-33 34-39 40-47: silent from 11 to 32, the burst is 33
    frames = np.array([4, 6, 2, 20, 2, 6, 8])
    quiet = np.zeros(48, dtype=bool)
    quiet[11:33] = quiet[40:] = True
    out = A.settle_pauses(sounds, frames, quiet)
    assert out.sum() == frames.sum()
    assert out[2] == 1 + A.CLOSURE and out[4] == A.CLOSURE + 1
    assert out[3] == 20 - 3 - 3


def test_edit_gaps():
    assert A.edit_gaps("a, b — c d.", {0: "", 1: "", 2: ","}) == "a b c, d."
    assert A.edit_gaps("a, b — c d.", {}) == "a, b — c d."


def test_punctuation_follows_the_pauses():
    ipa = "ma, ma ma, ma."
    tokens = _tokens(ipa)
    units = A.plan_units(tokens)
    #        BOS  m  a  ,  m  a  _   m  a  ,   m  a  .EOS
    frames = [4, 4, 5, 1, 4, 5, 15, 4, 5, 10, 4, 5, 9]
    quiet = np.repeat([s in (A.BOS, A.SIL, A.EOS) for s in A.unit_sounds(tokens, units)], frames)
    clip = dict(ipa=ipa, tokens=tokens, units=units, sounds=A.unit_sounds(tokens, units),
                frames=np.array(frames), quiet=quiet)
    count = A.follow_audio(clip, VOCAB)
    assert clip["ipa"] == "ma ma, ma, ma."
    assert count == dict(marks=2, skipped=1, added=1, stray=0)
    durs = A.token_durations(clip["tokens"], clip["units"], clip["frames"])
    assert durs.sum() == sum(frames) and len(durs) == len(clip["tokens"])


def test_pause_inside_a_word_is_flagged():
    tokens = _tokens("ma.")
    units = A.plan_units(tokens)
    frames = np.array([4, 4, 20, 9])
    quiet = np.zeros(frames.sum(), dtype=bool)
    quiet[10:24] = True
    clip = dict(ipa="ma.", tokens=tokens, units=units, sounds=A.unit_sounds(tokens, units),
                frames=frames, quiet=quiet)
    assert A.follow_audio(clip, VOCAB)["stray"] == 1


def test_confidence_shows_a_single_bad_syllable():
    sounds = [A.BOS, "m", "a", A.SIL, "l", "i", A.EOS]
    rng = np.random.default_rng(0)
    clips = [dict(sounds=sounds, fit=-0.2 - 0.05 * rng.random(7)) for _ in range(40)]
    clips[7]["fit"][4:6] = -3.0
    normal = A.normal_fits(clips)
    assert min(range(40), key=lambda k: A.rate_clip(clips[k], normal)) == 7


# -- F0 --------------------------------------------------------------------------------------
def _glide(f0_hz: np.ndarray) -> np.ndarray:
    """Harmonic tone with the given F0 per 80 Hz frame."""
    at = (np.arange(len(f0_hz)) + 0.5) * 300
    f = np.interp(np.arange(len(f0_hz) * 300), at, f0_hz)
    phase = 2 * np.pi * np.cumsum(f) / 24000
    return (0.05 * sum(np.cos(k * phase) / k for k in range(1, 9))).astype(np.float32)


def test_refined_f0_follows_a_falling_tone_and_rejects_silence():
    pytest.importorskip("pyworld")
    from data.vi.f0 import refine_f0

    truth = np.geomspace(260.0, 75.0, 60)
    wav = np.concatenate([_glide(truth), np.zeros(6000, dtype=np.float32)])
    coarse = np.concatenate([truth * 1.05, np.full(20, 100.0)])  # 5 % off, voiced everywhere
    f0 = refine_f0(wav, coarse)
    np.testing.assert_allclose(f0[3:57], truth[3:57], rtol=0.02)
    assert not f0[65:].any()
    assert not refine_f0(wav, np.zeros(80)).any()


def test_external_f0_uses_the_same_feature_definitions():
    wav = _glide(np.full(40, 180.0))
    n = n_frames_80hz(len(wav))
    want = extract_80hz_features(wav, n)
    f0 = np.where(want["voicing"] > 0, np.exp(want["log_f0"]), 0.0)
    got = extract_80hz_features(wav, n, f0=f0)
    for key in want:
        np.testing.assert_allclose(got[key], want[key], atol=1e-4)
    assert estimate_f0_autocorr(np.zeros((0, 1024)))[0].shape == (0,)


# -- pack ------------------------------------------------------------------------------------
def test_pack_contract(tmp_path):
    pytest.importorskip("pyworld")
    from data.vi.build_pack import build, select_clips

    rng = np.random.default_rng(0)
    tokens = _tokens()
    units = A.plan_units(tokens)
    rows, aligned, f0 = [], {}, {}
    for k in range(6):
        frames = [n + int(rng.integers(0, 4)) for n in A.least_frames(units, 10_000)]
        durs = A.token_durations(tokens, units, frames)
        n = int(durs.sum())
        wav = _glide(np.linspace(220, 160, n))[: n * 300 - 37 * k]  # not a whole number of frames
        sf.write(tmp_path / f"{k}.wav", wav, 24000, subtype="PCM_16")
        rows.append(dict(id=f"c{k}", voice="vm_b" if k == 1 else "vf_a", text="t", ipa=IPA,
                         audio_path=f"{k}.wav", split="val" if k == 0 else "train",
                         duration_s=len(wav) / 24000))
        aligned[f"c{k}"] = dict(id=f"c{k}", ipa=IPA, durs=durs.tolist(), confidence=-0.1 * k,
                                source=A.fingerprint(rows[-1]), pauses=dict(stray=k == 5))
        f0[f"c{k}"] = np.full(n, 190.0, dtype=np.float32)
    qc = {f"c{k}": {"ok": k != 4} for k in range(6)}
    clips = select_clips(rows, aligned, f0, qc, drop_worst=0.34)
    assert [c["id"] for c in clips] == ["c0", "c1", "c2"]  # QC, stray pause and the worst are gone
    again = [{**r, "attempt": 1} for r in rows]  # new audio, old alignment
    assert select_clips(again, aligned, f0, None, 0.0) == []
    short = {**f0, "c1": f0["c1"][:-1]}
    assert [c["id"] for c in select_clips(rows, aligned, short, qc, 0.0)] == ["c0", "c2", "c3"]
    clips.insert(1, {**clips[1], "id": "broken", "audio_path": "none.wav"})  # must not stop the run
    f0["broken"] = f0["c1"]

    out = tmp_path / "pack"
    for _ in range(2):  # the second build replaces the first
        build(clips, f0, VOCAB, ["vf_a", "vm_b"], tmp_path, out, workers=1)
    assert sorted(p.name for p in tmp_path.glob("pack*")) == ["pack"]
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    got = [json.loads(x) for x in (out / "clips.jsonl").read_text(encoding="utf-8").splitlines()]
    tok, dur, feats, audio = (
        np.load(out / f"{n}.npy", mmap_mode="r") for n in ("tokens", "durs", "feats", "audio")
    )
    assert [x.dtype for x in (tok, dur, feats, audio)] == [np.int16, np.int16, np.float32, np.int16]
    assert meta["n_clips"] == 3 and [c["id"] for c in got] == ["c0", "c1", "c2"]
    assert feats.shape == (meta["n_frames"], 56)
    assert len(audio) == 300 * len(feats) and len(tok) == len(dur)
    assert len(meta["mcep_mean"]) == len(meta["mcep_std"]) == 48
    used = np.concatenate([feats[c["frame_off"] : c["frame_off"] + c["n_frames"], 55] for c in got])
    np.testing.assert_allclose([used.mean(), used.std()], [0, 1], atol=1e-3)
    for c in got:
        t, d = (x[c["tok_off"] : c["tok_off"] + c["n_tok"]] for x in (tok, dur))
        assert t[0] == t[-1] == 0 and d.min() >= 1 and d.sum() == c["n_frames"]
        assert (d[np.isin(t, list(TONE_IDS))] == 1).all()
        assert VI_TOKEN_IDS["<nga>"] in t and "align_score" in c
        assert meta["voices"][c["spk_id"]] == c["voice"]
        pcm, _ = sf.read(tmp_path / f"{c['id'][1:]}.wav", dtype="int16")
        a = audio[c["frame_off"] * 300 : (c["frame_off"] + c["n_frames"]) * 300]
        assert (a[: len(pcm)] == pcm).all() and not a[len(pcm) :].any()
        x = feats[c["frame_off"] : c["frame_off"] + c["n_frames"]]
        assert x[5:-5, 54].all() and np.ptp(x[5:-5, 53]) < np.log(220 / 160) + 0.05
