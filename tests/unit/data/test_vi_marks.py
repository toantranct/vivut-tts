"""The list of wrongly spoken syllables: loss_b.pt, the rule, the files, the step of the runner."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

pytest.importorskip("sea_g2p")
pytest.importorskip("rapidfuzz")

from vivut.text.textnorm_vi import tokenize_ipa
from data.vi import check_phones as C
from data.vi import mark_syllables as M
from data.vi.synthesize_vieneu import read_jsonl, write_jsonl
from training.vi import recognizer as R

ROOT = Path(__file__).resolve().parents[3]
IDS = {**R._ID, " ": 16, ".": 4}
FRAMES = 4  # per token
GOOD = "bˈaː lˈaː2n."  # "ba làn."
FALLING = "bˈaː2 lˈaː2n."  # another tone in the first syllable
SHORT = "bˈaː lˈa2n."  # another vowel in the second one


class Decoder(nn.Module):
    """A recognizer that hears exactly what the fake audio holds in every frame, or always ``deaf``."""

    def __init__(self, deaf: bool = False):
        super().__init__()
        self.w, self.deaf = nn.Parameter(torch.zeros(1)), deaf

    def forward(self, wav):
        code = (wav[:, 150 :: R.HOP] * 32768).round().long()
        seg, tone = code // 10, (code % 10).clamp(max=R.N_TONES - 1)
        if self.deaf:
            tone = (tone + 1) % R.N_TONES
        return tuple(8.0 * nn.functional.one_hot(x, n).float() for x, n in ((seg, R.N_SEG), (tone, R.N_TONES)))


def _codes(ipa: str) -> tuple[np.ndarray, np.ndarray]:
    ids = np.array([0, *(IDS[t] for t in tokenize_ipa(ipa)), 0])
    seg, tone = (np.where(y < 0, 0, y) for y in R._labels(ids))
    return ids, np.repeat(np.repeat(10 * seg + tone, FRAMES), R.HOP).astype(np.int16)


def _pack(root: Path, clips: list[tuple[str, str, str, str]], noise: int = 0) -> list[dict]:
    """Clips are (id, split, text of the label, what the voice says)."""
    root.mkdir(exist_ok=True)
    rows, tokens, audio = [], [], []
    rng = np.random.default_rng(0)
    for i, split, label, said in clips:
        ids, pcm = _codes(label)[0], _codes(said)[1]
        n = len(ids) * FRAMES
        rows.append({"id": i, "voice": i.split("-")[0], "split": split, "ipa": label, "text": i,
                     "tok_off": sum(map(len, tokens)), "n_tok": len(ids),
                     "frame_off": sum(map(len, audio)) // R.HOP, "n_frames": n})
        tokens.append(ids)
        audio.append(pcm + rng.integers(-noise, noise + 1, len(pcm)).astype(np.int16))
    np.save(root / "tokens.npy", np.concatenate(tokens).astype(np.int16))
    np.save(root / "durs.npy", np.full(sum(map(len, tokens)), FRAMES, dtype=np.int16))
    np.save(root / "audio.npy", np.concatenate(audio))
    write_jsonl(root / "clips.jsonl", rows)
    return rows


def _names(half: str, n: int, voice: str = "north") -> list[str]:
    """Ids of clips in the half of the sentences that this recognizer was trained on."""
    return [i for k in range(1000) if R.half_of(i := f"{voice}-s_{k:04d}") == half][:n]


# -- loss_b.pt


@pytest.fixture(scope="module")
def loss(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("recognizer") / "loss.pt"
    torch.manual_seed(0)
    torch.save({"role": "loss", "state_dict": R.PhoneRecognizer("loss").state_dict()}, path)
    return path


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(M, "BATCH", 3)
    monkeypatch.setattr(M, "CROP", 24)


def test_new_upper_layers_learn_only_from_sentences_that_loss_pt_does_not_know(tmp_path, loss, small):
    unknown, known = _names("judge", 4), _names("loss", 3)
    clips = [(i, "train", GOOD, GOOD) for i in unknown[:3]]
    a = [*clips, *((i, "train", GOOD, GOOD) for i in known), (unknown[3], "rejected", GOOD, GOOD)]
    b = [*clips, *((i, "train", GOOD, SHORT) for i in known), (unknown[3], "rejected", GOOD, SHORT)]
    _pack(tmp_path / "a", a, noise=400)
    _pack(tmp_path / "b", b, noise=400)
    one, two = (M.train_upper(tmp_path / x, loss, steps=2).state_dict() for x in "ab")
    old = torch.load(loss, weights_only=True)["state_dict"]
    assert all(torch.equal(one[k], two[k]) for k in one)  # the other clips have no influence
    fresh = {k for k in old if ".blocks." in k or ".head." in k}
    assert fresh and all(torch.equal(one[k], old[k]) == (k not in fresh) for k in old)


def test_upper_layers_score_like_the_recognizer_when_nothing_stands_behind_the_clip(tmp_path, loss):
    rows = _pack(tmp_path / "p", [(i, "train", GOOD, GOOD) for i in _names("loss", 3)], noise=400)
    rows.reverse()  # clips of the same length: the order decides, and must not matter
    model = R.load_recognizer(loss)
    for c, got in M.score_upper(model, tmp_path / "p", rows):
        [want] = R.score_clips(model, C.read_clips(tmp_path / "p", [c]))
        assert [(r["token"], r["role"]) for r in got] == [(r["token"], r["role"]) for r in want]
        for x, y in zip(got, want):
            np.testing.assert_allclose(x["post"], y["post"], atol=2e-3)  # half precision in between


# -- the rule


def _syllable(margin: dict, heard: dict | None = None, **more) -> dict:
    return {"margin": margin, "heard": heard or margin, "missed": False, "missing": False, **more}


def test_a_word_that_phowhisper_missed_too_needs_no_large_margin():
    limit = {"onset": 4.0, "nucleus": 3.0, "tone": 3.0}
    s = _syllable({"onset": 3.9, "nucleus": 3.1, "tone": -1.0})
    assert M.wrong_roles(s, limit) == ["nucleus"]
    assert M.wrong_roles({**s, "missed": True}, limit) == ["onset", "nucleus"]
    assert M.wrong_roles({**s, "missing": True}, limit) == ["onset", "nucleus", "tone"]


def test_a_first_syllable_stays_marked_unless_only_the_judge_heard_it():
    limit = {"onset": 4.0, "tone": 3.0}
    clear = _syllable({"onset": -5.0, "tone": -2.0})
    assert M.wrong_roles(clear, limit, ["tone"]) == []
    assert M.wrong_roles({**clear, "missed": True}, limit, ["tone"]) == ["tone"]
    assert M.wrong_roles(_syllable({"onset": -5.0, "tone": 0.1}), limit, ["onset"]) == ["tone"]
    assert M.wrong_roles(_syllable({"onset": -5.0, "tone": 0.1}), limit) == []
    # loss.pt doubts a label that it has learned, loss_b.pt does not
    assert M.wrong_roles(_syllable({"onset": -5.0, "tone": -1.0}, {"onset": -5.0, "tone": -1.5}),
                         limit, ["onset"]) == ["tone"]


def test_both_halves_get_the_same_share():
    rng = np.random.default_rng(0)
    new = [_syllable({"tone": m}) for m in rng.normal(0, 2, 4000)]
    known = [_syllable({"tone": m}) for m in rng.normal(-3, 1, 4000)]
    limit = M.same_share(new, known)
    share = [np.mean([s["margin"]["tone"] > t for s in half])
             for half, t in ((new, M.MARGIN["tone"]), (known, limit["tone"]))]
    assert share[0] == pytest.approx(share[1], abs=1e-3) and limit["tone"] < M.MARGIN["tone"]


def test_a_rejected_clip_returns_only_if_all_its_faults_are_marked():
    marked = [{"id": i, "tokens": (1, 3), "missing": i == "gone"} for i in ("good", "half", "gone", "kept")]
    faults = [{"id": "good", "role": "tone", "token": 3}, {"id": "half", "role": "tone", "token": 1},
              {"id": "half", "role": "coda", "token": 8}, {"id": "gone", "role": "tone", "token": 2},
              {"id": "other", "role": "syllable", "token": 1}]
    assert M.returning(marked, faults, {"good", "half", "gone", "other", "unexplained"}) == ["good"]


# -- the files


@pytest.fixture
def first_round(tmp_path, monkeypatch):
    """A pack, transcripts, and recognizers of which judge.pt hears a wrong tone everywhere."""
    halves = {half: _names(half, 14) for half in ("loss", "judge")}
    clips = []
    for names in halves.values():
        clips += [(i, "train", GOOD, GOOD) for i in names[3:]]
        clips += [(names[0], "train", GOOD, SHORT), (names[1], "rejected", GOOD, FALLING),
                  (names[2], "rejected", GOOD, GOOD)]
    _pack(tmp_path / "pack", clips)
    write_jsonl(tmp_path / "qc.jsonl", [{"id": i, "hyp": "ba làn"} for i, *_ in clips])
    (tmp_path / "voices.json").write_text('[{"name": "north", "region": "Bắc"}]', encoding="utf-8")
    ears = tmp_path / "ears"
    ears.mkdir()
    for name in ("loss", "judge"):
        (ears / f"{name}.pt").write_bytes(b"")
    calls = []

    def train(root, path):
        calls.append(path.name)
        return Decoder()

    monkeypatch.setattr(R, "load_recognizer", lambda path, device="cpu": Decoder(deaf=path.stem == "judge"))
    monkeypatch.setattr(M, "train_upper", train)
    monkeypatch.setattr(M, "score_upper", lambda model, root, clips: zip(
        clips, R.score_clips(model, C.read_clips(root, clips))))
    monkeypatch.setattr(C, "SHARE", dict.fromkeys(C.ROLES, 1.0))
    monkeypatch.setattr(C, "USUAL", 1.0)

    def run(step: str) -> list[str]:
        assert M.main([step, "--pack", str(tmp_path / "pack"), "--recognizers", str(ears),
                       "--transcripts", str(tmp_path / "qc.jsonl"), "--out", str(tmp_path / "out"),
                       "--voices", str(tmp_path / "voices.json")]) == 0
        return calls

    run.root, run.halves = tmp_path, halves
    return run


def test_the_files_are_made_without_the_opinion_of_the_judge(first_round):
    first_round("first")
    opening = read_jsonl(first_round.root / "pack/first_syllables.jsonl")
    # judge.pt heard every first syllable of the half that loss.pt knows as wrong
    assert {r["id"] for r in opening} == set(first_round.halves["loss"]) - set(first_round.halves["loss"][1:3])
    assert first_round("marks") == ["loss.pt"]
    rows = read_jsonl(first_round.root / "out/wrong_syllables.jsonl")
    want = {(first_round.halves[h][k], w) for h in ("loss", "judge") for k, w in ((0, "nucleus"), (1, "tone"))}
    assert {(r["id"], *r["wrong"]) for r in rows} == want and len(rows) == 4
    assert {(r["first_frame"], r["end_frame"]) for r in rows if r["wrong"] == ["nucleus"]} == {(20, 36)}
    # Clips that only the judge rejected have nothing in the list, so they stay out.
    back = [r["id"] for r in read_jsonl(first_round.root / "out/clips_to_return.jsonl")]
    assert back == [first_round.halves["judge"][1]]


def test_nothing_is_done_twice(first_round, capsys):
    write_jsonl(first_round.root / "pack/first_syllables.jsonl", [])
    first_round("marks")
    files = [p for d in ("out", "ears") for p in sorted((first_round.root / d).iterdir())]
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in files}
    assert {p.name for p in files} >= {"loss_b.pt", "wrong_syllables.jsonl", "clips_to_return.jsonl"}
    assert first_round("marks") == ["loss.pt"] and "nothing to do" in capsys.readouterr().out
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in files} == before
    # A lost list is made again, the recognizer is not trained again.
    (first_round.root / "out/wrong_syllables.jsonl").unlink()
    assert first_round("marks") == ["loss.pt"]
    assert {p: p.read_bytes() for p in files} == {p: b for p, (b, _) in before.items()}


def test_a_missing_input_is_an_error(first_round):
    with pytest.raises(SystemExit, match="first_syllables"):
        first_round("marks")


# -- the runner


@pytest.fixture
def runner():
    spec = importlib.util.spec_from_file_location("run_round2", ROOT / "scripts" / "run_round2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_runner_marks_first_and_later_steps_use_what_it_made(runner, tmp_path, monkeypatch):
    first, work = tmp_path / "first", tmp_path / "work"
    for name in ("audio/aligner.pt", "recognizer/loss.pt", "vocab.json", "pack/meta.json"):
        (first / name).parent.mkdir(parents=True, exist_ok=True)
        (first / name).write_text("{}", encoding="utf-8")
    made = [first / "recognizer/loss_b.pt", work / "wrong_syllables.jsonl", work / "clips_to_return.jsonl"]
    ran = {}

    def run_step(name, commands, where):
        ran[name] = commands
        if name == "marks":
            [p.write_text("", encoding="utf-8") for p in made]
        return 0

    monkeypatch.setattr(runner, "run_step", run_step)
    assert runner.main(["--first", str(first), "--work", str(work)]) == 0
    assert next(iter(ran)) == "marks"
    assert str(made[0]) in ran["takes"][0] and {str(made[1]), str(made[2])} <= set(ran["pack"][0])
    [command] = ran["marks"]
    assert command[command.index("--out") + 1] == str(work)
    assert command[command.index("--recognizers") + 1] == str(first / "recognizer")
