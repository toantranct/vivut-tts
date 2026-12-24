"""The check for wrong sounds and tones, with audio that spells out what a voice "says"."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from torch import nn

from vivut.text.textnorm_vi import tokenize_ipa
from data.vi import check_phones as C
from training.vi import recognizer as R

IDS = {**R._ID, " ": 16, ".": 4}
FRAMES = 4  # per token


class Decoder(nn.Module):
    """A perfect recognizer: every frame of the fake audio holds its two classes."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))

    def forward(self, wav):
        code = (wav[:, 150 :: R.HOP] * 32768).round().long()
        seg, tone = code // 10, code % 10
        return tuple(8.0 * nn.functional.one_hot(x, n).float()
                     for x, n in ((seg, R.N_SEG), (tone.clamp(max=R.N_TONES - 1), R.N_TONES)))


def _codes(ipa: str) -> tuple[np.ndarray, np.ndarray]:
    ids = np.array([0, *(IDS[t] for t in tokenize_ipa(ipa)), 0])
    seg, tone = (np.where(y < 0, 0, y) for y in R._labels(ids))
    return ids, np.repeat(np.repeat(10 * seg + tone, FRAMES), R.HOP).astype(np.int16)


def _pack(root, clips: list[tuple[str, str, str, str]], split: str = "train"):
    """Clips are (id, voice, text of the label, what the voice says)."""
    rows, tokens, audio, tok_off, frame_off = [], [], [], 0, 0
    for i, voice, label, said in clips:
        ids, _ = _codes(label)
        pcm = _codes(said)[1]
        n = len(ids) * FRAMES
        rows.append({"id": f"{voice}-{i}", "voice": voice, "spk_id": 0, "split": split, "text": i,
                     "ipa": label, "tok_off": tok_off, "n_tok": len(ids), "frame_off": frame_off,
                     "n_frames": n})
        tokens.append(ids)
        audio.append(pcm)
        tok_off, frame_off = tok_off + len(ids), frame_off + n
    np.save(root / "tokens.npy", np.concatenate(tokens).astype(np.int16))
    np.save(root / "durs.npy", np.full(tok_off, FRAMES, dtype=np.int16))
    np.save(root / "audio.npy", np.concatenate(audio))
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    (root / "clips.jsonl").write_text(text, encoding="utf-8")


@pytest.fixture
def check(tmp_path, monkeypatch):
    judged = []

    def load(path, device):
        model = Decoder()
        model.role = path.stem
        return model

    def score(model, clips):
        for rows in R.score_clips(model, clips):
            judged.append(model.role)
            yield rows

    monkeypatch.setattr(C, "load_recognizer", load)
    monkeypatch.setattr(C, "score_clips", score)

    voices = [{"name": "north", "region": "Bắc"}, {"name": "south", "region": "Nam"}]
    (tmp_path / "voices.json").write_text(json.dumps(voices), encoding="utf-8")

    def run() -> dict[str, str]:
        judged.clear()
        assert C.main(["--pack", str(tmp_path), "--recognizers", "x", "--device", "cpu",
                       "--voices", str(tmp_path / "voices.json")]) == 0
        lines = (tmp_path / "clips.jsonl").read_text(encoding="utf-8").splitlines()
        return {r["id"]: r["split"] for r in map(json.loads, lines)}

    run.root, run.judged = tmp_path, judged
    return run


def test_wrong_sounds_are_found_but_not_accents_and_habits(check, monkeypatch):
    monkeypatch.setattr(C, "SHARE", dict.fromkeys(C.ROLES, 1.0))
    good = "bˈaːɜŋ hˈɔ4 lˈaː2n."
    # This voice has another vowel in "làn" in every second clip: a habit, not a slip.
    clips = [(f"s{i:02d}", "north", good, good if i % 2 else "bˈaːɜŋ hˈɔ4 lˈa2n.")
             for i in range(40)]
    clips += [("tone", "north", good, "bˈaːɜŋ hˈɔ2 lˈaː2n."),
              ("coda", "north", good, "bˈaːɜn hˈɔ4 lˈaː2n."),
              ("onset", "north", good, "bˈaːɜŋ hˈɔ4 nˈaː2n.")]
    # The southern voice says ngã for hỏi and -n for -ŋ in one clip, and a sắc in another.
    clips += [(f"t{i:02d}", "south", good, good) for i in range(39)]
    clips += [("accent", "south", good, "bˈaːɜn hˈɔ5 lˈaː2n."),
              ("once", "south", good, "bˈaːɜŋ hˈɔɜ lˈaː2n.")]
    _pack(check.root, clips)

    split = check()
    assert {i for i, s in split.items() if s == "rejected"} == {
        "north-tone", "north-coda", "north-onset", "south-once"}
    assert len(split) == len(clips) == len(check.judged)  # nothing is removed, all are judged once
    text = (check.root / "check_phones.txt").read_text(encoding="utf-8")
    assert "4 of 84 training clips rejected" in text
    assert "north-tone  tone hoi heard as huyen" in text and "[h <hoi> ɔ]: tone" in text
    assert check() == split  # starts from the kept list, not from its own result


def test_a_syllable_that_was_not_said_is_always_found(check, monkeypatch):
    monkeypatch.setattr(C, "SHARE", dict.fromkeys(C.ROLES, 0.0))
    good, swallowed = "bˈaː mˈyəj mˈoɜt̪.", "bˈaː bˈaːn mˈoɜt̪."
    _pack(check.root, [("ok", "north", good, good), ("31", "north", good, swallowed),
                       ("tone", "north", good, "bˈaː mˈyə2j mˈoɜt̪.")])
    assert check() == {"north-ok": "train", "north-31": "rejected", "north-tone": "train"}
    assert "syllable m heard as nothing" in (check.root / "check_phones.txt").read_text("utf-8")


def test_clips_of_other_splits_are_listed_but_not_changed(check, monkeypatch):
    monkeypatch.setattr(C, "SHARE", dict.fromkeys(C.ROLES, 1.0))
    clips = [(f"s{i:02d}", "north", "hˈɔ4.", "hˈɔ4.") for i in range(20)]
    _pack(check.root, [*clips, ("bad", "north", "hˈɔ4.", "hˈɔ2.")], split="test")
    assert set(check().values()) == {"test"}
    assert "  test  north-bad  tone hoi" in (check.root / "check_phones.txt").read_text("utf-8")


def test_only_the_clearest_share_is_taken_and_less_of_rare_sentences(monkeypatch):
    monkeypatch.setattr(C, "SHARE", dict.fromkeys(C.ROLES, 0.005))
    said = C.Counter({("north", "tone", "hoi"): 1000})
    other = [{"id": f"north-{'cove' if m % 2 else 'wiki'}_{m}", "voice": "north", "role": "tone",
              "target": "hoi", "heard": "nga", "margin": m} for m in range(1, 11)]
    found = C.select(said, other, {"north": "Bắc"})
    assert [w["margin"] for w in found] == [10, 8, 6]  # 9 and 7 are not among the clearest 0.1%


def test_each_recognizer_judges_what_it_was_not_trained_on(check, monkeypatch):
    ipa = "bˈaːɜŋ hˈɔ4."
    _pack(check.root, [(f"s{i:02d}", "north", ipa, ipa) for i in range(30)])
    seen = {}
    old = C.hear

    def hear(model, root, clips, region):
        seen[model.role] = {c["frame_off"] for c in clips}
        return old(model, root, clips, region)

    monkeypatch.setattr(C, "hear", hear)
    check()
    trained_on = {role: set(R.Pack(check.root, role).off.tolist()) for role in seen}
    assert not seen["loss"] & trained_on["loss"] and not seen["judge"] & trained_on["judge"]
    assert not seen["loss"] & seen["judge"] and len(seen["loss"] | seen["judge"]) == 30
    assert check.judged == ["loss"] * len(seen["loss"]) + ["judge"] * len(seen["judge"])
