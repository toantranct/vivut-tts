"""The public test set of text normalization: its judge, its files, and that the rules still read its development part."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

FOLDER = Path(__file__).parents[3] / "benchmarks" / "text"
if not FOLDER.exists():
    pytest.skip("the benchmarks are not part of the installed package", allow_module_level=True)
sys.path.insert(0, str(FOLDER))

from judge import accepts  # noqa: E402


def _rows(part: str) -> list[dict]:
    path = FOLDER / f"{part}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


@pytest.mark.parametrize(
    ("accept", "output", "right"),
    [
        ("giá (một triệu rưỡi|một phẩy năm triệu)", "Giá một phẩy năm triệu.", True),
        ("giá (một triệu rưỡi|một phẩy năm triệu)", "giá một năm triệu", False),
        ("hai mươi bốn nghìn", "hai mươi tư ngàn", True),
        ("file {PDF}", "file pê đê ép", True),
        ("file {PDF}", "file PDF", True),
        ("file {PDF}", "file pê ép", False),
        ("mua trên [Shopee]", "mua trên sốp pi", True),
        ("mua trên [Shopee]", "mua", False),
        ("hoà bình( quá|)", "hòa bình", True),
        ("năm ki lô gam", "năm kilôgam", True),
    ],
)
def test_the_judge(accept, output, right):
    assert accepts(accept, output) is right


@pytest.mark.parametrize("part", ["dev", "test"])
def test_the_files_agree_with_themselves(part):
    rows = _rows(part)
    assert len({row["id"] for row in rows}) == len({row["text"] for row in rows}) == len(rows)
    assert [row["id"] for row in rows if not accepts(row["accept"], row["spoken"])] == []


def test_the_development_part_is_read_right():
    from vivut import normalize

    rows = _rows("dev")
    wrong = [
        f"{row['text']} -> {normalize(row['text'])}"
        for row in rows
        if not accepts(row["accept"], normalize(row["text"]))
    ]
    assert len(wrong) <= 0.01 * len(rows), "\n".join(wrong[:10])
