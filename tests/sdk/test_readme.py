"""Every Python example of the README files runs as it stands there."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FILES = [f for f in (ROOT / "README.md", ROOT / "README.vi.md") if f.exists()]


def blocks(file, language):
    return re.findall(rf"^```{language}\n(.*?)^```$", file.read_text(encoding="utf-8"), re.M | re.S)


@pytest.mark.skipif(not FILES, reason="only the package is here")
def test_the_page_on_pypi_has_no_address_of_this_folder():
    toml = pytest.importorskip("tomllib")
    page, hook = FILES[0].read_text(encoding="utf-8"), toml.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    for change in hook["tool"]["hatch"]["metadata"]["hooks"]["fancy-pypi-readme"]["substitutions"]:
        page = re.sub(change["pattern"], change["replacement"], page)
    addresses = re.findall(r'(?:src|srcset|href)="([^"]*)"|\]\(([^)]+)\)', page)
    assert addresses and all(re.match("https?:|#|mailto:", a or b) for a, b in addresses), addresses
    pictures = [p for p in re.findall(r'(?:src|srcset)="([^"]*)"', page) if not p.startswith("https://img.shields.io/")]
    assert pictures and all(p.startswith("https://raw.githubusercontent.com/toantranct/vivut-tts/main/") for p in pictures)
    assert all((ROOT / p.split("/main/")[1]).exists() for p in pictures)


@pytest.mark.skipif(not FILES, reason="only the package is here")
@pytest.mark.parametrize("file", FILES, ids=lambda f: f.name)
def test_the_examples_run(file, tmp_path, monkeypatch, tiny_pro):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("vivut.editions.fetch", lambda: tiny_pro)  # nothing is fetched for a test
    examples = blocks(file, "python")
    for code in examples:
        exec(compile(code, file.name, "exec"), {})
    files = re.findall(r'"([\w.]+\.(?:wav|mp3))"', "".join(examples))
    assert files and all((tmp_path / name).stat().st_size > 1000 for name in files)


@pytest.mark.skipif(not FILES, reason="only the package is here")
def test_the_commands_exist():
    from vivut.cli import COMMANDS

    for file in FILES:
        for command in re.findall(r"^vivut (\w+)", file.read_text(encoding="utf-8"), re.M):
            assert command in COMMANDS
