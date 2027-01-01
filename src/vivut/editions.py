"""The editions of ViVút, and where their models are.

light    is inside of the package
pro      15 MB, fetched once from Hugging Face when somebody first asks for it, and kept in the cache of the user

pro.json is the only place with the address of these files, their sizes and their SHA-256; scripts/pack_pro.py writes
it. A computer without a network gets them as a folder: ViVut(model=FOLDER).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import sys
import threading
import time
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

from .engine.files import MODEL

NAMES = {"light": "ViVút", "pro": "ViVút Pro"}  # for people
TRIES, PATIENCE = 3, 30.0  # how often a file is asked for, and for how many seconds nothing may come
_lock = threading.Lock()


@lru_cache(maxsize=1)
def pro_files() -> dict[str, Any]:
    """pro.json: "address" and "files", their names with "bytes" and "sha256"."""
    return json.loads(Path(__file__).with_name("pro.json").read_text(encoding="utf-8"))


def edition_of(folder: str | Path) -> str:
    """Which edition the model in a folder is."""
    return "pro" if (Path(folder) / "reader.json").exists() else "light"


def find_model(edition: str | None = None, folder: str | Path | None = None) -> tuple[str, Path]:
    """The edition that is meant and the folder of its model, which may have to be fetched for this."""
    if edition is not None and edition not in NAMES:
        raise ValueError(f"Unknown edition {edition!r}. Available: {', '.join(NAMES)}")
    if folder is not None:
        found = edition_of(folder)
        if edition not in (None, found):
            if not Path(folder).is_dir():
                raise FileNotFoundError(f"There is no folder {folder}.")
            raise ValueError(f"The model in {folder} belongs to the edition {found!r}, not to {edition!r}.")
        return found, Path(folder)
    return ("pro", fetch()) if edition == "pro" else ("light", MODEL)


def cache_folder() -> Path:
    """Where models are kept: VIVUT_CACHE, or the place that the system has for files that can be fetched again."""
    if chosen := os.environ.get("VIVUT_CACHE"):
        return Path(chosen)
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "vivut"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "vivut"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "vivut"


def _place() -> Path:
    """The folder in the cache for just these files: another version gets another one."""
    text = json.dumps(pro_files()["files"], sort_keys=True)
    return cache_folder() / f"pro-{hashlib.sha256(text.encode()).hexdigest()[:12]}"


def _missing(folder: Path) -> list[str]:
    """The files that are not there, or are others: a disk can lose what was right once. All of them take some 20 ms."""
    def there(name: str, size: int, sha256: str) -> bool:
        try:
            return (folder / name).stat().st_size == size and hashlib.sha256((folder / name).read_bytes()).hexdigest() == sha256
        except OSError:
            return False

    return [name for name, about in pro_files()["files"].items() if not there(name, about["bytes"], about["sha256"])]


def fetch(folder: str | Path | None = None, tell: Callable[[str], None] | None = None) -> Path:
    """The folder with the files of ViVút Pro. Those that are missing are fetched and checked. ``tell`` gets a line
    before that; without it the line goes to the log, since nobody likes a program that is silent for some seconds."""
    folder = Path(folder) if folder else _place()
    with _lock:
        if not (missing := _missing(folder)):
            return folder
        about, files = pro_files()["address"], pro_files()["files"]
        if mirror := os.environ.get("HF_ENDPOINT"):  # what the programs of Hugging Face take, too
            about = about.replace("https://huggingface.co", mirror.rstrip("/"))
        size = sum(files[name]["bytes"] for name in missing)
        line = f"Fetching the model of {NAMES['pro']}, {size / 1e6:.1f} MB, from {about.split('/')[2]}. This is done only once."
        (tell or logging.getLogger("vivut").warning)(line)
        from http.client import HTTPException  # who uses the light edition need not wait for it

        try:
            for name in missing:
                _get(f"{about}{name}", folder / name, files[name]["bytes"], files[name]["sha256"])
        except (OSError, HTTPException) as e:  # also all errors of urllib
            reason = getattr(e, "reason", None) or e
            raise ConnectionError(
                f"The model of {NAMES['pro']} could not be fetched to {folder}: {reason}. On a computer with a network, "
                "vivut download pro --to FOLDER puts the files into a folder; give that one to ViVut(model=FOLDER) or to --model."
            ) from e
    return folder


def _get(address: str, target: Path, size: int, sha256: str) -> None:
    """One file. It gets its name when all of it is there and right, so several programs can do this at the same time."""
    from http.client import HTTPException
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    from ._version import __version__

    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(f"{target.name}.{secrets.token_hex(6)}.part")  # not the process id: containers that share a folder have the same
    try:
        for left in range(TRIES - 1, -1, -1):
            digest, length = hashlib.sha256(), 0
            try:
                with urlopen(Request(address, headers={"User-Agent": f"vivut/{__version__}"}), timeout=PATIENCE) as answer, open(part, "wb") as out:
                    while length <= size and (block := answer.read(1 << 16)):
                        digest.update(block)
                        length += len(block)
                        out.write(block)
                if length != size or digest.hexdigest() != sha256:
                    raise OSError(f"{address} is not the file that belongs to this version of ViVút")
                break
            except (OSError, HTTPException) as e:  # the second one if the answer breaks off, or is none of HTTP
                if not left or isinstance(e, HTTPError) and e.code < 500:
                    raise
                time.sleep(TRIES - left)
        try:
            part.replace(target)
        except PermissionError:  # another program has just put it there, and has it open
            if not target.exists():
                raise
    finally:
        part.unlink(missing_ok=True)
