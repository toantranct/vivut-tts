"""Where the model of ViVút Pro comes from: fetched once and checked, or given as a folder. No test asks Hugging Face."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from vivut import ViVut, cli, editions
from vivut.engine.files import MODEL
from vivut.voices import PRO


class Shelf:
    """A web server with the files of a folder, that can be made to fail."""

    def __init__(self, folder: Path):
        self.folder, self.asked, self.answer = folder, [], lambda name, data: (200, data)
        shelf = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                name = self.path.lstrip("/").removeprefix("models/")
                shelf.asked.append(name)
                status, data = shelf.answer(name, (shelf.folder / name).read_bytes() if (shelf.folder / name).is_file() else b"")
                self.send_response(status)
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.address = f"http://127.0.0.1:{self.server.server_port}/models/"


@pytest.fixture()
def shelf(tiny_pro, monkeypatch, tmp_path):
    shelf = Shelf(tiny_pro)
    files = {f.relative_to(tiny_pro).as_posix(): {"bytes": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
             for f in sorted(tiny_pro.rglob("*")) if f.is_file()}
    monkeypatch.setattr(editions, "pro_files", lambda: {"address": shelf.address, "files": files})
    monkeypatch.setattr(editions.time, "sleep", lambda seconds: None)
    monkeypatch.setenv("VIVUT_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    shelf.files = files
    yield shelf
    shelf.server.shutdown()
    shelf.server.server_close()


def test_the_model_is_fetched_once(shelf, caplog, tmp_path):
    with caplog.at_level(logging.INFO, "vivut"):
        tts = ViVut(edition="pro")
    assert sorted(shelf.asked) == sorted(shelf.files) and tts.edition == "pro" and tts.speak("Chào bạn", seed=1).duration > 0.1
    (said,) = [r.getMessage() for r in caplog.records]
    assert re.fullmatch(r"Fetching the model of ViVút Pro, \d\.\d MB, from 127\.0\.0\.1:\d+\. This is done only once\.", said)
    (folder,) = (tmp_path / "cache").iterdir()
    assert {f.relative_to(folder).as_posix() for f in folder.rglob("*") if f.is_file()} == set(shelf.files)
    shelf.asked.clear()
    ViVut("tien-dat", edition="pro")
    assert not shelf.asked
    right = (folder / "mouth.onnx").read_bytes()
    for wrong in (b"half", bytes(len(right))):  # somebody has damaged it, or the disk has lost what was in it
        (folder / "mouth.onnx").write_bytes(wrong)
        ViVut(edition="pro")
        assert shelf.asked == ["mouth.onnx"] and (folder / "mouth.onnx").read_bytes() == right
        shelf.asked.clear()


@pytest.mark.parametrize(("broken", "times", "told"), [
    (lambda name, data: (200, data[:-1] + b"?") if name == "mouth.onnx" else (200, data), 3, "mouth.onnx is not the file that belongs to this version of ViVút"),
    (lambda name, data: (200, data[:100]) if name == "mouth.onnx" else (200, data), 3, "mouth.onnx is not the file"),
    (lambda name, data: (200, data * 3) if name == "mouth.onnx" else (200, data), 3, "mouth.onnx is not the file"),
    (lambda name, data: (404, b"") if name == "mouth.onnx" else (200, data), 1, "Not Found"),
    (lambda name, data: (503, b"") if name == "mouth.onnx" else (200, data), 3, "Service Unavailable"),
], ids=["another", "shorter", "longer", "missing", "busy"])
def test_only_the_right_files_are_taken(shelf, broken, times, told, tmp_path):
    shelf.answer = broken
    with pytest.raises(ConnectionError, match=re.escape(told)) as e:
        ViVut(edition="pro")
    assert "vivut download pro --to FOLDER" in str(e.value) and "ViVut(model=FOLDER)" in str(e.value)
    assert shelf.asked.count("mouth.onnx") == times
    left = [f.name for f in (tmp_path / "cache").rglob("*") if f.is_file()]
    assert "mouth.onnx" not in left and not any(name.endswith(".part") for name in left)
    shelf.answer = lambda name, data: (200, data)  # it goes on where it has stopped
    shelf.asked.clear()
    ViVut(edition="pro")
    assert "mouth.onnx" in shelf.asked and not set(shelf.asked) & set(left)


def test_a_server_that_is_busy_for_a_moment(shelf):
    shelf.answer = lambda name, data: (503, b"") if shelf.asked.count(name) < 2 else (200, data)
    assert ViVut(edition="pro").edition == "pro"


def test_answers_that_are_no_answers(shelf, monkeypatch):
    """A proxy that talks nonsense, or an answer that breaks off: for Python that is no OSError."""
    import urllib.request
    from http.client import BadStatusLine, IncompleteRead
    real, trouble = urllib.request.urlopen, [BadStatusLine("garbage"), IncompleteRead(b"half")]

    def urlopen(*args, **options):
        if trouble:
            raise trouble.pop()
        return real(*args, **options)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    assert ViVut(edition="pro").edition == "pro" and not trouble
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_, **__: (_ for _ in ()).throw(BadStatusLine("garbage")))
    with pytest.raises(ConnectionError, match="could not be fetched.*garbage"):
        editions.fetch(editions.cache_folder() / "another")


def test_without_a_network(shelf, tiny_pro, monkeypatch):
    monkeypatch.setattr(editions, "pro_files", lambda: {"address": "http://127.0.0.1:9/", "files": shelf.files})
    with pytest.raises(ConnectionError, match="could not be fetched"):
        ViVut(edition="pro")
    assert ViVut(edition="pro", model=tiny_pro).edition == ViVut(model=str(tiny_pro)).edition == "pro"


def test_many_at_the_same_time(shelf):
    made = []
    threads = [threading.Thread(target=lambda: made.append(ViVut(edition="pro").speak("Chào", seed=1).samples.tobytes())) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(made) == 6 and len(set(made)) == 1 and sorted(shelf.asked) == sorted(shelf.files)


def test_a_mirror_of_hugging_face(shelf, monkeypatch):
    monkeypatch.setattr(editions, "pro_files", lambda: {"address": "https://huggingface.co/", "files": shelf.files})
    monkeypatch.setenv("HF_ENDPOINT", shelf.address)
    assert editions.fetch().is_dir() and shelf.asked


def test_a_mistake_in_the_voice_is_told_before_anything_is_fetched(shelf):
    with pytest.raises(ValueError, match=r"Unknown voice 'mai-anh'. Available: bao-trang, tien-dat, kim-oanh, gia-huy. That one belongs to the light edition: ViVut\(\)."):
        ViVut("mai-anh", edition="pro")
    assert not shelf.asked


def test_which_edition_is_meant(tiny_pro, tmp_path, monkeypatch):
    monkeypatch.setattr(editions, "fetch", lambda: pytest.fail("nobody has asked for it"))
    assert ViVut().edition == ViVut(edition="light").edition == ViVut(model=MODEL).edition == "light"
    for wrong, told in (({"edition": "max"}, "Unknown edition 'max'. Available: light, pro"),
                        ({"edition": "light", "model": tiny_pro}, "belongs to the edition 'pro', not to 'light'"),
                        ({"edition": "pro", "model": MODEL}, "belongs to the edition 'light', not to 'pro'")):
        with pytest.raises(ValueError, match=told):
            ViVut(**wrong)
    with pytest.raises(FileNotFoundError, match="There is no folder"):
        ViVut(edition="pro", model=tmp_path / "nowhere")


def test_places_for_the_cache(monkeypatch, tmp_path):
    monkeypatch.delenv("VIVUT_CACHE", raising=False)
    monkeypatch.setattr(editions.Path, "home", lambda: tmp_path)
    for system, variable, expected in (("win32", "LOCALAPPDATA", "local"), ("linux", "XDG_CACHE_HOME", "local"), ("darwin", "ANY", None)):
        monkeypatch.setattr(editions.sys, "platform", system)
        monkeypatch.setenv(variable, str(tmp_path / "local"))
        assert editions.cache_folder() == (tmp_path / "local" / "vivut" if expected else tmp_path / "Library" / "Caches" / "vivut")
        monkeypatch.delenv(variable)
    monkeypatch.setattr(editions.sys, "platform", "linux")
    assert editions.cache_folder() == tmp_path / ".cache" / "vivut"
    monkeypatch.setenv("VIVUT_CACHE", str(tmp_path / "own"))
    assert editions.cache_folder() == tmp_path / "own"


def test_the_list_of_files_is_complete():
    """pro.json, as scripts/pack_pro.py has written it: everything that ViVút Pro needs, and an address that nobody can listen to."""
    about = json.loads(Path(editions.__file__).with_name("pro.json").read_text(encoding="utf-8"))
    assert re.fullmatch(r"https://huggingface\.co/[\w-]+/[\w.-]+/resolve/[\w.-]+/", about["address"])
    needed = {"reader_encoder.onnx", "reader_step.onnx", "mouth.onnx", "reader.json", "mouth.json", "vocab.json", "moods.json", "voices/sounds.npz",
              *(f"voices/{v}.bin" for v in PRO)}
    assert set(about["files"]) == needed
    assert all(re.fullmatch("[0-9a-f]{64}", f["sha256"]) and f["bytes"] > 100 for f in about["files"].values())
    assert 5e6 < sum(f["bytes"] for f in about["files"].values()) < 30e6


# The command


def test_download(shelf, capsys, tmp_path):
    assert cli.main(["download", "pro", "--to", str(tmp_path / "usb")]) == 0
    out = capsys.readouterr()
    assert out.out == f"{tmp_path / 'usb'}\n" and out.err.startswith("Fetching the model of ViVút Pro")
    assert cli.main(["Chào bạn", "--model", str(tmp_path / "usb"), "-o", str(tmp_path / "a.wav"), "--seed", "3"]) == 0 and (tmp_path / "a.wav").exists()
    assert cli.main(["download"]) == 0 and "pro-" in capsys.readouterr().out
    shelf.answer = lambda name, data: (404, b"")
    shutil.rmtree(tmp_path / "cache")
    assert cli.main(["Chào", "--edition", "pro"]) == 1 and "could not be fetched" in capsys.readouterr().err


def test_voices_are_known_without_fetching(shelf, capsys, tiny_pro):
    assert cli.main(["voices", "--edition", "pro"]) == 0
    *lines, moods = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines] == ["bao-trang", "tien-dat", "kim-oanh", "gia-huy"] and not shelf.asked
    assert moods == "moods (experimental): vui, an-can, buon, ngac-nhien, gap, buc"
    assert lines[0].split() == ["bao-trang", "Bảo", "Trang", "female", "north"] and lines[3].split()[-1] == "south"
    assert cli.main(["voices", "--model", str(tiny_pro)]) == 0 and len(capsys.readouterr().out.splitlines()) == 3
    assert cli.main(["voices"]) == 0 and capsys.readouterr().out.splitlines()[-1] == "ViVút Pro has others: vivut voices --edition pro"
