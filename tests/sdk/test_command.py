"""The command vivut."""
from __future__ import annotations

import io
import os
import subprocess
import sys
import threading
import wave

import numpy as np
import pytest

from vivut import __version__, cli, player


def vivut(*args, input=None, **env):
    """The real command in a process of its own."""
    return subprocess.run([sys.executable, "-m", "vivut", *args], input=input, capture_output=True, timeout=120,
                          env={**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0", **env})


def seconds(data):
    with wave.open(io.BytesIO(data)) as f:
        return f.getnframes() / f.getframerate()


@pytest.fixture()
def run(monkeypatch, capsys):
    """The command in this process: (exit code, what it printed, its messages)."""
    played = []
    monkeypatch.setattr(player, "play", lambda chunks, rate: played.append(np.concatenate(list(chunks))))
    monkeypatch.setattr(player, "can_stream", lambda: False)

    def run_command(*args):
        try:
            code = cli.main(list(args))
        except SystemExit as e:
            code = e.code
        return (code, *capsys.readouterr())

    run_command.played = played
    return run_command


def test_speak(run, tts, tmp_path):
    assert run("Xin", "chào!") == (0, "", "")
    np.testing.assert_allclose(run.played[0], tts.speak("Xin chào!").samples, atol=0.02)
    out = tmp_path / "chào.wav"
    code, printed, told = run("Xin chào!", "-o", str(out), "--voice", "Đức Trí", "-s", "0.8", "-p", "2", "--phrasing", "auto", "--breaths")
    assert (code, printed) == (0, "") and told == f"{out}: {seconds(out.read_bytes()):.1f} s\n"
    assert len(run.played) == 1


def test_mistakes_are_told_in_one_line(run, tmp_path):
    for args, told in [
        (("Chào", "--voice", "nobody"), "vivut: Unknown voice 'nobody'. Available: mai-anh, duc-tri, kim-thanh, adam\n"),
        (("Chào", "-s", "9"), "vivut: speed must be a number from 0.5 to 2, not 9.0.\n"),
        (("Chào", "-o", str(tmp_path / "a.doc")), "vivut: Unknown audio format '.doc'. Available: wav, mp3, flac, ogg, opus, pcm\n"),
        (("Chào", "--model", str(tmp_path)), f"vivut: {tmp_path} is not a usable model directory: no voices/index.json\n"),
    ]:
        assert run(*args) == (1, "", told)
    assert run("Chào", "-s", "fast")[0] == 2 and not run.played


def test_help_and_version(run):
    code, printed, _ = run("--help")
    assert code == 0 and 'some-language-model | vivut -' in printed and "vivut serve" in printed
    assert run()[:2] == (2, printed)
    assert run("--version")[1] == f"vivut {__version__}\n"
    for command in ("voices", "normalize"):
        assert f"usage: vivut {command}" in run(command, "--help")[1]


def test_voices_and_normalize(run):
    printed = run("voices")[1].splitlines()
    assert printed[1].split() == ["duc-tri", "Đức", "Trí", "male", "north"]
    assert run("normalize", "Phòng", "3")[1] == "phòng ba.\n"


def test_the_server_gets_its_own_arguments(run, monkeypatch):
    from types import SimpleNamespace

    asked = []
    monkeypatch.setitem(sys.modules, "vivut.server", SimpleNamespace(main=lambda argv: asked.append(argv)))
    assert run("serve", "--port", "1", "--help")[0] == 0 and asked == [["--port", "1", "--help"]]


def test_a_text_is_spoken_while_it_comes(tmp_path):
    """The first sound is there before the last word."""
    command = subprocess.Popen([sys.executable, "-m", "vivut", "-", "-o", "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    command.stdin.write("Chào bạn, mình nghe đây, bạn cần gì thế? ".encode())
    command.stdin.flush()
    late = threading.Timer(60, command.kill)  # so that a mistake is no endless wait
    late.start()
    first = command.stdout.read(20_000)
    assert first[:4] == b"RIFF" and any(first[44:])
    command.stdin.write("Vâng ạ.".encode())
    command.stdin.close()
    rest = command.stdout.read()
    assert command.wait(20) == 0 and len(rest) > 24_000
    late.cancel()


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_letters_arrive_and_leave_as_they_are(encoding, tmp_path):
    """Whatever Windows has in mind for files and pipes."""
    done = vivut("normalize", "-", input="Phòng 3\nGiá 5kg".encode(encoding))
    assert (done.returncode, done.stdout.decode().splitlines(), done.stderr) == (0, ["phòng ba.", "giá năm ki lô gam."], b"")
    done = vivut("voices")
    assert "Đức Trí" in done.stdout.decode("utf-8")


def test_a_text_can_simply_be_piped_in(tmp_path):
    done = vivut("-o", str(tmp_path / "a.wav"), input="Xin chào!".encode())
    assert done.returncode == 0 and 0.3 < seconds((tmp_path / "a.wav").read_bytes()) < 2
    done = vivut("-o", str(tmp_path / "b.wav"), input=b"")
    assert (done.returncode, done.stderr.decode().strip()) == (1, "vivut: There is nothing to read in the text.")
    assert not (tmp_path / "b.wav").exists()


def test_output_into_a_file_has_a_length(tmp_path):
    with open(tmp_path / "a.wav", "wb") as f:
        subprocess.run([sys.executable, "-m", "vivut", "Xin chào!", "-o", "-"], stdout=f, check=True, timeout=60)
    assert 0.3 < seconds((tmp_path / "a.wav").read_bytes()) < 2


@pytest.mark.parametrize(("text", "lost"), [
    (b"Ch?o b?n", True), (b"Gi? 5kg ? ?? N?ng", True), (b"N?ng qu?", True), ("Thật không? Ừ. Có ? hay không".encode(), False), (b"OK? Yes. Xong? 5kg.", False),
])
def test_letters_that_windows_powershell_has_lost(monkeypatch, capsys, text, lost):
    monkeypatch.setattr(sys, "stdin", type("In", (), {"buffer": io.BytesIO(text)})())
    assert "".join(cli._standard_input(windows=True)) == text.decode()
    assert ("$OutputEncoding" in capsys.readouterr().err) is lost


def test_a_player_that_fails_is_no_success(monkeypatch, capsys):
    def failing(chunks, rate):
        raise RuntimeError("aplay cannot play sound on this computer.")

    monkeypatch.setattr(player, "play", failing)
    assert cli.main(["Chào"]) == 1 and capsys.readouterr().err == "vivut: aplay cannot play sound on this computer.\n"


def test_pyinstaller_finds_its_hook():
    from pathlib import Path

    from vivut._pyinstaller import hook_dirs

    assert all((Path(folder) / "hook-vivut.py").is_file() for folder in hook_dirs())


def test_ctrl_c_while_it_waits_for_more_text(tmp_path):
    """Not a crash: nobody may hold the lock of the standard input when Python closes it."""
    code = f"""
import _thread, sys, threading
from vivut.cli import main
threading.Timer(3, _thread.interrupt_main).start()
sys.exit(main(["-", "-o", {str(tmp_path / 'a.wav')!r}]))
"""
    command = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    late = threading.Timer(60, command.kill)
    late.start()
    command.stdin.write("Xin chào các bạn, mình chờ thêm chữ đây. ".encode())
    command.stdin.flush()
    assert (command.wait(), command.stderr.read(), list(tmp_path.iterdir())) == (130, b"", [])
    late.cancel()
    command.stdin.close()


def test_a_file_that_cannot_be_written_is_told_before_the_work(run, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ViVut", lambda *_, **__: pytest.fail("too late"))
    assert run("Chào", "-o", str(tmp_path)) == (1, "", f"vivut: {tmp_path} is a folder. Give the name of a file in it.\n")
    assert "invalid number value: 'x'" in run("Chào", "--phrasing", "x")[2]
