"""Files, players and notebooks."""
from __future__ import annotations

import _thread
import base64
import io
import os
import re
import sys
import threading
import time
import wave
from types import SimpleNamespace as Thing

import numpy as np
import pytest
from around import run_python

from vivut import Audio, player
from vivut.audio import write_file, write_stream

RATE = 24000
TONE = Audio((0.5 * np.sin(np.arange(RATE) * 2 * np.pi * 440 / RATE)).astype(np.float32))


def read_wav(data):
    with wave.open(io.BytesIO(data)) as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (RATE, 1, 2)
        return np.frombuffer(f.readframes(f.getnframes()), "<i2")


def test_wav_and_pcm_need_nothing_else(monkeypatch):
    monkeypatch.setitem(sys.modules, "soundfile", None)
    pcm = np.frombuffer(TONE.to_bytes("pcm"), "<i2")
    np.testing.assert_allclose(pcm / 32767, TONE.samples, atol=0.51 / 32767)
    np.testing.assert_array_equal(read_wav(TONE.to_bytes()), pcm)
    np.testing.assert_array_equal(read_wav(Audio(np.array([2.0, -2.0, 0.0], np.float32)).to_bytes()), [32767, -32767, 0])
    for name in ("mp3", ".MP3", "flac", "ogg", "opus"):
        with pytest.raises(ImportError, match=r'pip install "vivut\[audio\]"'):
            TONE.to_bytes(name)


@pytest.mark.parametrize("name", ["wav", "mp3", "flac", "ogg", "opus"])
def test_files_by_their_ending(tmp_path, name):
    soundfile = pytest.importorskip("soundfile")
    path = TONE.save(tmp_path / f"tiếng.{name.upper()}")
    whole, rate = soundfile.read(path)
    seconds = write_file(tmp_path / f"chunks.{name}", iter(np.array_split(TONE.samples, 7)), RATE)
    chunks, _ = soundfile.read(tmp_path / f"chunks.{name}")
    assert rate == RATE and seconds == 1.0 and len(list(tmp_path.iterdir())) == 2
    for sound in (whole, chunks):
        assert abs(len(sound) / rate - 1) < 0.1
        middle = sound[4000:20000]
        assert np.sqrt(np.mean(middle**2)) == pytest.approx(0.5 / np.sqrt(2), rel=0.05)
    assert path.stat().st_size < 60_000


def test_what_cannot_be_written(tmp_path):
    with pytest.raises(ValueError, match="Unknown audio format '.doc'. Available: wav, mp3, flac, ogg, opus, pcm"):
        TONE.save(tmp_path / "a.doc")
    assert read_wav(TONE.save(tmp_path / "no_ending").read_bytes()).any()
    assert TONE.save(tmp_path / "a.doc", format="wav").exists()


def test_a_file_that_is_not_complete_does_not_stay(tmp_path):
    def chunks():
        yield TONE.samples
        raise ConnectionError("lost")

    (tmp_path / "a.wav").write_bytes(b"old")
    with pytest.raises(ConnectionError):
        write_file(tmp_path / "a.wav", chunks())
    assert [p.name for p in tmp_path.iterdir()] == ["a.wav"] and (tmp_path / "a.wav").read_bytes() == b"old"


def test_a_wav_without_an_end_for_pipes():
    pipe = io.BytesIO()
    write_stream(pipe, np.array_split(TONE.samples, 3), RATE)
    data = pipe.getvalue()
    assert data[:4] == b"RIFF" and data[36:44] == b"data\xdb\xff\xff\xff" and data[44:] == TONE.to_bytes("pcm")


def test_in_a_notebook_it_is_a_player():
    html = TONE._repr_html_()
    data = re.fullmatch(r'<audio controls src="data:audio/wav;base64,([^"]+)"></audio>', html)[1]
    assert base64.b64decode(data) == TONE.to_bytes("wav") and repr(TONE) == "Audio(1.00 s, 24000 Hz)"


# Playing


@pytest.fixture()
def nothing(monkeypatch):
    """A computer without any player."""
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    monkeypatch.setattr(player.shutil, "which", lambda name: None)
    monkeypatch.setattr(player.sys, "platform", "linux")


def test_sounddevice_plays_every_chunk_at_once(monkeypatch):
    played, open_, aborted = [], [], []

    class OutputStream:
        def __init__(self, samplerate, channels, dtype):
            assert (samplerate, channels, dtype) == (RATE, 1, "float32")

        def __enter__(self):
            open_.append(True)
            return self

        def __exit__(self, *error):
            open_.pop()

        def write(self, samples):
            assert open_ and samples.ndim == 2 and len(samples) <= RATE // 10  # in short steps, for Ctrl+C
            played.append(samples[:, 0])

        def abort(self):
            aborted.append(True)

    monkeypatch.setitem(sys.modules, "sounddevice", Thing(OutputStream=OutputStream, PortAudioError=OSError))
    assert player.can_stream()
    player.play((c for c in np.array_split(TONE.samples, 3)), RATE)
    TONE.play()
    np.testing.assert_array_equal(np.concatenate(played), np.tile(TONE.samples, 2))
    assert not open_ and not aborted

    def interrupted():
        yield TONE.samples
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        player.play(interrupted(), RATE)
    assert aborted and not open_


def test_no_working_loudspeaker_is_told(monkeypatch):
    class PortAudioError(Exception):
        pass

    def broken(**_):
        raise PortAudioError("Error querying device -1")

    monkeypatch.setitem(sys.modules, "sounddevice", Thing(OutputStream=broken, PortAudioError=PortAudioError))
    with pytest.raises(RuntimeError, match="no working sound output on this computer: Error querying device -1"):
        TONE.play()


def test_programs_of_the_system(nothing, monkeypatch, tmp_path):
    """One that reads its input is started before the end is there."""
    code = f"import sys; open({str(tmp_path / 'heard')!r}, 'wb').write(sys.stdin.buffer.read())"
    monkeypatch.setattr(player, "_program", lambda rate: [sys.executable, "-c", code])
    assert player.can_stream()
    player.play(iter(np.array_split(TONE.samples, 3)), RATE)
    assert (tmp_path / "heard").read_bytes() == TONE.to_bytes("pcm")


@pytest.mark.parametrize("length", [1, 200])
def test_a_program_that_fails_is_told(nothing, monkeypatch, length):
    """aplay without a sound card ends at once, and what is written then finds nobody."""
    monkeypatch.setattr(player, "_program", lambda rate: [sys.executable, "-c", "import sys; sys.exit(1)"])
    with pytest.raises(RuntimeError, match="cannot play sound on this computer"):
        player.play([TONE.samples] * length, RATE)


@pytest.mark.skipif(sys.platform != "win32", reason="only for Windows")
def test_the_output_of_windows(monkeypatch):
    """With silence, so that nobody is disturbed. It is as long as it should be, and ends at once when it is to."""
    from vivut.waveout import WaveOut

    monkeypatch.setitem(sys.modules, "sounddevice", None)
    try:
        with WaveOut(RATE):
            pass
    except RuntimeError as e:
        pytest.skip(str(e))  # a computer without a sound card
    assert player.can_stream()
    start = time.monotonic()
    player.play((np.zeros(RATE // 10, np.float32) for _ in range(8)), RATE)
    assert 0.7 < time.monotonic() - start < 5

    timer = threading.Timer(0.5, _thread.interrupt_main)
    start = time.monotonic()
    timer.start()
    with pytest.raises(KeyboardInterrupt):
        player.play([np.zeros(30 * RATE, np.float32)], RATE)
    assert time.monotonic() - start < 10


def test_nothing_to_play_with_is_told(nothing):
    with pytest.raises(RuntimeError, match=r'pip install "vivut\[play\]"'):
        TONE.play()


# Long sounds, and files that somebody else needs


def test_a_long_sound_in_every_format():
    """In a program of its own: the encoder of Ogg Vorbis ends it without a word if it gets more than 22 s at once."""
    pytest.importorskip("soundfile")
    done = run_python("""
import io, numpy as np, soundfile
from vivut import Audio
from vivut.audio import write_file
tone = (0.1 * np.sin(np.arange(60 * 24000) / 9)).astype(np.float32)
for name in ("ogg", "opus", "mp3", "flac", "wav"):
    sound, rate = soundfile.read(io.BytesIO(Audio(tone).to_bytes(name)))
    print(name, round(len(sound) / rate), flush=True)
""")
    assert (done.stdout.split(), done.stderr) == ("ogg 60 opus 60 mp3 60 flac 60 wav 60".split(), "")


def test_a_target_that_cannot_be_written_is_told_before_the_work(tmp_path):
    asked = []
    chunks = (asked.append(1) or TONE.samples for _ in range(3))
    with pytest.raises(IsADirectoryError, match="is a folder"):
        write_file(tmp_path, chunks)
    old = tmp_path / "old.wav"
    old.write_bytes(b"old")
    if os.name == "nt":  # a player that still has the file open
        with open(old, "rb"), pytest.raises(PermissionError, match="open in another program"):
            write_file(old, chunks)
    if os.name == "nt" or os.geteuid():
        old.chmod(0o444)
        with pytest.raises(PermissionError, match="or protected"):
            write_file(old, chunks)
        old.chmod(0o666)
    assert not asked and old.read_bytes() == b"old" and len(list(tmp_path.iterdir())) == 1
    assert write_file(old, chunks) == 3.0 and len(read_wav(old.read_bytes())) == 3 * RATE


def test_a_finished_sound_is_not_lost(tmp_path, monkeypatch):
    """If the file can be replaced at the beginning, but not at the end any more."""
    def taken(*_):
        raise PermissionError("Access is denied")

    monkeypatch.setattr(type(tmp_path), "replace", taken)
    with pytest.raises(PermissionError, match=r"The sound is complete in .*a\.wav\.part"):
        write_file(tmp_path / "a.wav", [TONE.samples])
    assert len(read_wav((tmp_path / "a.wav.part").read_bytes())) == RATE


def test_what_is_no_file_is_not_replaced():
    assert write_file(os.devnull, [TONE.samples]) == 1.0
    assert os.path.exists(os.devnull) and not os.path.isfile(os.devnull) and not os.path.exists(f"{os.devnull}.part")


def test_a_link_stays_a_link(tmp_path):
    target, link = tmp_path / "there.wav", tmp_path / "link.wav"
    target.write_bytes(b"old")
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("this system does not let us make links")
    write_file(link, [TONE.samples])
    assert link.is_symlink() and len(read_wav(target.read_bytes())) == RATE
