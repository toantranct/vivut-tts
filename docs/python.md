# The Python package: where it runs

`pip install vivut` brings the model along. Two of the packages that it needs, ONNX Runtime and sea-g2p, contain compiled code, and their ready-made files
decide where it runs. Looked up on PyPI on 24 December 2026:

| System | Python | |
|---|---|---|
| Windows 10 and 11, Intel or AMD | 3.10 to 3.14 | tested with 3.12, 3.13 and 3.14 on Windows 11 |
| Linux, Intel, AMD or ARM, 64 bit, glibc 2.28 or later | 3.10 to 3.14 | Debian 10, Ubuntu 20.04, RHEL 8, Raspberry Pi OS (64 bit) and later |
| macOS 14 or later, Apple silicon | 3.10 to 3.14 | macOS 13: up to 3.13 |
| macOS 13 or later, Intel | 3.10 to 3.13 | gets ONNX Runtime 1.23.2, the last one for Intel |
| Windows on ARM | | not directly; an Intel version of Python should do, which nobody has tried yet |
| Alpine Linux and others with musl, 32-bit systems | | no: use a Debian image, or the JavaScript package |

Python 3.10 gets ONNX Runtime 1.23.2 everywhere. The sound of different versions differs by rounding only. ViVút Pro needs 1.20 or later, and with it another version can
give another reading, also with the same `seed`; tried with 1.20.0, 1.23.2, 1.24.4, 1.31.1 and 1.32.0.

To download: 62 MB (macOS) to 77 MB (Linux on Intel), most of it ONNX Runtime (14 to 28 MB) and the dictionary of sea-g2p (28 MB); `vivut` itself is 5.6 MB. On the disk: about 170 MB.

[ViVút Pro](pro.md) fetches 15.4 MB more when it is first used, or with `vivut download pro`. In a container do that while it is built, and set `VIVUT_CACHE` to a folder that the
program may read; it needs no network afterwards. A container whose files cannot be changed has no other way.

## Extras

| | adds | for |
|---|---|---|
| `vivut[audio]` | soundfile | mp3, flac, ogg and opus files; wav needs nothing |
| `vivut[play]` | sounddevice | hearing a stream while it is made. Windows needs nothing for it; on Linux aplay, paplay or ffplay will do, too |
| `vivut[server]` | starlette, uvicorn, websockets, soundfile | `vivut serve` |

## Many at once

One `ViVut` is enough for a whole program: threads and asyncio tasks share it. It uses one thread per text, and nothing between two texts. After a `fork`, as in
gunicorn with `preload_app`, every process opens the model again by itself; with `spawn` a `ViVut` can be handed to the new process.

`ViVut(threads=4)` reads a long text up to a third faster, for three times the work. It never takes more threads than the cores that the program may use, also in a container.

Programs made with PyInstaller need no options: the package brings its own hook.

How fast it is on your computer: `python benchmarks/speed/python.py`.
