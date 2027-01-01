"""The command ``vivut``."""
from __future__ import annotations

import argparse
import codecs
import errno
import io
import itertools
import os
import re
import stat
import sys
from collections.abc import Iterable, Iterator

from . import ViVut, __version__, normalize
from .audio import check_target, write_file, write_stream
from .editions import NAMES, fetch, find_model

EXAMPLES = """\
examples:
  vivut "Xin chào!"                               play it
  vivut "Xin chào!" -o chao.wav                   write a file: .wav .mp3 .flac .ogg .opus
  vivut "Chào bạn! [cười] Lâu quá rồi." --voice kim-thanh --speed 1.1
  some-language-model | vivut -                   read text while it is still arriving
  vivut "Họp lúc 3h, see you there!" --edition pro
  vivut - -o truyen.mp3 < truyen.txt              read the text in a file

commands:
  vivut voices                                    list the voices
  vivut normalize "Giá 1,5tr/tháng"               show a text after normalization
  vivut serve                                     start the REST and WebSocket server
  vivut download pro                              fetch the model of ViVút Pro now, not at its first use
Every command has its own --help.
"""


def _pauses(value: str) -> float | None:
    return None if value == "auto" else float(value)


_pauses.__name__ = "number"  # argparse says "invalid number value"


def _add_model(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-e", "--edition", choices=NAMES, help='"light" is in the package, "pro" is fetched once, 15 MB (default: light)')
    parser.add_argument("--model", metavar="FOLDER", help="folder of another model, or of ViVút Pro without a network")


def _speak_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vivut", usage="vivut TEXT [-o FILE] [options]\n       vivut voices | normalize | serve | download",
        description="Turn Vietnamese text into speech on this computer, without a network.", epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("text", nargs="*", help='text to read; "-" reads it from standard input. Tags: [cười] laughs, '
                   "[thở dài] sighs, [nghỉ 2s] pauses")
    p.add_argument("-o", "--out", metavar="FILE", help='write a file instead of playing it; "-" writes WAV to standard output')
    p.add_argument("-v", "--voice", help="voice, see: vivut voices (default: the first of them)")
    p.add_argument("-s", "--speed", type=float, default=1.0, help="speed, 0.5 to 2 (default: 1)")
    p.add_argument("-p", "--pitch", type=float, default=0.0, help="pitch in semitones, -10 to 10 (default: 0)")
    p.add_argument("--phrasing", type=_pauses, default=None, metavar="0..1",
                   help="short pauses added to long sentences, 0 (off) to 1 (default: auto, a level of the voice)")
    p.add_argument("--breaths", action="store_true", help="add breaths to some of the pauses")
    p.add_argument("--mood", help="mood, experimental, see: vivut voices")
    p.add_argument("--strength", type=float, default=1.0, help="strength of the mood, 0 to 1.5 (default: 1)")
    p.add_argument("--pace", type=float, default=0.0, help="ViVút Pro: how fast it reads by itself, -3 to 3 (default: 0, as usual for the voice)")
    p.add_argument("--liveliness", type=float, default=0.0, help="ViVút Pro: how much its voice goes up and down, -3 to 3 (default: 0)")
    p.add_argument("--seed", type=int, help="ViVút Pro: a whole number; the same one gives the same reading (default: another one every time)")
    _add_model(p)
    p.add_argument("--threads", type=int, help="CPU threads (default: 1)")
    p.add_argument("--version", action="version", version=f"vivut {__version__}")
    return p


def _standard_input(windows: bool = sys.platform == "win32") -> Iterator[str]:
    """What arrives at the standard input, as soon as it arrives."""
    stream = getattr(sys.stdin, "buffer", None)
    if stream is None:  # it has been replaced, as in a notebook
        yield from sys.stdin
        return
    # Below the buffer: that is locked while it waits, and Python crashes if Ctrl+C ends the program in the meantime.
    read = stream.raw.read if hasattr(stream, "raw") else stream.read1
    data = read(1 << 16)
    marks = {codecs.BOM_UTF16_LE: "utf-16", codecs.BOM_UTF16_BE: "utf-16", codecs.BOM_UTF8: "utf-8-sig"}
    encoding = next((name for mark, name in marks.items() if data.startswith(mark)), "utf-8")
    decoder = codecs.getincrementaldecoder(encoding)("replace")
    told, lost = not windows, False
    while True:
        text = decoder.decode(data, final=not data)
        if not told and text.isascii() and re.search(r"[A-Za-z]\?[a-z]|\s\?+\s", text):
            told = True
            print("vivut: letters seem to be missing. In Windows PowerShell, run this first: "
                  "$OutputEncoding = [Text.UTF8Encoding]::new()", file=sys.stderr)
        if not lost and "\ufffd" in text:
            lost = True
            print("vivut: this text is not UTF-8, so letters are lost. Save the file as UTF-8 first.", file=sys.stderr)
        if text:
            yield text
        if not data:
            return
        data = read(1 << 16)


def _speak(argv: list[str]) -> int:
    parser = _speak_parser()
    args = parser.parse_args(argv)
    if not args.text:
        if sys.stdin is None or sys.stdin.isatty():
            parser.error('text is missing, for example: vivut "Xin chào!"')
        args.text = ["-"]
    if args.out and args.out != "-":
        check_target(args.out)
    tts = ViVut(args.voice, edition=args.edition, model=args.model, threads=args.threads)
    text: str | Iterable[str] = _standard_input() if args.text == ["-"] else " ".join(args.text)
    options = ("speed", "pitch", "phrasing", "breaths", "mood", "strength", "pace", "liveliness", "seed")
    how = {name: getattr(args, name) for name in options}
    if not args.out:
        from .player import can_stream, play

        if not isinstance(text, str) and not can_stream():
            print('vivut: to hear the voice while the text is still coming: pip install "vivut[play]"', file=sys.stderr)
        play(tts.stream(text, **how), tts.sample_rate)
        return 0
    if args.out == "-":
        out = sys.stdout.buffer
        if stat.S_ISREG(os.fstat(out.fileno()).st_mode):  # a file after all
            out.write(tts.speak(text, **how).to_bytes("wav"))
        else:
            write_stream(out, tts.stream(text, **how), tts.sample_rate)
        out.flush()
    else:
        chunks = tts.stream(text, **how)
        if (first := next(chunks, None)) is None:
            raise ValueError("There is nothing to read in the text.")
        seconds = write_file(args.out, itertools.chain([first], chunks), tts.sample_rate)
        print(f"{args.out}: {seconds:.1f} s", file=sys.stderr)
    return 0


def _voices(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="vivut voices", description="List the voices.")
    _add_model(p)
    args = p.parse_args(argv)
    from .engine.files import MODEL
    from .voices import pro_voices, read_voices

    if args.model:
        edition, folder = find_model(args.edition, args.model)
        voices = pro_voices(folder) if edition == "pro" else read_voices(folder)
    else:  # nothing has to be fetched to know them
        voices = pro_voices() if args.edition == "pro" else read_voices(MODEL)
    for v in voices:
        print(f"{v.id:<12}{v.name:<12}{v.gender:<8}{v.region}")
    if moods := list(dict.fromkeys(m for v in voices for m in v.moods)):
        print(f"moods (experimental): {', '.join(moods)}")
    if not args.model and args.edition is None:
        print(f"{NAMES['pro']} has others: vivut voices --edition pro")
    return 0


def _normalize(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="vivut normalize", description="Show a text after normalization: numbers, dates, units and abbreviations in words.")
    p.add_argument("text", nargs="+", help='"-" reads standard input')
    p.add_argument("-e", "--edition", choices=NAMES, default="light", help="ViVút Pro says numbers in English sentences in English (default: light)")
    args = p.parse_args(argv)
    print(normalize("".join(_standard_input()) if args.text == ["-"] else " ".join(args.text), args.edition))
    return 0


def _download(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="vivut download", description="Fetch the model of ViVút Pro now, for example while a container is "
                                "built, or for a computer without a network. Prints the folder.")
    p.add_argument("edition", nargs="?", default="pro", choices=["pro"])
    p.add_argument("--to", metavar="FOLDER", help="a folder of your own, for --model or ViVut(model=...) later (default: the cache, where every program "
                   "of this user finds it; VIVUT_CACHE names another one)")
    args = p.parse_args(argv)
    print(fetch(args.to, lambda line: print(line, file=sys.stderr)))
    return 0


def _serve(argv: list[str]) -> int:
    from .server import main as serve  # its options and its packages are its own

    return serve(argv) or 0


def _mcp(argv: list[str]) -> int:
    """npx may find this command where it looks for its own."""
    print("vivut: the server for AI assistants is in the npm package: npx -y vivut@latest mcp", file=sys.stderr)
    return 2


COMMANDS = {"voices": _voices, "normalize": _normalize, "serve": _serve, "download": _download, "mcp": _mcp}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    for stream in (sys.stdout, sys.stderr):  # Windows has other letters in mind for files and pipes
        if isinstance(stream, io.TextIOWrapper) and stream.encoding.lower().replace("-", "") != "utf8":
            stream.reconfigure(encoding="utf-8")
    if not argv:
        _speak_parser().print_help()
        return 2
    run = COMMANDS.get(argv[0])
    try:
        code = run(argv[1:]) if run else _speak(argv)
        if sys.stdout:
            sys.stdout.flush()  # here, where somebody looks at what goes wrong
        return code
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, RuntimeError, ImportError) as e:
        # Who read our output has enough. Windows says "invalid argument" then.
        if isinstance(e, BrokenPipeError) or isinstance(e, OSError) and e.errno == errno.EINVAL and e.filename is None:
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
            return 0
        print(f"vivut: {e}", file=sys.stderr)
        return 1
