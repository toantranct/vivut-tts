"""`vivut serve`"""

from __future__ import annotations

import argparse
import asyncio
import atexit
import contextlib
import logging
import os
import queue
import signal
import socket
import sys
import threading
import time
from dataclasses import replace
from typing import Any

from vivut.editions import NAMES

from .settings import Settings

LAST_WORDS = 10  # seconds that streams may still run after Ctrl+C


def _parser(usual: Settings) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vivut serve",
        description="Run a Vietnamese text-to-speech server with APIs compatible with OpenAI, Google Cloud Text-to-Speech "
        "and Gemini.",
        epilog="Every option can also be set as an environment variable: VIVUT_HOST, VIVUT_PORT, VIVUT_MAX_CHARS and so "
        "on. The API key is only read from VIVUT_API_KEY, because other users can see a command line.",
    )
    add = p.add_argument
    add("--host", help=f"address to listen on; 0.0.0.0 accepts other machines (default: {usual.host})")
    add("--port", type=int, help=f"port; 0 is any free one (default: {usual.port})")
    add(
        "--voice",
        help="voice used when a request does not choose one: mai-anh, duc-tri, kim-thanh or adam; with ViVút Pro bao-trang, tien-dat, "
        "kim-oanh or gia-huy (default: the first of them)",
    )
    add("--edition", choices=NAMES, help='"light" is in the package, "pro" is fetched once, 15 MB (default: light)')
    add(
        "--cors",
        action="append",
        metavar="SITE",
        help="website whose pages may call the API, such as https://example.com; can be repeated; * allows all "
        "(default: none)",
    )
    add(
        "--allow-host",
        action="append",
        dest="hosts",
        metavar="NAME",
        help="host name of this server or of a proxy in front of it, such as voice.example.com; can be repeated "
        "(default: none, only this computer)",
    )
    add("--workers", type=int, metavar="N", help=f"processes, each with its own model (default: {usual.workers})")
    add(
        "--parallel",
        type=int,
        metavar="N",
        help="requests processed at the same time in each process (default: twice the number of cores, here "
        f"{usual.turns})",
    )
    add(
        "--queue",
        type=int,
        metavar="N",
        help=f"requests that may wait, the next one gets 429 (default: {usual.queue})",
    )
    add("--patience", type=float, metavar="S", help=f"longest wait in seconds (default: {usual.patience:g})")
    add("--conversations", type=int, metavar="N", help=f"open WebSocket connections (default: {usual.conversations})")
    add(
        "--max-chars",
        type=int,
        metavar="N",
        help="longest text (default: 4096 characters for OpenAI, 5000 bytes for Google Cloud, 8000 characters for "
        "Gemini)",
    )
    add("--model", metavar="FOLDER", help="folder of another model, or of ViVút Pro without a network")
    add("--threads", type=int, metavar="N", help=f"CPU threads for each request (default: {usual.threads})")
    add("--quiet", action="store_true", help="log errors only")
    return p


class _Log(logging.Handler):
    """Writes in a thread of its own, so that the log can never stop the server. On Windows a click into the window
    blocks everything that writes to it, and so does a pipe that nobody reads. What is too much is left out."""

    def __init__(self) -> None:
        super().__init__()
        self._lines: queue.Queue[str] = queue.Queue(10_000)
        self._to: Any = sys.stderr
        with contextlib.suppress(AttributeError, OSError, ValueError):  # there may be no real file behind it
            # A stream of its own. At its end Python waits for the usual one, and that would be for ever if this thread
            # is in the middle of a line that nobody takes.
            options: Any = {"encoding": sys.stderr.encoding, "errors": "backslashreplace", "closefd": False}
            self._to = open(sys.stderr.fileno(), "w", **options)
        self.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S"))
        threading.Thread(target=self._write, name="vivut-log", daemon=True).start()
        atexit.register(self._last_words)

    def emit(self, record: logging.LogRecord) -> None:
        with contextlib.suppress(queue.Full):
            self._lines.put_nowait(self.format(record))

    def _write(self) -> None:
        while True:
            line = self._lines.get()
            with contextlib.suppress(OSError, ValueError):
                print(line, file=self._to, flush=True)
            self._lines.task_done()

    def _last_words(self) -> None:
        end = time.monotonic() + 1
        while self._lines.unfinished_tasks and time.monotonic() < end:
            time.sleep(0.01)


# What uvicorn may say when all is well. It also has lines with whole addresses, and a key can be in those.
_NEWS = (
    *("Started ", "Waiting ", "Application ", "Uvicorn running ", "Shutting down", "Finished ", "Stopping "),
    *("Child process ", "Terminated child ", "Received SIG", "Already reached one process", "Lame duck "),
)


def _log(quiet: bool) -> None:
    logging.basicConfig(level=logging.WARNING, handlers=[_Log()])
    logging.getLogger("vivut.server").setLevel(logging.ERROR if quiet else logging.INFO)
    uvicorn = logging.getLogger("uvicorn.error")
    uvicorn.setLevel(logging.ERROR if quiet else logging.INFO)
    uvicorn.addFilter(lambda record: record.levelno > logging.INFO or str(record.msg).startswith(_NEWS))


def _voice(settings: Settings) -> Any:
    """Loaded before there is any thread: then the package can hold back what ONNX Runtime writes about graphics cards."""
    from vivut import ViVut

    return ViVut(settings.voice or None, edition=settings.edition or None, model=settings.model or None, threads=settings.threads)


def app_of_a_worker() -> Any:
    """What each process of ``--workers`` runs: its settings are in the environment."""
    from .app import create_app
    from .protocol import PatientProtocol

    settings = Settings.read()
    PatientProtocol.SECONDS = settings.slow
    PatientProtocol.hold(_connections())
    tts = _voice(settings)
    _log(os.environ.get("VIVUT_QUIET") == "1")
    return create_app(settings, tts)


def _workers_of_windows() -> None:
    """Two things that uvicorn does not do well there.

    It ends its workers with a Ctrl+Break of their own, and that can reach every program in the same console, the shell
    of the user included. They have already heard the one that ends this program. Only a worker that was not there yet
    has not, and that is what the timer is for.

    And when two workers begin to listen at the same moment, Windows refuses one of them. So this process does it before.
    """
    from uvicorn import Config
    from uvicorn.supervisors import multiprocess

    def terminate(self: Any) -> None:
        late = threading.Timer(LAST_WORDS + 5, self.process.kill)  # nothing happens if it has ended
        late.daemon = True
        late.start()

    def bind_socket(self: Any) -> socket.socket:
        bound = bind(self)
        bound.listen(self.backlog)
        return bound

    bind = Config.bind_socket
    multiprocess.Process.terminate = terminate  # type: ignore[method-assign]
    Config.bind_socket = bind_socket  # type: ignore[method-assign]


def _connections() -> int:
    """How many connections one process can hold, which are files for the system."""
    if sys.platform == "win32":
        files = 512  # what its select() takes; one more, and the loop would break
    else:
        import resource

        files = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
        files = 1 << 20 if files == resource.RLIM_INFINITY else files
    return min(max(files - 40, 20), 1000)


def _run(server: Any) -> None:
    if sys.platform != "win32":
        return server.run()
    # The usual loop of Windows closes the door for ever when somebody breaks off before he is let in: a hundred such
    # connections are enough. This one is that of uvicorn's workers, too.
    loop = asyncio.SelectorEventLoop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(server.serve())
    finally:
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.run_until_complete(loop.shutdown_default_executor())
        asyncio.set_event_loop(None)
        loop.close()


def _free_port(host: str) -> int:
    with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET) as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def greeting(s: Settings) -> str:
    host = "127.0.0.1" if s.host in ("0.0.0.0", "::", "localhost") else f"[{s.host}]" if ":" in s.host else s.host
    home = f"http://{host}:{s.port}"
    key = "set in VIVUT_API_KEY" if s.api_key else "none: anyone who can reach this address can use the server"
    lines = [
        f"ViVút: {home}",
        f"  OpenAI   base_url      {home}/v1",
        f'  Google   api_endpoint  {home} with transport="rest"',
        f"  Gemini   base_url      {home}",
        f"  key      {key}",
    ]
    if not s.local and not s.api_key:
        lines.append("  Warning: other computers can reach this server and there is no key. Set VIVUT_API_KEY.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    try:
        usual = Settings.read()
        args = vars(_parser(usual).parse_args(argv))
        quiet = args.pop("quiet")
        settings = replace(usual, **{k: v for k, v in args.items() if v is not None})
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    # The math library behind numpy would reserve 32 MB for each core. The little that it does here needs one thread.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    try:
        import soundfile  # noqa: F401
        import uvicorn
        import websockets  # noqa: F401

        from .app import create_app
        from .protocol import PatientProtocol
    except ImportError as e:
        print(f'The server needs more packages ({e.name}): pip install "vivut[server]"', file=sys.stderr)
        return 1
    try:
        tts = _voice(settings)
        if not settings.port:
            settings = replace(settings, port=_free_port(settings.host))
    except (ValueError, OSError, RuntimeError) as e:  # there is no such voice, model or address, or ONNX Runtime is too old
        print(e, file=sys.stderr)
        return 2
    if callable(reconfigure := getattr(sys.stdout, "reconfigure", None)):
        reconfigure(errors="replace")  # an old console may not have an "ú"
    _log(quiet)
    if not quiet:
        print(greeting(settings), flush=True)
    PatientProtocol.SECONDS = settings.slow
    PatientProtocol.hold(most := _connections())
    options: dict[str, Any] = {
        "host": settings.host,
        "port": settings.port,
        "http": PatientProtocol,
        "log_config": None,
        "access_log": False,
        "server_header": False,
        "timeout_keep_alive": 30,
        "timeout_graceful_shutdown": LAST_WORDS,
        "limit_concurrency": most - 10,  # from there on everybody gets a 503
        "ws_max_size": settings.max_body,
        "ws_per_message_deflate": False,
    }
    if settings.workers > 1:
        del tts  # every process loads its own
        os.environ.update(settings.environment(), VIVUT_QUIET="1" if quiet else "0")
        if sys.platform == "win32":
            _workers_of_windows()
        uvicorn.run("vivut.server.cli:app_of_a_worker", factory=True, workers=settings.workers, **options)
        return 0
    for name in ("SIGTERM", "SIGBREAK"):  # `docker stop`, a service manager, Ctrl+Break of Windows
        if hasattr(signal, name):
            # uvicorn ends the server when they come, and raises them once more afterwards. All is done then, and the
            # last lines of the log are to be written.
            signal.signal(getattr(signal, name), lambda *_: None)
    server = uvicorn.Server(uvicorn.Config(create_app(settings, tts), **options))
    try:
        _run(server)
    except KeyboardInterrupt:  # Ctrl+C is the usual way to end it
        pass
    return 0 if server.started else 1
