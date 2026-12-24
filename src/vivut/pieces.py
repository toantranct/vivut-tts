"""Text that comes piece by piece, above all from language models, whoever made them.

Their clients wrap every few letters of an answer in an object of their own. ``text_of`` knows these objects
by their shape, as objects or as the dictionaries of their JSON, so none of the clients has to be installed.
"""
from __future__ import annotations

import queue
import threading
import time
from collections.abc import AsyncIterable, Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from numbers import Number
from typing import Any

# So many characters are read ahead at most, because a source may have no end. No answer of a language model is as long:
# it is read as fast as it comes, since a server closes the connection of somebody who does not read for a while.
AHEAD = 200_000
LONGEST = 2000  # characters in one piece of the queue
# What a piece without a new text has at least one of.
_KNOWN = ("text", "candidates", "content", "message", "response", "metadata", "usage")


def _get(thing: Any, name: str) -> Any:
    return thing.get(name) if isinstance(thing, Mapping) else getattr(thing, name, None)


def _parts(content: Any) -> str:
    """The text of a content that may be a list of parts, without the thoughts of the model."""
    if isinstance(content, str):
        return content
    out = []
    for part in content if isinstance(content, Sequence) else ():
        text = part if isinstance(part, str) else None if _get(part, "thought") else _get(part, "text")
        out.append(text if isinstance(text, str) else "")
    return "".join(out)


def _error_in(piece: Any) -> BaseException | None:
    """What went wrong, if this piece says so. Some services do not fail when they are overloaded, they only mention
    it in the stream: without this there would be silence and no reason for it."""
    kind, event, error = _get(piece, "type"), _get(piece, "event_type"), _get(piece, "error")
    if kind == "response.failed":  # OpenAI, Responses
        error = _get(_get(piece, "response"), "error")
    elif isinstance(event, str) and "failed" in (_get(piece, "status"), _get(_get(piece, "interaction"), "status")):  # Gemini
        error = error or "the interaction failed"
    elif kind != "error" and event != "error" and (not error or isinstance(kind, str)):
        return None
    if isinstance(error, BaseException):
        return error
    reasons = (error, _get(error, "message"), _get(piece, "message"))
    reason = next((r for r in reasons if isinstance(r, str) and r), "it gave no reason")
    return RuntimeError(f"The language model reported an error: {reason}")


def text_of(piece: Any) -> str | None:
    """The new text in one piece of a stream: "" if it carries none, None if this is no piece that is known.

    An error that the language model reports is raised.
    """
    if piece is None or isinstance(piece, str):
        return piece or ""
    if error := _error_in(piece):
        raise error
    kind, event, delta = _get(piece, "type"), _get(piece, "event_type"), _get(piece, "delta")
    if kind in ("response.output_text.delta", "response.refusal.delta", "content.delta", "refusal.delta"):  # OpenAI
        return _parts(delta)
    if kind == "content_block_delta":  # Anthropic. The events of type "text" of its helper only repeat it
        return _parts(_get(delta, "text")) if _get(delta, "type") == "text_delta" else ""
    if kind == "content-delta":  # Cohere
        return _parts(_get(_get(_get(delta, "message"), "content"), "text"))
    if kind == "AIMessageChunk":  # LangChain
        return _parts(_get(piece, "content"))
    if isinstance(choices := _get(piece, "choices"), Sequence):  # OpenAI Chat Completions, and all like it
        first = choices[0] if choices else None
        delta = _get(first, "delta")
        return _parts(_get(delta, "content")) or _parts(_get(delta, "refusal")) or _parts(_get(first, "text"))
    if isinstance(candidates := _get(piece, "candidates"), Sequence):  # Gemini
        return _parts(_get(_get(candidates[0], "content"), "parts")) if candidates else ""
    if isinstance(event, str):  # Gemini, interactions
        return _parts(_get(delta, "text")) if _get(delta, "type") == "text" else ""
    if isinstance(kind, str):
        return ""  # an event about something else
    if isinstance(delta, str):  # LlamaIndex
        return delta
    for own in ("contentBlockDelta", "data", "message"):  # Bedrock, Mistral, Ollama
        if (inside := _get(piece, own)) is not None and not callable(inside):
            inside = _get(inside, "delta") or inside
            return text_of(inside) if own == "data" else _parts(_get(inside, "text")) or _parts(_get(inside, "content"))
    for own in ("text", "content", "response"):  # LangChain, Ollama
        if isinstance(inside := _get(piece, own), Sequence):
            return _parts(inside)
    names = piece if isinstance(piece, Mapping) else [n for n in ("text", "candidates", "content") if hasattr(piece, n)]
    return "" if any(str(n).startswith(_KNOWN) for n in names) else None


def answer_of(source: Any) -> str | None:
    """The text of a complete answer, as a language model gives it without ``stream=True``; None for anything else."""
    choices, output = _get(source, "choices"), _get(source, "output")
    if isinstance(choices, Sequence) and choices and (message := _get(choices[0], "message")) is not None:  # OpenAI, and all like it
        return _parts(_get(message, "content")) or _parts(_get(message, "refusal"))
    if isinstance(output, Sequence) and _get(source, "object") == "response":  # OpenAI, Responses
        if error := _error_in(source):
            raise error
        return "".join(_parts(_get(item, "content")) for item in output if _get(item, "type") == "message")
    if _get(source, "type") in ("message", "ai"):  # Anthropic, LangChain
        return _parts(_get(source, "content"))
    if isinstance(_get(source, "candidates"), Sequence) or _get(_get(source, "message"), "role") == "assistant":  # Gemini, Ollama
        return text_of(source)
    return None


class _Texts:
    """``text_of`` for a whole stream: it has to know the first piece. Later ones may be anything that a language
    model has to tell, but not a number or a list, which somebody has forgotten to make a text of."""

    known = False

    def take(self, piece: Any) -> str:
        if isinstance(piece, tuple) and len(piece) == 2 and isinstance(piece[1], Mapping):  # LangGraph: a message, about it
            piece = piece[0]
        text = text_of(piece)
        if text is None and (not self.known or isinstance(piece, (Number, bytes, bytearray, list, tuple, set))):
            raise TypeError(f"There is no text that ViVut knows in a piece of type {type(piece).__name__}. Give it the "
                            "stream of a language model as it is, or an iterable of strings.")
        self.known = True
        return text or ""

    def cut(self, piece: Any) -> Iterator[str]:
        """``take`` in pieces that are not too long."""
        text = self.take(piece)
        return (text[i : i + LONGEST] for i in range(0, len(text), LONGEST))


def check(source: Any, with_async: bool = False) -> None:
    """TypeError with a hint if this can be no source of text."""
    if isinstance(source, (bytes, bytearray)):
        raise TypeError("The text must be a string, not bytes: decode it first.")
    if hasattr(source, "model_dump") and not hasattr(source, "__next__"):  # to iterate over it would give its fields
        raise TypeError(f"There is no text that ViVut knows in {type(source).__name__}. Give it the text, or the stream of a "
                        "language model (stream=True).")
    if isinstance(source, Iterable) and not isinstance(source, Mapping) or hasattr(source, "__enter__"):
        return
    if isinstance(source, (AsyncIterable, Awaitable)) or hasattr(source, "__aenter__"):
        if with_async:
            return
        raise TypeError("This text comes asynchronously. Use: async for chunk in tts.astream(...)")
    raise TypeError(f"The text must be a string, an iterable of strings or the stream of a language model, not {type(source).__name__}.")


def is_async(source: Any) -> bool:
    return isinstance(source, (AsyncIterable, Awaitable)) or hasattr(source, "__aenter__")


def read_all(source: Any) -> str:
    """The whole text, for those who do not listen in the meantime."""
    if isinstance(source, str):
        return source
    if (answer := answer_of(source)) is not None:
        return answer
    if not isinstance(source, Iterable):  # client.messages.stream(...) without its "with"
        with source as entered:
            return read_all(entered)
    texts = _Texts()
    return "".join(map(texts.take, source))


class Pieces:
    """A queue of texts, as ``LiveSpeech.follow`` wants it. None is the end."""

    def __init__(self) -> None:
        self._queue: queue.SimpleQueue[str | None] = queue.SimpleQueue()
        self.empty = self._queue.empty
        self._came = self._went = 0  # characters: each number is only changed by one thread

    def put(self, text: str | None) -> None:
        self._came += len(text or "")
        self._queue.put(text)

    def full(self) -> bool:
        return self._came - self._went >= AHEAD

    def get(self, timeout: float | None = None) -> str | None:
        end = None if timeout is None else time.monotonic() + timeout
        while True:  # in short steps: on Windows, Ctrl+C does not reach a program that waits for a lock
            left = 0.25 if end is None else min(max(end - time.monotonic(), 0.0), 0.25)
            try:
                text = self._queue.get(timeout=left)
                self._went += len(text or "")
                return text
            except queue.Empty:
                if end is not None and time.monotonic() >= end:
                    raise


class Reader(Pieces):
    """Reads an iterable in a thread of its own, since nobody knows how long the next piece takes.

    ``error`` is what has ended it before its time. ``stop`` lets go of it: a request that is still running is
    closed, at once if that is possible from here, else with its next piece.
    """

    def __init__(self, source: Any):
        super().__init__()
        self.error: BaseException | None = None
        self._source, self._stopped = source, False
        import contextvars  # what belongs to the request of a web server has to be there in the thread, too

        threading.Thread(target=contextvars.copy_context().run, args=(self._read,), name="vivut-text", daemon=True).start()

    def _read(self) -> None:
        source, texts = self._source, _Texts()
        try:
            if isinstance(source, Iterable):
                self._loop(source, texts)
            else:
                with source as entered:
                    self._source = entered
                    self._loop(entered, texts)
        except BaseException as e:  # it is raised again where the sound is made
            self.error = e
        finally:
            if self._stopped or self.error:
                _close(source)
            self.put(None)

    def _loop(self, source: Iterable[Any], texts: _Texts) -> None:
        for piece in source:
            for text in texts.cut(piece):
                while self.full() and not self._stopped:
                    time.sleep(0.005)
                self.put(text)
            if self._stopped:
                return

    def stop(self) -> None:
        if not self._stopped:
            self._stopped = True
            self.put(None)
            # A generator cannot be closed while it runs, but the answer of a server can.
            if type(self._source).__name__ != "generator":
                _close(self._source)


def _close(source: Any) -> None:
    """Closes what was opened for this stream: not a file, which is for its owner to close."""
    close = getattr(source, "close", None)
    if callable(close) and not hasattr(source, "readline"):
        try:
            close()
        except Exception:  # it is running, or has been closed
            pass


class Worker:
    """A thread that works for a task, one thing after the other. Unlike the threads of asyncio.to_thread it does
    not hold up the end of the program, and there is always one free."""

    def __init__(self) -> None:
        self._jobs: queue.SimpleQueue[tuple[Callable[[], Any], Callable[[Any, BaseException | None], None]] | None] = queue.SimpleQueue()
        threading.Thread(target=self._work, name="vivut-sound", daemon=True).start()

    def _work(self) -> None:
        while job := self._jobs.get():
            function, tell = job
            try:
                result, error = function(), None
            except BaseException as e:
                result, error = None, e
            tell(result, error)
            del job, function, tell, result, error

    async def run(self, function: Callable[..., Any], *args: Any) -> Any:
        import asyncio

        loop = asyncio.get_running_loop()
        future = loop.create_future()

        def finish(result: Any, error: BaseException | None) -> None:
            if not future.done():
                future.set_result(result) if error is None else future.set_exception(error)

        def tell(result: Any, error: BaseException | None) -> None:
            try:
                loop.call_soon_threadsafe(finish, result, error)
            except RuntimeError:  # the loop is closed, nobody waits any more
                pass

        self._jobs.put((lambda: function(*args), tell))
        return await future

    def end(self, last: Callable[[], Any]) -> None:
        """Do one thing more, and then nothing."""
        self._jobs.put((last, lambda *_: None))
        self._jobs.put(None)


class AsyncReader(Pieces):
    """The same for an asynchronous iterable, read by a task of the running loop."""

    def __init__(self, source: Any):
        super().__init__()
        import asyncio

        self.error: BaseException | None = None
        self._source = source
        self.task = asyncio.get_running_loop().create_task(self._read())

    async def _read(self) -> None:
        source, texts = self._source, _Texts()
        try:
            if isinstance(source, Awaitable):  # the call of an asynchronous client, without its "await"
                source = await source
            if hasattr(source, "__aiter__"):
                await self._loop(source, texts)
            elif hasattr(source, "__aenter__"):
                async with source as entered:
                    await self._loop(entered, texts)
            else:
                for text in _Texts().cut(read_all(source)):
                    self.put(text)
        except Exception as e:
            self.error = e
        finally:
            self.put(None)
            close = getattr(source, "aclose", None) or getattr(source, "close", None)
            if callable(close) and not hasattr(source, "readline"):
                try:
                    if isinstance(done := close(), Awaitable):
                        await done
                except Exception:
                    pass

    async def _loop(self, source: AsyncIterable[Any], texts: _Texts) -> None:
        import asyncio

        async for piece in source:
            for text in texts.cut(piece):
                while self.full():
                    await asyncio.sleep(0.01)
                self.put(text)

    def stop(self) -> None:
        self.put(None)
        self.task.cancel()
