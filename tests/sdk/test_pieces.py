"""The streams of language models are known by their shape, as objects and as JSON."""
from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace as Thing

import pytest
from around import soon

from vivut.pieces import AHEAD, LONGEST, AsyncReader, Reader, answer_of, check, read_all, text_of


def thing(value):
    """JSON as the objects that a client makes of it."""
    if isinstance(value, dict):
        return Thing(**{k: thing(v) for k, v in value.items()})
    return [thing(v) for v in value] if isinstance(value, list) else value


SHAPES = {
    "OpenAI chat": ({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "Chào "}}]}, "Chào "),
    "OpenAI chat, first": ({"choices": [{"delta": {"role": "assistant", "content": None}, "finish_reason": None}]}, ""),
    "OpenAI chat, usage": ({"choices": [], "usage": {"total_tokens": 5}}, ""),
    "OpenAI chat, a tool": ({"choices": [{"delta": {"content": None, "tool_calls": [{"function": {"arguments": "{"}}]}}]}, ""),
    "OpenAI chat, thoughts": ({"choices": [{"delta": {"content": None, "reasoning_content": "Hmm"}}]}, ""),
    "OpenAI chat, it refuses": ({"choices": [{"delta": {"content": None, "refusal": "Xin lỗi, "}}]}, "Xin lỗi, "),
    "OpenAI Responses, it refuses": ({"type": "response.refusal.delta", "delta": "Xin lỗi, "}, "Xin lỗi, "),
    "OpenAI Responses, cut off": ({"type": "response.incomplete", "response": {"error": None, "status": "incomplete"}}, ""),
    "OpenAI completions": ({"object": "text_completion", "choices": [{"text": "Chào ", "index": 0}]}, "Chào "),
    "OpenAI chat helper": ({"type": "content.delta", "delta": "Chào ", "snapshot": "Chào "}, "Chào "),
    "OpenAI chat helper, the same again": ({"type": "chunk", "chunk": {"choices": [{"delta": {"content": "Chào "}}]}, "snapshot": {}}, ""),
    "OpenAI Responses": ({"type": "response.output_text.delta", "item_id": "m", "delta": "Chào "}, "Chào "),
    "OpenAI Responses, the end": ({"type": "response.output_text.done", "text": "Chào bạn"}, ""),
    "OpenAI Responses, thoughts": ({"type": "response.reasoning_summary_text.delta", "delta": "Hmm"}, ""),
    "OpenAI Responses, a tool": ({"type": "response.function_call_arguments.delta", "delta": "{"}, ""),
    "Anthropic": ({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Chào "}}, "Chào "),
    "Anthropic, thoughts": ({"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "Hmm"}}, ""),
    "Anthropic, a tool": ({"type": "content_block_delta", "delta": {"type": "input_json_delta", "partial_json": "{"}}, ""),
    "Anthropic, start": ({"type": "message_start", "message": {"content": [], "role": "assistant"}}, ""),
    "Anthropic, a block": ({"type": "content_block_start", "content_block": {"type": "text", "text": ""}}, ""),
    "Anthropic helper, the same again": ({"type": "text", "text": "Chào ", "snapshot": "Chào "}, ""),
    "Gemini": ({"candidates": [{"content": {"role": "model", "parts": [{"text": "Chào "}]}}]}, "Chào "),
    "Gemini, thoughts": ({"candidates": [{"content": {"parts": [{"text": "Hmm", "thought": True}, {"text": "Chào "}]}}]}, "Chào "),
    "Gemini, the end": ({"candidates": [{"finishReason": "STOP"}], "usageMetadata": {}}, ""),
    "Gemini, blocked": ({"candidates": None, "text": None}, ""),
    "Gemini, interactions": ({"event_type": "content.delta", "index": 0, "delta": {"type": "text", "text": "Chào "}}, "Chào "),
    "Gemini, interactions, thoughts": ({"event_type": "content.delta", "delta": {"type": "thought_summary", "content": {"text": "Hmm"}}}, ""),
    "Gemini, interactions, the end": ({"event_type": "interaction.complete", "interaction": {"status": "completed"}}, ""),
    "Ollama chat": ({"model": "m", "message": {"role": "assistant", "content": "Chào "}, "done": False}, "Chào "),
    "Ollama generate": ({"model": "m", "response": "Chào ", "done": False}, "Chào "),
    "Mistral": ({"data": {"choices": [{"delta": {"content": "Chào "}}]}}, "Chào "),
    "Cohere": ({"type": "content-delta", "delta": {"message": {"content": {"text": "Chào "}}}}, "Chào "),
    "Cohere, start": ({"type": "message-start", "delta": {"message": {"role": "assistant"}}}, ""),
    "Bedrock": ({"contentBlockDelta": {"delta": {"text": "Chào "}, "contentBlockIndex": 0}}, "Chào "),
    "LangChain": ({"type": "AIMessageChunk", "content": "Chào ", "tool_call_chunks": []}, "Chào "),
    "LangChain, parts": ({"type": "AIMessageChunk", "content": [{"type": "text", "text": "Chào "}, {"type": "thinking", "thinking": "Hmm"}]}, "Chào "),
    "LlamaIndex": ({"message": {"content": "Xin chào "}, "delta": "chào "}, "chào "),
}


@pytest.mark.parametrize("name", SHAPES)
def test_shapes(name):
    piece, text = SHAPES[name]
    assert text_of(piece) == text  # as JSON
    assert text_of(thing(piece)) == text  # as objects


def test_events_of_bedrock_without_text():
    for piece in ({"messageStart": {"role": "assistant"}}, {"contentBlockStop": {"contentBlockIndex": 0}}, {"metadata": {"usage": {}}}):
        assert text_of(piece) == ""


@pytest.mark.parametrize(("piece", "reason"), [
    ({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}, "Overloaded"),  # Anthropic
    ({"type": "response.failed", "response": {"error": {"code": "server_error", "message": "try again"}}}, "try again"),  # OpenAI, Responses
    ({"type": "error", "code": "rate_limit", "message": "too fast", "param": None}, "too fast"),
    ({"choices": [{"delta": {"content": ""}, "finish_reason": "error"}], "error": {"code": 502, "message": "Provider disconnected"}},
     "Provider disconnected"),  # OpenRouter
    ({"error": "model 'm' not found"}, "model 'm' not found"),  # Ollama
    ({"event_type": "error", "error": {"message": "quota"}}, "quota"),  # Gemini, interactions
    ({"event_type": "interaction.complete", "interaction": {"status": "failed"}}, "the interaction failed"),
    ({"type": "response.failed", "response": {"error": None}}, "it gave no reason"),
])
def test_an_error_inside_the_stream_is_raised(piece, reason):
    """With the reason, and after what has come before it."""
    for shape in (piece, thing(piece)):
        with pytest.raises(RuntimeError, match=f"^The language model reported an error: {reason}$"):
            text_of(shape)
        reader = Reader(["một ", shape, "hai "])
        assert drain(reader) == ["một "] and reason in str(reader.error)
    own = ConnectionError("lost")
    with pytest.raises(ConnectionError) as caught:
        text_of({"type": "error", "error": own})
    assert caught.value is own


def test_what_is_no_piece_is_told():
    assert text_of(5) is None and text_of(("a", "b")) is None
    with pytest.raises(TypeError, match="int"):
        read_all([1, 2])
    assert read_all(["Chào ", Thing(progress=1), None, "bạn"]) == "Chào bạn"  # it has been a stream of text until now


@pytest.mark.parametrize(("wrong", "hint"), [
    (None, "not NoneType"), (5, "not int"), (b"ch\xc3\xa0o", "decode"), ({"text": "a"}, "not dict"),
])
def test_what_cannot_be_read(wrong, hint):
    with pytest.raises(TypeError, match=hint):
        check(wrong)


def test_an_asynchronous_source_is_for_astream():
    async def source():
        yield "a"

    with pytest.raises(TypeError, match="astream"):
        check(source())
    check(source(), with_async=True)


def drain(reader):
    out = []
    while (text := reader.get(timeout=5)) is not None:
        out.append(text)
    return out


class Answer:
    """The answer of a server: it waits for its next piece until somebody closes it."""

    def __init__(self, *pieces):
        self.pieces, self.closed, self.enters = list(pieces), threading.Event(), 0

    def __iter__(self):
        yield from self.pieces
        self.closed.wait(10)
        raise ConnectionError("closed")

    def close(self):
        self.closed.set()


def test_the_reader_gives_texts_and_keeps_the_error():
    def source():
        yield "một "
        yield {"choices": [{"delta": {"content": "hai"}}]}
        raise ConnectionError("lost")

    reader = Reader(source())
    assert drain(reader) == ["một ", "hai"]
    assert isinstance(reader.error, ConnectionError) and str(reader.error) == "lost"


def threads():
    return {t for t in threading.enumerate() if t.name.startswith("vivut")}


def gone(kind, seconds=5.0):
    """Whether no thread of ours is left after a moment."""
    end = time.monotonic() + seconds
    while kind() and time.monotonic() < end:
        time.sleep(0.01)
    return not kind()


def test_stop_closes_the_answer_of_a_server_at_once():
    answer = Answer("một ")
    reader = Reader(answer)
    assert reader.get(timeout=5) == "một "
    start = time.monotonic()
    reader.stop()
    assert answer.closed.is_set() and gone(threads) and time.monotonic() - start < 1


def test_a_generator_is_closed_with_its_next_piece():
    closed = threading.Event()

    def source():
        try:
            for i in range(1000):
                yield f"{i} "
                time.sleep(0.02)
        finally:
            closed.set()

    reader = Reader(source())
    reader.get(timeout=5)
    reader.stop()
    assert closed.wait(1) and gone(threads)


def test_a_file_stays_open(tmp_path):
    (tmp_path / "a.txt").write_text("một\nhai\n" * 1000, encoding="utf-8")
    with open(tmp_path / "a.txt", encoding="utf-8") as file:
        reader = Reader(file)
        reader.get(timeout=5)
        reader.stop()
        assert gone(threads) and not file.closed


def test_a_context_manager_is_entered_and_left():
    class Manager:
        left = None

        def __enter__(self):
            return Answer("một ")

        def __exit__(self, *error):
            self.left = error

    manager = Manager()
    check(manager)
    reader = Reader(manager)
    assert reader.get(timeout=5) == "một "
    reader.stop()
    assert gone(threads) and manager.left is not None


def test_what_belongs_to_a_request_is_there_in_the_thread():
    import contextvars

    user = contextvars.ContextVar("user", default="")
    user.set("Lan")
    assert drain(Reader(user.get() for _ in range(1))) == ["Lan"]


def test_a_wait_can_be_interrupted_and_ends_in_time():
    import queue

    reader = Reader(Answer())
    start = time.monotonic()
    with pytest.raises(queue.Empty):
        reader.get(timeout=0.3)
    assert 0.25 < time.monotonic() - start < 1
    reader.stop()


def test_the_asynchronous_reader():
    closed = []

    async def source():
        try:
            yield "một "
            yield "hai "
            await asyncio.sleep(10)
        finally:
            closed.append(True)

    async def call():  # a client without its "await"
        return source()

    async def main():
        for text in (source(), call()):
            reader = AsyncReader(text)
            while reader.empty():
                await asyncio.sleep(0)
            assert reader.get() == "một "
            reader.stop()
            await asyncio.wait({reader.task}, timeout=1)
            assert reader.task.done() and closed.pop()

    asyncio.run(main())


def test_a_number_among_the_texts_is_a_mistake():
    """It would be missing in what is said, and nobody would know why."""
    import numpy as np

    for wrong in (25000, 2.5, True, b"5", ["a"], ("a", "b"), np.int64(5)):
        with pytest.raises(TypeError, match=f"in a piece of type {type(wrong).__name__}"):
            read_all(["Giá là ", wrong, " đồng."])
    assert read_all(["Giá là ", None, "", thing({"usage": 3}), "5 đồng."]) == "Giá là 5 đồng."


def test_messages_of_langgraph_come_with_what_is_known_about_them():
    chunk = thing({"type": "AIMessageChunk", "content": "Chào"})
    assert read_all([(chunk, {"langgraph_node": "agent"}), (thing({"type": "tool", "content": "42"}), {})]) == "Chào"


def test_a_source_without_an_end_is_not_read_to_its_end():
    read = []

    def endless():
        while True:
            read.append(1)
            yield "a" * (3 * LONGEST)

    reader = Reader(endless())
    assert soon(reader.full)
    time.sleep(0.05)
    assert len(read) * 3 * LONGEST <= AHEAD + 3 * LONGEST
    assert [len(reader.get()) for _ in range(9)] == [LONGEST] * 9 and soon(reader.full)
    reader.stop()
    assert gone(threads)


def test_the_connection_of_a_language_model_never_waits_for_the_voice():
    """It is read to its end although nobody has listened to a word of it yet: 40,000 characters, which take 45 minutes to say."""
    done = []

    def answer():
        yield from ["chào"] * 10_000
        done.append(True)

    reader = Reader(answer())
    assert soon(lambda: done) and gone(threads)
    assert "".join(iter(reader.get, None)) == "chào" * 10_000


ANSWERS = {
    "OpenAI chat": {"object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": "Chào bạn."}}]},
    "OpenAI chat, it refuses": {"choices": [{"message": {"role": "assistant", "content": None, "refusal": "Chào bạn."}}]},
    "OpenAI Responses": {"object": "response", "error": None, "output": [
        {"type": "reasoning", "summary": []}, {"type": "message", "content": [{"type": "output_text", "text": "Chào bạn."}]}]},
    "Anthropic": {"type": "message", "role": "assistant", "content": [{"type": "thinking", "thinking": "Hmm"}, {"type": "text", "text": "Chào bạn."}]},
    "Gemini": {"candidates": [{"content": {"parts": [{"text": "Hmm", "thought": True}, {"text": "Chào bạn."}]}}]},
    "Ollama": {"model": "m", "message": {"role": "assistant", "content": "Chào bạn."}, "done": True},
    "LangChain": {"type": "ai", "content": "Chào bạn."},
}


@pytest.mark.parametrize("name", ANSWERS)
def test_an_answer_that_is_complete(tts, name):
    """Somebody has forgotten ``stream=True``, or does not want it."""
    for answer in (ANSWERS[name], thing(ANSWERS[name])):
        assert answer_of(answer) == read_all(answer) == "Chào bạn."
    assert [w.text for w in tts.speak(answer).words] == ["Chào", "bạn."] and len(list(tts.stream(answer))) > 0


def test_what_only_looks_like_a_source():
    """The objects of many clients can be iterated, but that gives the names of their fields."""
    fields = type("Usage", (), {"model_dump": lambda self: {}, "__iter__": lambda self: iter([("tokens", 5)])})()
    with pytest.raises(TypeError, match=r"There is no text that ViVut knows in Usage.*stream=True"):
        check(fields)
    for source in ([], "a", iter("a"), {"a": 1}, 5, None, open):
        assert answer_of(source) is None
    with pytest.raises(RuntimeError, match="too many requests"):
        answer_of({"object": "response", "output": [], "error": {"message": "too many requests"}})
