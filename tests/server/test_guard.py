"""Who may come in, with which key, from which page; and what the log says about it."""
from __future__ import annotations

import http.client
import logging
import socket
import time

import pytest

SPEECH, CLOUD, GEMINI = "/v1/audio/speech", "/v1/text:synthesize", "/v1beta/models/vivut-1.0:generateContent"
SECRET = "Mật khẩu của tôi là hoa hướng dương"


@pytest.fixture(scope="module")
def locked(serve):
    with serve(api_key="geheim") as running:
        yield running


def test_the_key_of_every_service(locked):
    for path, headers in ((SPEECH, {"authorization": "Bearer geheim"}), (SPEECH, {"api_key": "geheim"}), (CLOUD, {"x_goog_api_key": "geheim"}),
                          (CLOUD, {"authorization": "Bearer geheim"}), (GEMINI, {"x_goog_api_key": "geheim"}), (f"{GEMINI}?key=geheim", {}), (f"{CLOUD}?key=geheim", {})):
        assert locked.ask(path, {}, **headers).status == 400, path  # the key is right, the empty request is not
    assert locked.ask("/v1/models", authorization="bearer geheim").status == 200


@pytest.mark.parametrize("headers", [{}, {"authorization": "Bearer falsch"}, {"authorization": "Bearer "}, {"authorization": "Basic geheim"},
                                     {"x_goog_api_key": "geheim2"}, {"x_goog_api_key": "\u00fc".encode().decode("latin-1")}])
def test_no_key_and_wrong_keys(locked, headers):
    known = any(v.split()[-1:] not in ([], ["Bearer"]) and not v.startswith("Basic") for v in headers.values())
    answer = locked.ask(SPEECH, {}, **headers)
    assert answer.status == 401 and answer.json["error"]["code"] == ("invalid_api_key" if known else None)
    answer = locked.ask(CLOUD, {}, **headers)
    assert (answer.status, answer.json["error"]["status"]) == ((400, "INVALID_ARGUMENT") if known else (403, "PERMISSION_DENIED"))
    assert locked.ask("/v1beta/interactions", {}, **headers).json["error"]["code"] == "authentication"
    assert "geheim" not in str(answer.json)


def test_what_needs_no_key(locked):
    for path in ("/", "/health", "/openapi.json", "/v1/audio/voices"):
        assert locked.ask(path).status == 200
    assert locked.ask("/v1/voices").status == 403


def test_pages_of_other_sites(server):
    for headers in ({"origin": "https://example.com"}, {"origin": "null"}, {"origin": "http://127.0.0.1:1"}):
        answer = server.ask(SPEECH, {}, **headers)
        assert answer.status == 403 and "--cors" in answer.json["error"]["message"] and "access-control-allow-origin" not in answer.headers
    assert server.ask("/health", origin=f"http://127.0.0.1:{server.port}").status == 200  # our own page
    assert server.ask(SPEECH, method="OPTIONS", origin="https://example.com", access_control_request_method="POST").status == 403


def test_other_names_for_this_computer(server):
    """A page can make the name of its own site point here; the browser then thinks that both are one."""
    assert server.ask("/health", host="evil.example:80").status == 403
    for host in ("localhost", f"127.0.0.1:{server.port}", "[::1]:5"):
        assert server.ask("/health", host=host).status == 200


@pytest.mark.parametrize("origin", ["http://[", "http://", "://", "http://a b", "javascript:alert(1)", "http://" + "a/" * 2000, "%", "http://a:b", "http://a:123456", "http://localhost\\@evil.example"])
def test_broken_origins(server, origin):
    answer = server.ask("/v1/models", origin=origin)
    assert answer.status == 403 and "--cors" not in answer.json["error"]["message"]


def test_behind_a_proxy(serve):
    """Some proxies pass on the name that the visitor used, others the one under which they know the server."""
    public, inner = {"host": "voice.example.com"}, {}
    page = {"origin": "https://voice.example.com"}
    with serve(hosts=("https://Voice.example.com/",)) as server:
        for headers in (public, {"host": "VOICE.example.com:443"}, {**public, **page}, {**inner, **page}, inner):
            assert server.ask("/v1/models", **headers).status == 200, headers
        for headers in ({"host": "voice.example.com.evil.example"}, {"host": "example.com"}, {**public, "origin": "https://evil.example"}):
            assert server.ask("/v1/models", **headers).status == 403, headers
    with serve() as server:
        answer = server.ask("/v1/models", **public)
        assert answer.status == 403 and "'voice.example.com' is another name" in answer.json["error"]["message"] and "--allow-host" in answer.json["error"]["message"]
    with serve(host="0.0.0.0", hosts=("voice.example.com",)) as server:  # then it is a rule for all
        assert [server.ask("/v1/models", host=h).status for h in ("voice.example.com", "evil.example")] == [200, 403]


def test_allowed_pages(serve):
    with serve(cors=("https://example.com",), api_key="geheim") as server:
        asked = server.ask(SPEECH, method="OPTIONS", origin="https://example.com", access_control_request_method="POST",
                           access_control_request_headers="authorization,content-type,x-stainless-os")
        assert asked.status == 204 and asked.headers["access-control-allow-origin"] == "https://example.com"
        assert asked.headers["access-control-allow-headers"] == "authorization,content-type,x-stainless-os" and "POST" in asked.headers["access-control-allow-methods"]
        answer = server.ask("/v1/models", origin="https://example.com", authorization="Bearer geheim")
        assert answer.status == 200 and answer.headers["access-control-allow-origin"] == "https://example.com" and "origin" in answer.headers["vary"].lower()
        assert server.ask("/v1/models", origin="https://example.org", authorization="Bearer geheim").status == 403
    with serve(cors=("https://a.example/", "https://b.example,https://C.example")) as server:  # as people write it
        for site in ("https://a.example", "https://b.example", "https://c.example"):
            assert server.ask("/v1/models", origin=site).headers["access-control-allow-origin"] == site
    with serve(cors=("*",)) as server:
        assert server.ask("/v1/models", origin="https://anybody.example").headers["access-control-allow-origin"] == "*"


def test_every_name(serve):
    with serve(hosts=("*",)) as server:
        assert server.ask("/v1/models", host="any.example").status == 200
        assert server.ask("/v1/models", host="any.example", origin="https://other.example").status == 403


def test_compressed_requests(server):
    answer = server.ask(SPEECH, b"\x1f\x8b\x08\x00", content_encoding="gzip")
    assert answer.status == 400 and "gzip" in answer.json["error"]["message"]


def test_idle_connections_make_room(serve, monkeypatch):
    """Many that are open and say nothing: the oldest go first, and whoever has something to say is served."""
    from vivut.server.protocol import PatientProtocol

    monkeypatch.setattr(PatientProtocol, "MANY", 40)
    monkeypatch.setattr(PatientProtocol, "JUST_NOW", 0.0)
    with serve() as server:
        busy = http.client.HTTPConnection("127.0.0.1", server.port, timeout=30)
        busy.request("POST", SPEECH, b'{"model": "tts-1", "voice": "nova", "input": "Xin ch\xc3\xa0o. ' + b"M\xe1\xbb\x99t hai ba. " * 100 + b'", "response_format": "pcm"}',
                     {"content-type": "application/json"})
        answer = busy.getresponse()
        idle = [http.client.HTTPConnection("127.0.0.1", server.port, timeout=30) for _ in range(120)]
        for i, connection in enumerate(idle):
            connection.connect()
            if i % 2:  # half of them have asked something before
                connection.request("GET", "/health")
                assert connection.getresponse().read()
        assert server.health()["status"] == "ok"
        assert len(answer.read()) > 1_000_000  # nobody who is being served is thrown out
        gone = 0
        for connection in idle:
            connection.sock.setblocking(False)
            try:
                gone += connection.sock.recv(1) == b""
            except BlockingIOError:
                pass
            except OSError:
                gone += 1
        assert 75 <= gone < 120


def test_errors_in_the_words_of_each_service(server):
    assert set(server.ask("/v1/audio/nothing", {}).json["error"]) == {"message", "type", "param", "code"}
    assert server.ask("/v1beta1/nothing").json["error"]["status"] == "NOT_FOUND"
    assert server.ask("/v1beta/interactions/1").json["error"]["code"] == "not_found"
    assert set(server.ask("/nothing").json["error"]) == {"code", "message"} and server.ask("/v1/normalize").status == 405


def test_a_refusal_does_not_break_the_connection(locked):
    """The answer comes although nobody wanted the request, also when it takes a while to arrive."""
    for path, status in ((SPEECH, 401), ("/v1/nothing", 401), ("/health", 405)):
        connection = http.client.HTTPConnection("127.0.0.1", locked.port, timeout=10)

        def slowly():
            for _ in range(10):
                time.sleep(0.02)
                yield b"x" * 100_000

        connection.request("POST", path, slowly(), {"content-type": "application/json", "connection": "close"}, encode_chunked=True)
        assert connection.getresponse().status == status
        connection.close()


def test_huge_and_slow_requests(serve, until):
    with serve(max_body=2000, slow=0.4) as server:
        for path, status in ((SPEECH, 413), (CLOUD, 400), ("/v1/normalize", 413)):
            assert server.ask(path, b"x" * 3000).status == status
        connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)  # says nothing about its size
        connection.request("POST", SPEECH, iter([b"x" * 1500, b"x" * 1500]), {"content-type": "application/json"}, encode_chunked=True)
        assert connection.getresponse().status == 413
        for head in (b"", b"POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\n",
                     b"POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\nContent-Length: 50\r\n\r\n{"):
            with socket.create_connection(("127.0.0.1", server.port), timeout=5) as s:
                s.sendall(head)
                began, answer = time.monotonic(), b""
                while data := s.recv(4096):
                    answer += data
                assert 0.3 < time.monotonic() - began < 10 and (b" 408 " in answer) == head.endswith(b"{")
        assert until(lambda: server.health()["speaking"] == 0)


def test_the_log(serve, caplog):
    """One line for each request. No text, no key, no address of anybody."""
    with caplog.at_level(logging.INFO, "vivut.server"), serve(api_key="geheim") as server:
        server.ask(f"{CLOUD}?key=geheim", {"input": {"text": SECRET}, "voice": {}, "audioConfig": {"audioEncoding": "MP3"}})
        server.ask(SPEECH, {"model": "tts-1", "voice": SECRET, "input": SECRET}, authorization="Bearer geheim")
        server.ask(SPEECH, {"model": "tts-1", "voice": "nova", "input": SECRET, SECRET: 1}, authorization="Bearer falsch")
        server.ask("/v1/normalize?key=geheim", {"text": SECRET})
    lines = [r.getMessage() for r in caplog.records if r.name == "vivut.server"]
    assert len(lines) == 4 and [line.split()[2] for line in lines] == ["200", "400", "401", "200"]
    assert not any(word in "\n".join(lines) for word in ("geheim", "falsch", "hoa", "127.0.0.1"))


def test_errors_inside_are_logged_without_texts(serve, caplog, monkeypatch):
    with serve() as server:
        def broken(*_, **__):
            raise RuntimeError(f"cannot say {SECRET}")

        monkeypatch.setattr(server.service.speaker, "say", broken)
        answer = server.ask(SPEECH, {"model": "tts-1", "voice": "nova", "input": SECRET})
        assert answer.status == 500 and answer.json["error"]["type"] == "server_error" and "hoa" not in str(answer.json)
        assert server.ask(CLOUD, {"input": {"text": SECRET}, "audioConfig": {"audioEncoding": "MP3"}}).json["error"]["status"] == "INTERNAL"
    assert "RuntimeError" in caplog.text and "broken" in caplog.text and "hoa" not in caplog.text


def test_our_own_addresses(server):
    health = server.health()
    assert health["status"] == "ok" and health["model"] == "vivut-1.0" and health["speaking"] == 0
    from vivut import normalize

    text = "Giá 1,5tr/tháng, hẹn 7h30"
    assert server.ask("/v1/normalize", {"text": text}).json == {"normalized": normalize(text)}
    for body in ({}, {"text": 5}, {"text": "a" * 20_001}):
        assert server.ask("/v1/normalize", body).status == 400
