"""The page at / and the description at /openapi.json: complete, in both languages, and true."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import vivut.server
from vivut.server.app import ROUTES

PAGE = Path(vivut.server.__file__).with_name("page.html").read_text(encoding="utf-8")


def text_of(html: str) -> str:
    return re.sub(r"<[^>]+>", " ", re.sub(r"<(script|style|textarea).*?</\1>", "", html, flags=re.S))


def test_both_languages(server):
    pages = {lang: server.ask(f"/?lang={lang}").body.decode() for lang in ("vi", "en")}
    assert pages["vi"] != pages["en"] and "đang chạy" in pages["vi"] and "is running" in pages["en"]
    for lang, page in pages.items():
        assert f'<html lang="{lang}">' in page
        assert not re.search(r"\[\[|\]\]|\{\{(data|version)\}\}", re.sub(r"<script>.*?</script>", "", page, flags=re.S))
    assert server.ask("/", accept_language="en-GB,en;q=0.9").body.decode() == pages["en"]
    assert server.ask("/", accept_language="vi-VN,vi;q=0.9,en;q=0.8").body.decode() == pages["vi"] == server.ask("/").body.decode()
    assert not re.search("[ạảấầẩẫậắằẳẵặẹẻẽếềểễệịỉọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹđ]", re.sub(r"giọng buồn|Tiếng Việt|Xin chào.*?!|Chào bạn.*?đến\.|Giá 1,5tr", "", text_of(pages["en"])))


def test_the_page_needs_nothing_from_elsewhere(server):
    page = server.ask("/")
    policy = page.headers["content-security-policy"]
    assert policy.startswith("default-src 'none'") and "http" not in policy and "frame-ancestors 'none'" in policy
    assert not re.search(r'(?:src|href)="(?:https?:)?//(?!vivut\.org)', page.body.decode())


def test_data_of_the_page(server, serve):
    data = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', server.ask("/").body.decode())[1])
    assert [v["id"] for v in data["voices"]] == ["mai-anh", "duc-tri", "kim-thanh", "adam"] and not data["key"]
    assert "nova" in data["voices"][0]["names"][0] and "Kore" in data["voices"][0]["names"][1]
    with serve(api_key="geheim") as locked:
        page = locked.ask("/").body.decode()
        assert '"key": true' in page and "geheim" not in page


def test_every_address_is_on_the_page_and_in_the_description(server):
    described = server.ask("/openapi.json").json
    assert described["openapi"].startswith("3.1") and described["info"]["version"]
    paths = {path.replace("{method}", method) for _, path, _ in ROUTES for method in ("generateContent", "streamGenerateContent")
             if not path.startswith("/v1/models/{model}:")} | {"/v1/stream"}
    assert set(described["paths"]) == paths
    words = text_of(PAGE)
    for path in paths - {"/", "/v1beta/models/{model}", "/v1beta/models/{model}:streamGenerateContent"}:
        assert path in words, path
    # Everything that is pointed to exists.
    for name in re.findall(r'"#/components/schemas/(\w+)"', json.dumps(described)):
        assert name in described["components"]["schemas"]


def test_json_says_that_it_is_utf8(server):
    """Otherwise Windows PowerShell 5 shows "giÃ¡" for "giá"."""
    asked = [("/health", None), ("/v1/models", None), ("/v1/voices", None), ("/v1beta/models", None), ("/openapi.json", None), ("/v1/normalize", {"text": "Giá"}),
             ("/v1/normalize", {}), ("/v1/audio/speech", {}), ("/v1/text:synthesize", {}), ("/v1beta/interactions", {}), ("/nothing", None),
             ("/v1beta/interactions", {"model": "vivut-1.0", "input": "Xin chào."}), ("/v1/text:synthesize", {"input": {"text": "a"}, "voice": {"languageCode": "vi-VN"}, "audioConfig": {"audioEncoding": "MP3"}})]
    for path, body in asked:
        assert server.ask(path, body).headers["content-type"].lower() == "application/json; charset=utf-8", path


def test_every_example_of_the_description_works(server):
    done = 0
    for path, operations in server.ask("/openapi.json").json["paths"].items():
        for method, about in operations.items():
            if path == "/v1/stream":
                continue
            for p in about.get("parameters", ()):
                if p["in"] == "path":
                    path = path.replace(f"{{{p['name']}}}", p["example"])
            body = about["requestBody"]["content"]["application/json"]["example"] if method == "post" else None
            answer = server.ask(path, body)
            assert answer.status == 200, (path, answer.body[:300])
            kinds = {k.split(";")[0] for k in about["responses"]["200"]["content"]}
            assert answer.headers["content-type"].split(";")[0] in kinds, path
            done += 1
    assert done == 19


@pytest.mark.parametrize("name", re.findall(r'data-name="([^"]+)"', PAGE))
def test_examples_show_this_address(name):
    code = re.search(rf'data-name="{re.escape(name)}"><pre><code[^>]*>(.*?)</code>', PAGE, re.S)[1]
    assert re.search(r"\{\{(url|host|ws)\}\}", code)
