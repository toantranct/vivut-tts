# The server: `vivut serve`

For programs in other languages, and for programs that already use the speech API of OpenAI, Google Cloud or Gemini. It is part of the Python package.

```sh
pip install "vivut[server]"
vivut serve
```

It listens on http://127.0.0.1:8040 and only accepts requests from the same computer. `GET /openapi.json` describes the API.

A program that uses OpenAI's library only needs another address. Its models (`tts-1`, `gpt-4o-mini-tts`) and voices (`alloy`, `nova`, ...) are accepted, too:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8040/v1", api_key="none")
speech = client.audio.speech.create(model="vivut-1.0", voice="mai-anh", input="Xin chào!")
speech.write_to_file("chao.mp3")
```

With plain HTTP:

```sh
curl http://127.0.0.1:8040/v1/audio/speech -H "Content-Type: application/json" -d '{"model": "vivut-1.0", "voice": "adam", "input": "Xin chào!", "response_format": "wav"}' -o chao.wav
```

On Windows, `curl` does not send Vietnamese letters as UTF-8. Save the JSON as a file and use `--data-binary @request.json`.

- Formats: `mp3` (default), `opus`, `flac`, `wav`, `pcm`; `aac` with `pip install "vivut[aac]"`.
- A text has 4,096 characters at most; `--max-chars` changes that.
- Google Cloud: `POST /v1/text:synthesize`. Gemini: `POST /v1beta/models/{model}:generateContent`.
- Text that comes bit by bit, as from an LLM: the WebSocket `/v1/stream`.
- To accept other computers: set `VIVUT_API_KEY`, start with `--host 0.0.0.0`, and put a proxy with HTTPS in front.

All endpoints, arguments and errors: https://vivut.org/en/docs/rest/
