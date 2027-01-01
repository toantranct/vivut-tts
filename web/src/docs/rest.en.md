---
title: REST API
description: The ViVút server offers a Vietnamese text-to-speech API that is compatible with OpenAI, Google Cloud Text-to-Speech and Gemini, with a WebSocket for streaming. Endpoints, parameters, formats and errors.
---
# REST API

The ViVút server turns Vietnamese text into speech over HTTP and WebSocket. The API is compatible with OpenAI, Google Cloud Text-to-Speech and Gemini, so existing programs and libraries can be used with it.

## Start the server {#start}

```sh
pip install "vivut[server]"
vivut serve
```

The server runs at `http://127.0.0.1:8040` and only accepts requests from the same computer by default. To open it to other machines, set an API key or run several processes, see [Deploying the server](/docs/server/). To read English as well, run `vivut serve --edition pro`, see [ViVút Pro](/docs/pro/#server).

## Endpoints {#endpoints}

| Endpoint | Description |
|---|---|
| `POST /v1/audio/speech` | Create speech, compatible with OpenAI |
| `GET /v1/models`, `GET /v1/audio/voices` | List models, list voices |
| `POST /v1/text:synthesize` | Create speech, compatible with Google Cloud (`v1` and `v1beta1`) |
| `GET /v1/voices` | List voices in the format of Google Cloud |
| `POST /v1beta/models/{model}:generateContent` | Create speech, compatible with Gemini |
| `POST /v1beta/models/{model}:streamGenerateContent` | The same, returning audio in chunks |
| `WebSocket /v1/stream` | Send text and receive audio at the same time, in chunks |
| `POST /v1/normalize` | Show the text after normalization |
| `GET /health` | Check whether the server is ready |
| `GET /` | Page to try the server |
| `GET /openapi.json` | OpenAPI description |

## OpenAI-compatible API {#openai}

Use the OpenAI library and set `base_url` to the address of the ViVút server:

{{tabs}}
#### Python

{{example:openai_client.py}}

#### JavaScript

{{example:openai_client.js}}

#### curl

{{example:start.sh}}

#### PowerShell

{{example:start.ps1}}
{{/tabs}}

| Parameter | Required | Description |
|---|---|---|
| `model` | yes | `vivut-1.0`, with ViVút Pro `vivut-pro-1.0`. OpenAI model names such as `tts-1` and `gpt-4o-mini-tts` are accepted too |
| `input` | yes | Text to read, at most 4,096 characters. Change the limit with the environment variable `VIVUT_MAX_CHARS` |
| `voice` | yes | `mai-anh`, `duc-tri`, `kim-thanh`, `adam` or [an OpenAI voice name](/docs/openai/#same). ViVút Pro has [four other voices](/docs/pro/#voices) |
| `response_format` | no | `mp3` (default), `opus`, `aac`, `flac`, `wav`, `pcm`. AAC needs `pip install "vivut[aac]"` |
| `speed` | no | From 0.25 to 4. Default 1 |
| `stream_format` | no | `audio` (default) or `sse` |
| `seed`, `pace`, `liveliness` | no | ViVút Pro only, see [Parameters](/docs/pro/#options) |

The server returns audio as soon as the first chunk is ready. It does not wait for the whole text.

If you use OpenAI's service today, see [Migrating from OpenAI](/docs/openai/) for what is the same and what differs.

**Windows:** `curl` does not send Vietnamese characters as UTF-8. Use the PowerShell command above, or save the JSON to a file and use `--data-binary @request.json`.

## Google Cloud-compatible API {#google-cloud}

{{example:google_cloud.sh}}

With the library `google-cloud-texttospeech`, set the REST transport and any key besides the server address. By default the library uses gRPC and asks for Google credentials:

```python
from google.cloud.texttospeech import TextToSpeechClient

client = TextToSpeechClient(
    transport="rest",
    client_options={"api_endpoint": "http://127.0.0.1:8040", "api_key": "none"},
)
```

| Parameter | Description |
|---|---|
| `voice.name` | `vi-VN-ViVut-mai-anh`, `vi-VN-ViVut-adam` and so on select a ViVút voice. Google voice names such as `vi-VN-Wavenet-A` are mapped to the closest voice |
| `audioConfig.audioEncoding` | `LINEAR16`, `MP3`, `OGG_OPUS`, `MULAW`, `ALAW`, `PCM` |
| `audioConfig.speakingRate`, `pitch`, `volumeGainDb`, `sampleRateHertz` | Speed, pitch, volume, sample rate |
| `input.ssml` | Supports `<break>`, `<say-as>`, `<sub>`, `<prosody>`, `<emphasis>`, `<p>`, `<s>`, `<voice>`, `<mark>`. For `<audio>`, the server does not download the file and reads the text inside instead |
| `enableTimePointing` | With `v1beta1`. The value `["SSML_MARK"]` returns the time of every `<mark>` |

## Gemini-compatible API {#gemini}

{{example:gemini_tts.py}}

`generateContent` returns a WAV file. `streamGenerateContent` and older Gemini models return 16-bit PCM at 24 kHz without a file header.

## WebSocket {#websocket}

Use the WebSocket when text arrives gradually, for example from a language model, a phone app or a call centre. One connection can be used for many utterances.

{{tabs:Python=websocket.py|JavaScript=websocket.js}}

### Messages you send

| Message | Description |
|---|---|
| `{"type": "start", "voice": "adam", …}` | Start an utterance with its own settings: `voice`, `speed`, `pitch`, `format`, `sample_rate`, with ViVút Pro also `seed`, `pace`, `liveliness`. Optional |
| `{"type": "text", "text": "…"}` | The next part of the text |
| `{"type": "flush"}` | Read everything sent so far without waiting for more text |
| `{"type": "end"}` | End of the text of this utterance |
| `{"type": "cancel"}` | Stop reading |

### Messages you receive

| Message | Description |
|---|---|
| `{"type": "ready", …}` | The connection is ready |
| `{"type": "start", "id": "1", …}` | An utterance starts, with format, sample rate and voice |
| Binary data | Audio |
| `{"type": "end", "id": "1", "seconds": 2.2}` | The utterance has ended, with its duration |
| `{"type": "cancelled", "heard": "…"}` | Reading has stopped. `heard` is the text the listener has heard, for the conversation history |
| `{"type": "error", "message": "…"}` | The request was wrong. The connection stays open |

The default format is `pcm` (16 bit, 24 kHz). For telephone systems, use `mulaw` or `alaw` at 8,000 Hz.

## Error codes {#errors}

Errors follow the format of each service, so the OpenAI and Google libraries can handle them.

| Code | Cause |
|---|---|
| 400 | Invalid request: missing parameter, unknown voice, text too long, or more than 64 MB of audio without streaming. The message names the cause |
| 401 | Missing or wrong API key. The Google-compatible API returns 403 for a missing key and 400 for a wrong one |
| 403 | The request comes from a website that is not allowed by `--cors`, or uses a host name that is not declared with `--allow-host` |
| 404 | There is no such endpoint or model |
| 405 | Wrong HTTP method |
| 408 | The server did not receive the whole request within 10 seconds |
| 413 | The request is larger than 1 MB. The Google-compatible API returns 400 |
| 429 | The server is overloaded. The `Retry-After` header gives the number of seconds to wait |
| 500 | Error of the server |
| 503 | The server is shutting down or has too many connections |
