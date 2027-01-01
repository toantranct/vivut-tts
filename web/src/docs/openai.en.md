---
title: Migrating from OpenAI
description: OpenAI shuts down tts-1, tts-1-hd and gpt-4o-mini-tts on 6 January 2027. Run the ViVút server and change base_url to keep programs that read Vietnamese working.
---
# Migrating from OpenAI

The ViVút server accepts the same requests as OpenAI's `/v1/audio/speech` endpoint. A program that reads Vietnamese through OpenAI's API only needs a different `base_url`.

OpenAI will shut down the models `tts-1`, `tts-1-hd` and `gpt-4o-mini-tts` on **6 January 2027**. The light edition of ViVút reads **Vietnamese only**, [ViVút Pro](/docs/pro/#server) reads **Vietnamese and English**. ViVút cannot replace these models for other languages.

## Change the server address {#switch}

Install and start the ViVút server:

```sh
pip install "vivut[server]"
vivut serve
```

Change `base_url` in the program:

{{tabs:Python=openai_client.py|JavaScript=openai_client.js}}

The OpenAI library also reads the address from an environment variable, without a change to the code:

```sh
OPENAI_BASE_URL=http://127.0.0.1:8040/v1
```

This variable applies to all calls to OpenAI. Use it only if the program calls no other OpenAI API.

## Parameters and voices {#same}

| Parameter | Supported by ViVút |
|---|---|
| `model` | `vivut-1.0`, with ViVút Pro `vivut-pro-1.0`. `tts-1`, `tts-1-hd` and `gpt-4o-mini-tts` are accepted too |
| `input` | Vietnamese text, with ViVút Pro also English, at most 4,096 characters |
| `voice` | A ViVút voice, or an OpenAI voice name as in the table below |
| `response_format` | `mp3`, `opus`, `aac`, `flac`, `wav`, `pcm`. AAC needs `pip install "vivut[aac]"` |
| `speed` | From 0.25 to 4 |
| `stream_format` | `audio`, `sse` |
| `instructions` | Can only change the speed and the mood (experimental). Requests for an accent, an age or a whisper have no effect |

OpenAI voice names are mapped to ViVút voices:

| OpenAI voice | Voice of the light edition | Voice of ViVút Pro |
|---|---|---|
| `alloy`, `marin`, `nova` | Mai Anh, female, North | Bảo Trang, female, North |
| `coral`, `sage`, `shimmer` | Kim Thanh, female, South | Kim Oanh, female, South |
| `ash`, `cedar`, `onyx` | Đức Trí, male, North | Tiến Đạt, male, North |
| `ballad`, `echo`, `fable`, `verse` | Adam, male, South | Gia Huy, male, South |

OpenAI does not publish the gender of its voices. The table is our own impression.

## Differences {#different}

| Topic | With ViVút |
|---|---|
| Language | The light edition reads Vietnamese only, and English words in a sentence approximately. ViVút Pro reads Vietnamese and English |
| Voices | Different from OpenAI's voices. [Listen to them](/docs/voices/) before you migrate |
| Cost, data | No price per character. The text does not leave your server |
| Operation | You run the server yourself, see [Deploying the server](/docs/server/) |

The server also has APIs that are compatible with [Google Cloud Text-to-Speech](/docs/rest/#google-cloud) and [Gemini](/docs/rest/#gemini).

## Notice from OpenAI {#notice}

The following is taken from [OpenAI's page of deprecations](https://developers.openai.com/api/docs/deprecations), read on 24 December 2026. Check the original page before you decide.

- `tts-1`, `tts-1-hd`, `gpt-4o-mini-tts` and the dated versions of `gpt-4o-mini-tts` shut down on 6 January 2027.
- The recommended replacement is `gpt-realtime-2.1-mini`. It runs on the Realtime API, not on `/v1/audio/speech`.
- The page does not say whether the endpoint `/v1/audio/speech` itself shuts down.
