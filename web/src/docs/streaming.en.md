---
title: Streaming from an LLM
description: Pass the text stream of OpenAI, Gemini, Anthropic, Ollama or the Vercel AI SDK directly to ViVút to create speech while the LLM is still answering.
---
# Streaming from an LLM

ViVút accepts the text stream of a large language model (LLM) directly and creates audio while the LLM is still answering. Pass the stream object of the library to `tts.stream()` as it is. There is no need to split sentences or buffer text.

ViVút reads a word once it has enough of the text that follows, so the intonation is the same as for a complete sentence. When the LLM answers more slowly than the voice reads, ViVút pauses at the end of a phrase.

In the examples, `MODEL` is the name of the LLM to use and `speaker` is the audio device, see [Playing audio in Python](#speaker).

## OpenAI {#openai}

{{tabs:Python=llm_openai.py|JavaScript=llm_openai.js}}

With the Responses API:

{{example:llm_responses.py}}

## Gemini {#gemini}

{{tabs:Python=llm_gemini.py|JavaScript=llm_gemini.js}}

## Anthropic {#anthropic}

{{tabs:Python=llm_anthropic.py|JavaScript=llm_anthropic.js}}

## Vercel AI SDK {#ai-sdk}

Pass the result of `streamText`. Do not pass its `textStream` alone, because `textStream` does not report errors of the LLM.

{{example:llm_ai_sdk.js}}

## Ollama, vLLM and other text sources {#local}

Ollama, llama.cpp, vLLM and LM Studio have an OpenAI-compatible API:

{{example:llm_local.py}}

The Python package also accepts the streams of LangChain, LangGraph (`stream_mode="messages"`), LlamaIndex, Mistral, Cohere and Amazon Bedrock. The JavaScript package also accepts the streams of LangChain and LangGraph (`streamMode: "messages"`).

`stream` also accepts any iterable of strings, for example a generator:

{{example:strings.py}}

## Browser {#browser}

Pass `fetch(…)` directly to `play`, without `await`. On iPhones, Safari only allows audio to start during the tap, so `play` has to be called before waiting for the answer.

ViVút reads plain text, the server-sent events of the providers and the JSON Lines of Ollama.

{{example:llm_browser.js}}

## asyncio {#async}

Use `astream` with an asynchronous client:

{{example:llm_async.py}}

## Stop when the user interrupts {#stop}

`stop` ends the audio and closes the stream of the LLM. `words` tells which words the user has heard:

{{example:stop.js}}

In Python, leave the `for` loop to stop.

## Prompt for answers that are read aloud {#prompt}

The light edition reads Vietnamese only, and long answers full of lists do not work well as speech. Add this to the system prompt:

```text
Answer in Vietnamese. Your answer will be read aloud, so write short sentences, as in a conversation.
Begin with a very short one. No tables, lists, LaTeX formulas or emoji.
Where it really fits, you may write [cười] (a laugh) or [thở dài] (a sigh).
```

When the LLM pauses, for example to call a tool, ViVút reads a sentence with final punctuation after about 0.4 seconds of silence. The last word of a sentence without final punctuation is read after 1.4 to 2 seconds. A number at the end of the text is read after 5 seconds, because the rest of the number may still arrive. It is best to ask the LLM to finish its sentence with a full stop, and not with a number, before it calls a tool.

In a stream, ViVút skips Markdown marks, HTML tags, code blocks, URLs and emoji. LaTeX formulas are read sign by sign. When `text` is a string, URLs and formulas are read in words.

## Playing audio in Python {#speaker}

`stream` returns `float32` arrays with 24,000 samples per second and one channel. Play them with the package `sounddevice`:

```python
import sounddevice

speaker = sounddevice.OutputStream(samplerate=24000, channels=1)
speaker.start()
```

`speaker.write` waits while the buffer of the audio device is full, so the loop runs at the speed of playback.
