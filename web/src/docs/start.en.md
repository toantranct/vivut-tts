---
title: Quick start
description: Install ViVút and create Vietnamese speech with Python, the command line, JavaScript or a REST API. The model is inside the package and runs on the CPU.
---
# Quick start

ViVút turns Vietnamese text into speech on the CPU of your own computer. The model is inside the package. It needs no API key, no GPU and no network at run time.

The light edition, which is the default, reads Vietnamese only, and English words in a sentence approximately. For text with English in it, use the second edition, [ViVút Pro](/docs/pro/).

Listen: [Chào bạn, mình đang nói ngay trong trình duyệt của bạn.](say:) (“Hello, I am speaking right inside your browser.”)

## Python {#python}

```sh
pip install vivut
```

Requires Python 3.10 or later on [Windows, macOS or Linux](/docs/devices/#python). The model is part of the package; its files alone are on [Hugging Face]({{model}}).

{{example:start.py}}

`speak` returns an `Audio` object. Call `audio.play()` to play it. In a Jupyter notebook, put `audio` on the last line of a cell to show a player.

`save` chooses the format by the file extension. MP3, FLAC, OGG and Opus need `pip install "vivut[audio]"`.

For long texts, use `stream` to receive the audio in chunks. The first chunk is ready after a few milliseconds:

{{example:stream.py}}

Create one `ViVut` object and share it across the whole program, including threads and asyncio tasks.

## Command line {#command-line}

The Python package installs the command `vivut`:

```sh
vivut "Xin chào!"                                 # play it
vivut "Xin chào!" -o chao.wav --voice adam        # write a file
vivut - -o truyen.wav < truyen.txt                # read the text in a file
vivut normalize "Giá 1,5tr/tháng"                 # show the text after normalization
```

PowerShell does not support `<`. Use these two commands to read a file:

```powershell
$OutputEncoding = [Text.UTF8Encoding]::new()
Get-Content -Encoding utf8 truyen.txt | vivut - -o truyen.wav
```

To play while the audio is still being created, macOS needs `pip install "vivut[play]"`. Linux needs it only without `aplay`, `paplay` or `ffplay`. Windows needs nothing more.

`vivut --help` lists all options.

The npm package has a `vivut` command, too, for computers without Python. It plays the audio or writes a WAV file:

```sh
npx vivut "Xin chào!" -o chao.wav
```

## JavaScript in the browser {#javascript}

This HTML page needs no build tool:

{{example:page.html}}

Browsers play audio only after a click, a tap or a key press, so call `play` in the event handler of a button. In the example, the model starts to load when the page opens. If the user clicks before it is loaded, the audio plays as soon as loading has finished.

With Vite, webpack or Next.js, install the package from npm:

```sh
npm install vivut
```

{{example:start.js}}

These tools bundle the data files of ViVút automatically. With esbuild, copy the folder `node_modules/vivut/src` into your site and pass its path as `baseUrl`.

### Loading options {#load}

On the first visit, the browser downloads ViVút ({{web_mb}} MB including the scripts). `ViVut.load` takes the default voice, the location of the data files and a progress callback:

{{example:load.js}}

### Content-Security-Policy {#csp}

ViVút computes in a Worker, so it does not block the page. If the page has a Content-Security-Policy, allow:

```http
script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; connect-src 'self'
```

### iPhones in silent mode {#iphone}

When an iPhone is in silent mode, Safari mutes Web Audio, the API that ViVút uses to play audio ([WebKit 237322](https://bugs.webkit.org/show_bug.cgi?id=237322)). From iOS 17, set `navigator.audioSession.type` to `playback` to play anyway. Do not set it on a page that uses the microphone, because the recording would stop.

{{example:iphone.js}}

### Chrome extensions {#chrome-extension}

ViVút runs in extensions with Manifest V3. Copy the folder `node_modules/vivut/src` into the extension and name it `vivut`. Example of a `manifest.json`:

```json
{
  "manifest_version": 3,
  "name": "Đọc trang web",
  "version": "1.0",
  "action": { "default_popup": "popup.html" },
  "content_security_policy": {
    "extension_pages": "script-src 'self' 'wasm-unsafe-eval'"
  },
  "content_scripts": [
    { "matches": ["https://example.org/*"], "js": ["content.js"] }
  ],
  "web_accessible_resources": [
    { "resources": ["vivut/*"], "matches": ["https://example.org/*"] }
  ]
}
```

| Where the code runs | Setup |
|---|---|
| Popup and other pages of the extension | Import `./vivut/index.js`. Without `'wasm-unsafe-eval'` in the manifest, ViVút uses plain JavaScript, which is more than ten times slower |
| Content script, in the pages of other sites | List `vivut/*` in `web_accessible_resources` and load the package with `await import(chrome.runtime.getURL('vivut/index.js'))` |
| Service worker | Bundle the code into one file, for example with esbuild, because service workers do not allow `import()`. Call `ViVut.load` in an event listener such as `chrome.runtime.onMessage`, with `chrome.runtime.getURL('vivut/')` as `baseUrl`. `speak` and `stream` work there, `play` does not |

## Node.js, Deno, Bun {#node}

Install the package `vivut` from npm. `speak` returns the whole audio, and `toWav` converts it to a WAV file:

{{example:node.js}}

`play` exists only in browsers. To receive the audio in chunks, use `stream`.

## REST API {#rest}

Install and start the server:

```sh
pip install "vivut[server]"
vivut serve
```

Send a request from a second terminal:

{{tabs}}
#### Linux, macOS

{{example:start.sh}}

#### PowerShell

{{example:start.ps1}}
{{/tabs}}

The API is compatible with OpenAI, Google Cloud Text-to-Speech and Gemini. With the OpenAI library, only `base_url` has to change. See [REST API](/docs/rest/).

## Read next {#next}

- [Use with AI assistants](/docs/ai/): MCP server, skill and prompts for the installation.
- [Voices](/docs/voices/): list of voices, speed, pitch, laughter, pauses, subtitles.
- [ViVút Pro](/docs/pro/): the edition that reads both Vietnamese and English.
- [Text normalization](/docs/text/): how numbers, dates, times, units and abbreviations are read.
- [Streaming from an LLM](/docs/streaming/): OpenAI, Gemini, Anthropic, the Vercel AI SDK and local models.
- [API reference](/docs/reference/): all functions and parameters of the Python and JavaScript packages.
- [JavaScript examples]({{repository}}/tree/main/examples/js): sample programs and web pages.
