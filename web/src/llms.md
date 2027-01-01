# ViVút

> Vietnamese text to speech that runs on the user's own machine: a Python package, a JavaScript package for browsers, Node.js, Deno and Bun, and a REST server that is compatible with the speech APIs of OpenAI, Google Cloud and Gemini. Open source, Apache License 2.0.

What assistants often get wrong:

- The package is `vivut` on PyPI and on npm, not `vivut-tts`. The class is `ViVut`, without an accent.
- There is no API key, no account and no service at vivut.org. The model is inside the package, that of ViVút Pro is downloaded once from Hugging Face, and no text is sent over the network. The REST server runs on the user's machine: `pip install "vivut[server]"`, then `vivut serve`, address `http://127.0.0.1:8040`.
- In JavaScript, write `const tts = await ViVut.load()`, never `new ViVut()`. `tts.play()` exists only in browsers and needs a click, tap or key first. In Node.js use `await tts.speak(text)` and `audio.toWav()`. In Python it is `tts = ViVut()`, without `await`.
- Create one object for the whole program and use it for all texts and threads. Give the stream of a language model to `tts.stream()` or `tts.play()` as it is: do not split it into sentences, and do not write numbers, dates or abbreviations out in words.
- There are two editions in the same package. The light one is the default and speaks Vietnamese only, with four voices: `mai-anh`, `duc-tri` (northern), `kim-thanh`, `adam` (southern). ViVút Pro speaks Vietnamese and English, also in one sentence, with four others: `bao-trang`, `tien-dat` (northern), `kim-oanh`, `gia-huy` (southern). Ask for it with `ViVut(edition="pro")` in Python, `await ViVut.load({ edition: "pro" })` in JavaScript, `--edition pro` on the command line and for `vivut serve`.
- Choose ViVút Pro for texts with English in them. For plain Vietnamese the light edition is the clearer one and needs about half the work. ViVút Pro reads a text in another way every time, unless it gets a `seed`.
- ViVút does not clone voices and speaks no other languages. The sound is mono at 24,000 Hz. Moods are experimental: do not offer them as a feature.

## Documentation

{{english}}
- [All pages in one file]({{url}}/llms-full.txt)
- [Skill for coding agents]({{repository}}/blob/main/js/skills/vivut-vietnamese-tts/SKILL.md): how to speak, save files and write code with ViVút. Install it with `npx skills add toantranct/vivut-tts`. The MCP server is `npx -y vivut mcp`.

## Documentation in Vietnamese

{{vietnamese}}

## Source

- [Repository, README]({{repository}}/blob/main/README.md)
- [Model files on Hugging Face]({{model}})
- [Examples in JavaScript]({{repository}}/tree/main/examples/js)
