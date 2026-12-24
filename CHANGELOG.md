# Changes

Versions follow [Semantic Versioning](https://semver.org).

## 1.0.1 (24 December 2026)

The voices and the readings are those of 1.0.0. The Python package has no changes in its code.

- JavaScript: the first sentence starts sooner, in about half the time in Node and about 40% sooner in a page, because the text part no longer waits for the model.
- JavaScript: `load()` works under jsdom, the environment in which many web pages are tested.
- MCP server: if a text could not be heard, the assistant learns it with the next answer. The estimated length of a text that is still being made is closer.
- Examples that load ViVút from a CDN name the full version: with `vivut@1`, a browser can mix the files of two versions after a release.
- Documentation: server routes of Nuxt, Chrome extensions, and how fast plain JavaScript is, as measured.
- The model is also on [Hugging Face](https://huggingface.co/qtoan23/ViVut-1.0).

## 1.0.0 (24 December 2026)

First version.

- Model ViVut-1.0: four voices from the North and the South, with laughs, sighs and breaths; moods are experimental; 3.8 MB, 1.1 MB for the web.
- Python package `vivut` with command line, streaming from language models and a server compatible with the speech services of OpenAI and Google.
- JavaScript package `vivut` for browsers, Node, Deno, Bun and Workers, without dependencies.
- For AI assistants: an MCP server (`vivut mcp`) that reads aloud and writes sound files, a skill, a plugin for Claude Code, Codex and VS Code, and a bundle for Claude Desktop.
- Vietnamese text normalization with a public test set.
- vivut.org with a demo that runs entirely in the browser.
