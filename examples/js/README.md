# Examples for JavaScript

```
cd examples/js
npm install          # takes ViVút from this repository; elsewhere: npm install vivut
node save.mjs
```

| | |
|---|---|
| `save.mjs` | a text as a WAV file |
| `subtitles.mjs` | subtitles from the times of the words |
| `language-model.mjs` | speaks while a language model writes. The model is made up, so it needs no key |
| `openai.mjs`, `gemini.mjs`, `anthropic.mjs`, `vercel-ai-sdk.mjs` | the same with real ones. The first line of each says what to install and which key it reads |
| `browser/` | `node browser/server.mjs`, then <http://localhost:8080>: a page that reads and marks the words, and `chat.html`, which speaks an answer while it arrives |

The names of the models are those of December 2026; any model that streams will do.
