Install ViVút in this project and try it. ViVút is a JavaScript library that turns Vietnamese text into speech in the browser or in Node.js. It needs no API key and no server.

1. Read the documentation first: https://vivut.org/llms.txt and https://vivut.org/en/docs/start.md
   If they cannot be opened, do step 2 first and read `node_modules/vivut/README.md` and `node_modules/vivut/index.d.ts`
2. Check whether the project uses npm, pnpm, yarn or bun and install the package `vivut` with that tool.
3. If the project is a website, create a separate test page or component with a "Listen" button that reads the sentence "Xin chào! Hôm nay là ngày 24/12." with `tts.play()`. If the project runs on Node.js, create a new example file that uses `tts.speak()` and saves a WAV file.
4. Call `await ViVut.load()` only once for the whole program.
5. Run it. If something fails, fix it and run it again.
6. Tell me how to listen and what you changed. Ask me before you edit existing files.
