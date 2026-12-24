Install and run the ViVút server on this machine. ViVút turns Vietnamese text into speech. Its API is compatible with OpenAI and needs no API key and no GPU.

1. Read the documentation first: https://vivut.org/llms.txt and https://vivut.org/en/docs/rest.md
   If they cannot be opened, do steps 2 and 3 first and read `http://127.0.0.1:8040/openapi.json`
2. Create a virtual environment with Python 3.10 or later and install `vivut[server]`.
3. Run `vivut serve` in the background and check it with `GET http://127.0.0.1:8040/health`.
4. Send `POST http://127.0.0.1:8040/v1/audio/speech` with `model` set to `vivut-1.0`, `voice` to `mai-anh` and `input` to "Xin chào! Hôm nay là ngày 24/12.", and save the result as `hello.mp3`.
5. If the project uses the OpenAI library, show me the `base_url` line that has to change and ask me before you edit it.
6. Tell me the path of the audio file and how to stop the server. Do not open the server to other networks.
