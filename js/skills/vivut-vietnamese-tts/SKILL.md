---
name: vivut-vietnamese-tts
description: Vietnamese text to speech with ViVút, offline and free. Use this skill when the user wants to hear Vietnamese read aloud, needs a WAV or MP3 of Vietnamese speech (voice-over, narration, announcement, lesson, audio book), or wants a program, web page, server or voice assistant to speak Vietnamese, also while an LLM is still writing; and whenever code uses the package vivut for Python or JavaScript. Typical requests are "đọc to", "giọng đọc tiếng Việt", "chuyển văn bản thành giọng nói", "lồng tiếng", "thuyết minh", "TTS tiếng Việt". Not for other languages, speech recognition, or copying somebody's voice.
license: Apache-2.0
compatibility: Needs Node.js 20 or later, or Python 3.10 or later. No key, no GPU, and no network once it is installed.
metadata:
  homepage: https://vivut.org
---

# Vietnamese speech with ViVút

ViVút turns Vietnamese text into speech on the machine where it runs. There is a command, `vivut`, and a package of the same name for Python and for JavaScript.

## Read aloud, or write a file

If a ViVút MCP server is connected (tools `speak`, `save_speech`, `normalize_text`), use its tools. Otherwise use the command. If `vivut` is not found, write `npx -y vivut` instead (Node.js), or `uvx vivut` (Python).

```sh
vivut "Xin chào! Hôm nay bạn thế nào?"
vivut "Cửa hàng mở cửa từ 8h đến 21h30." -o thong-bao.wav --voice adam --speed 1.1
vivut normalize "Hẹn 7h30 T2 ngày 15/3 tại Q.1"
vivut - -o truyen.wav < truyen.txt
```

1. The first line plays on the loudspeakers and comes back when all has been heard.
2. The second writes a WAV file and prints its length.
3. The third shows the words that will be read, without a sound.
4. The fourth reads a text file. Use it for everything longer than a few paragraphs: command lines have a limit.

Work in this order:

1. The text has to be Vietnamese with all its tone marks. Translate other languages first.
2. You cannot hear the result, so check the words: run `vivut normalize` on a text with numbers, dates, units, abbreviations or names. Write out what comes out wrong ("15/3" can be a date or a house number). Words that are written out are read as they are.
3. Make the file. Its length should be about one second for every three or four syllables. Much less means that something was left out.
4. Tell the user the path, the voice and the length.

| Voice | |
|---|---|
| `mai-anh` (default) | woman, North |
| `duc-tri` | man, North |
| `kim-thanh` | woman, South |
| `adam` | man, South |

`--speed` goes from 0.5 to 2, `--pitch` from -10 to 10 semitones. In the text, `[nghỉ 1s]` is a pause, `[cười]` a laugh and `[thở dài]` a sigh; more in [references/text.md](references/text.md).

## Put it into a program

Install `vivut` with the package manager of the project (`pip install vivut`, `uv add vivut`, `npm install vivut`, ...).

```python
from vivut import ViVut

tts = ViVut()  # one object for the whole program
tts.speak("Xin chào!", voice="kim-thanh").save("chao.wav")
```

```js
import { writeFile } from 'node:fs/promises';
import { ViVut } from 'vivut';

const tts = await ViVut.load(); // one object for the whole program
const audio = await tts.speak('Xin chào!', { voice: 'kim-thanh' });
await writeFile('chao.wav', audio.toWav('bytes'));
```

In a web page, `tts.play('Xin chào!')` speaks as soon as the user has clicked something.

For the answer of an LLM, give its stream to `stream` (or `play` in a web page) exactly as the client library returns it. The voice begins after a few words. Do not collect the text, cut it into sentences or remove its Markdown: ViVút does all that better.

```python
for chunk in tts.stream(answer):  # float32 samples, 24,000 per second, one channel
    speaker.write(chunk)
```

Before you write more code, read the file that fits:

- [references/python.md](references/python.md): mp3 and subtitles, streams, asyncio, playing sound
- [references/javascript.md](references/javascript.md): web pages, bundlers, security policies, streams, Node.js
- [references/server.md](references/server.md): `vivut serve`, for other languages and for programs that use the speech API of OpenAI or Google already

## What goes wrong most often

- **Nothing is heard** over SSH, in containers and in cloud sandboxes: they have no loudspeaker. Write a file.
- **Letters are missing or `<` is an error** in PowerShell. Use `cmd /c "vivut - -o truyen.wav < truyen.txt"`, with the text saved as UTF-8.
- **mp3 is refused.** The npm command writes WAV only. For mp3, flac, ogg and opus: `pip install "vivut[audio]"`, then `-o chao.mp3` with the Python command.
- **"There is nothing to read in the text."** It only had signs, links, code or emoji.
- **A program is slow** because it makes a new `ViVut` for every request. One object serves all requests, threads and tasks.
- **A web page stays silent** until the user has clicked, touched or typed something. Call `play` from a button.
- **English sounds odd.** Single foreign words in a Vietnamese sentence are fine, English sentences are not.

## What not to claim, and not to do

- Moods (`mood`, `[vui]`, `[buồn]`) are an experiment that listeners did not recognize. Do not offer them.
- There are four voices. ViVút cannot copy a voice, sing, or read other languages.
- Do not use it to pretend to be a real person, and say that the voice is synthetic where it matters.

The whole documentation for programs: https://vivut.org/llms.txt
