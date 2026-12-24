import { writeFile } from "node:fs/promises";
import { ViVut } from "vivut";

const tts = await ViVut.load();
const audio = await tts.speak("Xin chào!", { voice: "duc-tri", speed: 1.1 });
await writeFile("chao.wav", audio.toWav("bytes"));
