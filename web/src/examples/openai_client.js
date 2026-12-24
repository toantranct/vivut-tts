import { writeFile } from "node:fs/promises";
import OpenAI from "openai";

const client = new OpenAI({ baseURL: "http://127.0.0.1:8040/v1", apiKey: "none" });
const speech = await client.audio.speech.create({
  model: "vivut-1.0", voice: "mai-anh", input: "Xin chào!",
});
await writeFile("chao.mp3", Buffer.from(await speech.arrayBuffer()));
