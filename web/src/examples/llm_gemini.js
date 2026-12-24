const MODEL = "test";
// ---8<---
import { GoogleGenAI } from "@google/genai";
import { ViVut } from "vivut";

const client = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
const tts = await ViVut.load();

const answer = await client.models.generateContentStream({
  model: MODEL, contents: "Vì sao bầu trời màu xanh?",
});
for await (const chunk of tts.stream(answer)) speaker.write(chunk);
