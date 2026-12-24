import { ViVut } from "vivut";
// ---8<---
const tts = await ViVut.load({ voice: "duc-tri" }); // [[giọng mặc định||default voice]]
await tts.speak("Mời quý khách ra cửa số hai.", { speed: 0.9 });
await tts.speak("Câu này do Kim Thanh đọc.", { voice: "kim-thanh", pitch: -1 });

for (const voice of tts.voices) {
  console.log(voice.id, voice.name, voice.gender, voice.region);
}
