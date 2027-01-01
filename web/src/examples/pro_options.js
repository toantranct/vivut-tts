import { ViVut } from "vivut";
const tts = await ViVut.load({ edition: "pro" });
// ---8<---
const text = "Ngày mai được nghỉ. Let's go to the beach!";
await tts.speak(text, { seed: 7 });  // [[cùng số này thì đọc y như cũ||the same number gives the same reading]]
await tts.speak(text, { pace: 2, liveliness: 1 });  // [[nhanh hơn, lên xuống nhiều hơn||faster, up and down more]]
await tts.speak(`[vui] ${text}`, { strength: 0.5 });
