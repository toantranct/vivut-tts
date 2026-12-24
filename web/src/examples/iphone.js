import { ViVut } from "vivut";
const tts = await ViVut.load();
// ---8<---
if (navigator.audioSession) navigator.audioSession.type = "playback";
tts.play("Xin chào!");
