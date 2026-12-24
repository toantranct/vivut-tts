import { ViVut } from "vivut";
const bar = { value: 0 }; document.title = "";
// ---8<---
const tts = await ViVut.load({
  voice: "kim-thanh",      // [[giọng mặc định||default voice]]
  baseUrl: "/giong-doc/",  // [[thư mục chứa các tệp .bin||folder of the .bin files]]
  onProgress({ loaded, total }) {
    bar.value = loaded / total;
  },
});
