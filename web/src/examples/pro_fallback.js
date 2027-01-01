import { ViVut } from "vivut";
// ---8<---
const load = () => ViVut.load({ edition: "pro" }).catch((error) => {
  if (error.code !== "NO_SIMD") throw error;
  return ViVut.load();  // [[bản nhẹ||the light edition]]
});
// ---8<--- end
const { validate } = WebAssembly;
WebAssembly.validate = () => false;
const other = await load();
WebAssembly.validate = validate;
if (other.edition !== "light" || (await load()).edition !== "pro") throw new Error("This is the wrong edition.");
speaker.write((await other.speak("Xin chào!")).samples);
