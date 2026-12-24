let seconds = 0;
const play = (samples) => speaker.write(Float32Array.from(samples, (x) => x / 32768)), answer = ["Vì ánh sáng xanh ", "bị tán xạ nhiều hơn ", "các màu khác."];
// ---8<---
const socket = new WebSocket("ws://127.0.0.1:8040/v1/stream?voice=mai-anh");
socket.binaryType = "arraybuffer";

socket.onopen = async () => {
  for await (const piece of answer) socket.send(JSON.stringify({ type: "text", text: piece }));
  socket.send(JSON.stringify({ type: "end" }));
};
socket.onmessage = ({ data }) => {
  if (data instanceof ArrayBuffer) play(new Int16Array(data));  // [[16 bit, 24 kHz||16 bits, 24 kHz]]
  else if (JSON.parse(data).type === "end") socket.close();
};
