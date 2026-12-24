/** As much of a browser as the examples need, for Node: a sound card that counts, and a page with elements for everything. */
let heard = 0;
const RATE = 24000, node = () => ({ connect: (to) => to, disconnect() {}, gain: { value: 1, setValueAtTime() {}, linearRampToValueAtTime() {} } });

class FakeAudioContext extends EventTarget {
  sampleRate = RATE;
  state = 'running';
  destination = { context: this };
  outputLatency = 0;
  #began = performance.now();
  get currentTime() {
    return ((performance.now() - this.#began) / 1000) * 20; // twenty times as fast as a real one
  }
  resume = async () => {};
  createGain = node;
  createBuffer = (channels, length) => ({ length, duration: length / RATE, copyToChannel(samples) { heard += samples.length; } });
  createBufferSource() {
    const context = this, target = new EventTarget();
    let timer;
    return Object.assign(target, node(), {
      start(at) { timer = setTimeout(() => { this.onended?.(); target.dispatchEvent(new Event('ended')); }, ((at + this.buffer.duration - context.currentTime) * 1000) / 20); },
      stop() { clearTimeout(timer); setTimeout(() => { this.onended?.(); target.dispatchEvent(new Event('ended')); }); },
    });
  }
}

export const speaker = { write(chunk) {
  if (!(chunk instanceof Float32Array) || !chunk.every(Number.isFinite)) throw new TypeError('This is no sound.');
  heard += chunk.length;
} };

const elements = new Map();
export function browser(address) {
  const ask = globalThis.fetch;
  Object.assign(globalThis, {
    AudioContext: FakeAudioContext,
    location: new URL(address),
    requestAnimationFrame: (f) => setTimeout(f, 16),
    remember: () => {},
    fetch: (url, options) => ask(typeof url === 'string' && url.startsWith('/') ? address + url : url, options),
    document: Object.assign(new EventTarget(), { querySelector(name) {
      if (!elements.has(name)) elements.set(name, { textContent: '' });
      return elements.get(name);
    } }),
  });
}
globalThis.speaker = speaker;

/** Presses all buttons that the example has given something to do, waits for the sound, and ends the program. */
export async function finish() {
  for (const { onclick } of elements.values()) await onclick?.();
  for (let i = 0, before = -1; i < 100 && (heard === 0 || heard !== before); i++) {
    before = heard;
    await new Promise((resolve) => setTimeout(resolve, 150));
  }
  console.log(`HEARD ${(heard / RATE).toFixed(2)} s`);
  process.exit(0);
}
