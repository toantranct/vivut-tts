/** The engine in the thread of the program: for servers, and for pages that want no Worker. */
import { breather } from './clock.js';
import { Core, Speech } from './core.js';
import { addresses, loader, provided } from './files.js';

export class Local {
  static async load({ baseUrl, onProgress, kernels, files = {} }) {
    const get = loader(addresses(baseUrl), onProgress), core = await Core.load((name) => files[name] ?? get(name), kernels);
    if (!provided('model.bin')) for (const _ of core.warmUp()) await breather(); // small workers are paid by the millisecond
    return new Local(core);
  }

  constructor(core) {
    this.core = core;
    this.voices = core.voices;
    this.sampleRate = core.sampleRate;
    this.kernels = core.engine.kind;
  }

  /** One speech: `next()` gives a chunk, or null at the end. Text comes by `push` and `close` if `text` is null. */
  open(options, text) {
    const speech = new Speech(this.core, options, text), pieces = speech.pieces();
    return {
      push: (more) => speech.push(more),
      close: () => speech.close(),
      pace: (taken, end) => speech.pace(taken, end),
      stop: () => speech.stop(),
      next: async () => {
        await breather(); // others may want to do something, too
        if (!this.core) throw new Error('ViVut was closed.');
        return (await pieces.next()).value ?? null;
      },
    };
  }

  end() {
    this.core = null;
  }
}
