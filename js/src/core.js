/** The model with its voices and its language, in the thread that does the work. */
import { now } from './clock.js';
import { loadEngine, RATE, Turn } from './engine.js';
import { openFile, openVoices, unzip } from './file.js';
import { provided } from './files.js';
import { Language, LiveSpeech } from './live.js';
import { readSounds } from './sounds.js';
import { voiceId } from './options.js';
import { loadText } from './text/text.js';

export class Core {
  /** `get(name)` gives (a promise of) the bytes of a data file. */
  static async load(get, kernels) {
    const [model, voices, text] = await Promise.all(['model.bin', 'voices.bin', 'text.bin'].map(async (name) => unzip(await get(name))));
    return new Core(await loadEngine(model, kernels, provided('kernels.wasm')), openVoices(voices), loadText(text), get);
  }

  constructor(engine, voices, text, get) {
    Object.assign(this, { engine, get, language: new Language(text) });
    this.sampleRate = RATE;
    this.recordings = new Map(); // voice -> its sounds
    this.manners = new Map(voices.names.map((name) => { // public name -> what the engine needs of the voice
      const { about, moods, sounds } = voices.about(name), id = voiceId(name), mixed = new Map();
      const mix = (mood) => {
        if (!mixed.has(mood)) mixed.set(mood, voices.mix(name, mood));
        return mixed.get(mood);
      };
      const known = { id, name: id, ...about, moods: moods.map((mood) => mood.replaceAll('_', '-')) };
      return [id, { id, name, moods, sounds, mix, about: known, recordings: () => this.recordings.get(id) }];
    }));
    this.voices = [...this.manners.values()].map(({ about }) => about);
  }

  /** The first sentences take ten times as long as the others. Better now than when somebody waits for them. */
  *warmUp() {
    for (const text of ['Ngày 1/2 có 3.000 người, tăng 5%.', 'Xin chào các bạn, hẹn 8h30 nhé!']) {
      const speech = new Speech(this, { voice: this.voices[0].id }, text);
      speech.live.finish(text).next();
      speech.stop();
      yield;
    }
  }

  /** The recordings of a voice, once they are needed. If they cannot be had, the text is read without its sounds. */
  async loadSounds(id) {
    if (this.recordings.has(id)) return;
    try {
      this.recordings.set(id, readSounds(openFile(await unzip(await this.get(`sounds-${id}.bin`)))));
    } catch {
      // the next text that wants them tries again
    }
  }
}

/**
 * One text on its way to become sound, inside the thread of the engine. For a text that is still being
 * written, `push` and `close` bring it, and `pace` tells how far the listener is.
 */
export class Speech {
  #texts = [];
  #closed = false;
  #stopped = false;
  #wake = null;
  #waited = 0; // milliseconds for text since the last piece of sound
  #left = () => 0; // seconds that the listener still has to hear

  /** `options` as `resolve` gives them; `text` is null if it will come by `push`. */
  constructor(core, { voice, ...options }, text = null) {
    const manner = core.manners.get(voice);
    this.core = core;
    this.manner = manner;
    this.text = text;
    this.turn = new Turn(core.engine);
    this.live = new LiveSpeech(this.turn, core.language, manner, { markdown: text === null, ...options });
  }

  push(text) {
    this.#texts.push(text);
    this.#wake?.();
  }

  close() {
    this.#closed = true;
    this.#wake?.();
  }

  /** `taken` samples have been handed over, and those will have been heard at the time `end`. */
  pace(taken, end) {
    this.#left = () => (this.live.made - taken) / RATE + Math.max(end - now(), 0);
  }

  /** Text that has come, null if there will be no more, undefined if there was none for so many seconds. */
  async #next(seconds) {
    if (!this.#texts.length && !this.#closed && seconds > 0) {
      const start = performance.now();
      let timer;
      await new Promise((resolve) => {
        this.#wake = resolve;
        if (seconds < Infinity) timer = setTimeout(resolve, 1000 * seconds);
      });
      clearTimeout(timer);
      this.#wake = null;
      this.#waited += performance.now() - start;
    }
    if (this.#stopped) return new Promise(() => {}); // nobody waits for the sound any more
    if (!this.#texts.length) return this.#closed ? null : undefined;
    const text = this.#texts.join('');
    this.#texts = [];
    if (this.live.wantsSounds(text)) await this.core.loadSounds(this.manner.id);
    return text;
  }

  async *#sound() {
    const { live } = this;
    if (this.text === null) {
      this.pace(0, 0);
      yield* live.follow((seconds) => this.#next(seconds), () => live.made - this.#left() * RATE, now);
    } else {
      if (live.wantsSounds(this.text)) await this.core.loadSounds(this.manner.id);
      yield* live.finish(this.text);
    }
  }

  /** The sound, piece by piece: 32-bit floats with the `words` that begin in them and the milliseconds of `work`. */
  async *pieces() {
    try {
      let start = performance.now();
      for await (const chunk of this.#sound()) {
        yield Object.assign(chunk, { work: performance.now() - start - this.#waited });
        start = performance.now();
        this.#waited = 0;
      }
    } finally {
      this.stop();
    }
  }

  /** Forget everything at once. */
  stop() {
    this.#stopped = true;
    this.close();
    this.turn.end();
  }
}
