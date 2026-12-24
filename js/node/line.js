/** The texts that are read aloud, one after the other: a computer has one loudspeaker, whoever asks for it. */
import { play } from './loudspeaker.js';

const RATE = 24000;
const AHEAD = 60; // seconds of sound that are made before somebody hears them
const PACE = 12; // letters that a voice says in a second, before we know better
const now = () => performance.now() / 1000;
const letters = (text) => text.replace(/\s+/g, '').replace(/\d/g, '0000').length; // a digit is said with about four

/** One text. Its sound is made at once, so that its length is known, but never much more of it than is needed. */
export class Speech {
  seconds = 0; // made so far
  complete = false; // all of it is made
  over = false; // it has been heard, or was stopped, or could not be said
  stopped = false;
  error = null;
  behind = false; // another program is speaking, and this one is next
  promised = false; // the assistant believes that it can be heard
  #chunks = [];
  #ready = 0; // seconds in them
  #read = 0; // letters in the sound so far
  #letters;
  #stream = null;
  #playing = null;
  #begin = 0; // when it began to be heard
  #changed;
  #tell = () => {};

  /** `open` gives a promise of the stream of `text`. */
  constructor(text, open) {
    this.#letters = letters(text);
    this.#news();
    this.#make(open);
  }

  /** Whoever waits for something looks again. */
  #news() {
    this.#tell();
    this.#changed = new Promise((resolve) => (this.#tell = resolve));
  }

  /** Until `ready()` is true, `patience` seconds at most. */
  async #until(ready, patience) {
    const end = now() + patience;
    let timer;
    const late = patience < Infinity ? new Promise((resolve) => (timer = setTimeout(resolve, 1000 * patience))) : new Promise(() => {});
    while (!ready() && now() < end) await Promise.race([this.#changed, late]);
    clearTimeout(timer);
  }

  async #make(open) {
    try {
      this.#stream = await open();
      if (this.stopped) this.#stream.stop();
      for await (const chunk of this.#stream) {
        this.#chunks.push(chunk);
        this.#ready += chunk.length / RATE;
        this.seconds += chunk.length / RATE;
        for (const { text } of chunk.words) this.#read += letters(text);
        this.#news();
        while (this.#ready > AHEAD && !this.stopped) await this.#changed;
      }
    } catch (error) {
      this.error = error;
    }
    this.complete = true;
    this.#news();
  }

  /** The sound, for the loudspeaker. */
  async *[Symbol.asyncIterator]() {
    for (;;) {
      const chunk = this.#chunks.shift();
      if (chunk) {
        this.#ready -= chunk.length / RATE;
        this.#news();
        yield chunk;
      } else if (this.error) throw this.error;
      else if (this.complete) return;
      else await this.#changed;
    }
  }

  /** How long the whole will be, as far as one can know now. */
  get length() {
    if (this.complete) return this.seconds;
    const pace = (this.#read + PACE) / (this.seconds + 1); // the first sound tells little: a word counts from its beginning
    return this.seconds + Math.max(this.#letters - this.#read, 0) / pace;
  }

  /** Seconds that are still to be heard. */
  get left() {
    return this.#begin ? Math.max(this.length - (now() - this.#begin), 0) : this.length;
  }

  /** Give the length some time to become exact, once the voice is there. */
  async measured(patience) {
    await this.#until(() => this.#stream || this.over || this.complete, Infinity);
    await this.#until(() => this.complete || this.over || this.#ready > AHEAD, patience);
  }

  /** Until it can be heard, or it is clear that it never will be. */
  begun(patience) {
    return this.#until(() => this.#begin || this.error || this.over, patience);
  }

  /** Until it has been heard, or stopped, or has failed. */
  heard() {
    return this.#until(() => this.over, Infinity);
  }

  /** Read it aloud. Comes back when that is over. */
  async say() {
    if (!this.over) {
      this.#playing = play(this);
      this.#playing.started.then((how) => {
        this.behind = how === 'waiting';
        this.#begin = now();
        this.#news();
      }, () => {});
      try {
        await this.#playing.finished;
      } catch (error) {
        this.error ??= error;
      }
    }
    this.over = true;
    this.#news();
  }

  stop() {
    if (this.over) return;
    this.over = this.stopped = true;
    this.#chunks = [];
    this.#stream?.stop();
    this.#playing?.stop();
    this.#news();
  }
}

export class Line {
  failed = null; // { texts, error }: what was promised and then could not be heard
  #speeches = [];
  #moves = false;

  get size() {
    return this.#speeches.length;
  }

  add(speech) {
    this.#speeches.push(speech);
    if (!this.#moves) this.#move();
  }

  async #move() {
    this.#moves = true;
    for (let speech; (speech = this.#speeches[0]);) {
      await speech.say();
      if (speech.error && speech.promised && !speech.stopped) this.failed = { texts: (this.failed?.texts ?? 0) + 1, error: speech.error };
      this.drop(speech);
    }
    this.#moves = false;
  }

  drop(speech) {
    speech.stop();
    this.#speeches = this.#speeches.filter((one) => one !== speech);
  }

  /** Seconds until this one has its turn. */
  before(speech) {
    const others = this.#speeches.slice(0, Math.max(this.#speeches.indexOf(speech), 0));
    return others.reduce((sum, other) => sum + other.left, 0);
  }

  /** Silence. Tells how many texts were ended. */
  stop() {
    const all = this.#speeches;
    for (const speech of all) this.drop(speech);
    return all.length;
  }
}
