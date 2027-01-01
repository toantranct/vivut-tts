/** ViVút: Vietnamese speech, made where this program runs. https://vivut.org */

/** Somebody who can speak. `voice: "mai-anh"` and `voice: tts.voices[0]` are the same. */
export interface Voice {
  /** For example "mai-anh". */
  readonly id: string;
  /** For example "Mai Anh". */
  readonly name: string;
  readonly gender: 'female' | 'male';
  /** Of Vietnam. */
  readonly region: 'north' | 'south';
  /** What `mood` may be. Experimental. */
  readonly moods: readonly string[];
}

/**
 * A word as it was written, and where it is in the sound, in seconds. "15/3" is one word. Numbers and
 * abbreviations that stand side by side can share one, such as "TP. HCM" or "7h30 T2".
 */
export interface Word {
  text: string;
  start: number;
  end: number;
}

/** 24,000 samples per second from -1 to 1, one channel, and the words that begin in them. */
export interface Chunk extends Float32Array {
  words: Word[];
  /** Milliseconds that it took to make it. */
  work: number;
}

export interface LoadOptions {
  /** Who speaks when nobody is named. The default is the first of `voices`. */
  voice?: string | Voice;
  /**
   * "light", the usual one, is in the package. "pro" is ViVút Pro: larger, livelier, for Vietnamese and English in one text,
   * with voices of its own. Its model, 6 MB, is fetched when somebody first asks for it, and kept. It needs WebAssembly with
   * SIMD; the `code` of the error is `'NO_SIMD'` where there is none, before anything is fetched.
   */
  edition?: 'light' | 'pro';
  /** The folder of the data files (model.bin, ..., those of ViVút Pro in pro/), if they are not next to the module. */
  baseUrl?: string | URL;
  /** Whether the work is done in a Worker. In web pages it is, elsewhere not. */
  worker?: boolean;
  /** Bytes of the files that are needed before the first word. */
  onProgress?: (progress: { loaded: number; total: number }) => void;
}

export interface SpeakOptions {
  /** An id or a name of `voices`. */
  voice?: string | Voice;
  /** One of the `moods` of the voice. Experimental. */
  mood?: string;
  /** From 0.5 to 2; 1 is the natural speed. */
  speed?: number;
  /** Semitones, from -10 to 10. */
  pitch?: number;
  /**
   * How many pauses a long sentence gets where the text shows none, from 0 (none) to 1 (as many as people make).
   * Without it every voice does what suits it best.
   */
  phrasing?: number;
  /** Only ViVút Pro. How much of the `mood` there is, from 0 (nothing) to 1.5 (exaggerated); 1 is what actors did. */
  strength?: number;
  /** Only ViVút Pro. How fast it reads by its own choice, from -3 to 3, where 0 is what is usual for the voice. `speed` only stretches what was read. */
  pace?: number;
  /** Only ViVút Pro. How much its voice goes up and down, from -3 to 3. */
  liveliness?: number;
  /** Only ViVút Pro. A whole number, 0 or more: on the same device the same one always gives the same reading of a text that is given whole, as a string. Without it a text is read in another way every time. */
  seed?: number;
  /** Ends the speech at once. What waits for it gets the reason of the signal as an error. */
  signal?: AbortSignal;
}

export interface PlayOptions extends SpeakOptions {
  /** Where the sound goes, an AudioNode of an AudioContext with any sample rate. The default is the loudspeaker. */
  destination?: typeof globalThis extends { AudioNode: { prototype: infer Node } } ? Node : unknown;
  /** Gets every piece of the sound before it is heard. */
  onChunk?: (chunk: Chunk) => void;
}

/**
 * What can be read: a string, or anything that brings text piece by piece. The stream of a language model
 * goes in as its client gives it: OpenAI (chat completions, responses), Anthropic, Gemini, the Vercel AI
 * SDK, Ollama, LangChain, or the answer of `fetch` with text, server-sent events or JSON line by line. A promise
 * of one of these will do, so nothing has to be waited for: `tts.play(fetch('/answer'))`.
 */
export type Text = PromiseLike<Text> | string | AsyncIterable<unknown> | Iterable<unknown> | ReadableStream<unknown> | Response
  | { readonly textStream: AsyncIterable<string> | ReadableStream<string> }
  | { readonly stream: AsyncIterable<unknown> };

/** The sound piece by piece: `for await (const chunk of stream)`. To leave the loop ends all work for it. */
export interface SoundStream extends AsyncIterableIterator<Chunk> {
  /** End it at once, also while it waits for text. */
  stop(): void;
}

/** A text that is being heard. */
export interface Playing {
  /**
   * `true` when the first sound begins, `false` if it was ended before. Browsers may want a touch or a key first: then
   * the voice waits for the next one.
   */
  readonly started: Promise<boolean>;
  /**
   * `true` when all has been heard, `false` when it was ended before that, by `stop()` or by another `play`. All
   * errors arrive here: of the text, the language model, the engine, also a wrong voice or an answer of `fetch`
   * that failed. What could still be said is heard before. An error that nobody waits for is in the console. If the
   * browser has nothing to play sound with, the `code` of the error is `'NO_SOUND'`, 10 seconds after the touch.
   */
  readonly finished: Promise<boolean>;
  /** Seconds that have been heard, in the end also after `stop()`. */
  readonly currentTime: number;
  /** The words so far, also some that are still to be heard; `start` and `end` are times of `currentTime`. */
  readonly words: readonly Word[];
  /** Silence, at once. */
  stop(): void;
}

/** Speech as a whole. */
export class Audio {
  constructor(samples: Float32Array, sampleRate: number, words?: Word[]);
  /** From -1 to 1, one channel. */
  samples: Float32Array;
  sampleRate: number;
  words: Word[];
  /** Seconds. */
  readonly duration: number;
  /** A WAV file with 16 bits per sample: a Blob in web pages, bytes elsewhere, or what is asked for. */
  toWav(): Blob | Bytes;
  toWav(as: 'blob'): Blob;
  toWav(as: 'bytes'): Bytes;
}

/** `Uint8Array<ArrayBuffer>`, which TypeScript before version 5.7 calls `Uint8Array`. */
type Bytes = ReturnType<Uint8ArrayConstructor['from']>;

export class ViVut {
  private constructor();
  /** Load the voices. One object is enough for a whole program. */
  static load(options?: LoadOptions): Promise<ViVut>;
  /** All who can speak. */
  readonly voices: Voice[];
  /** Samples per second of all sound: 24000. */
  readonly sampleRate: number;
  /** Which edition it is. */
  readonly edition: 'light' | 'pro';
  /** What does the work here, the fastest first. Good to know in a report. */
  readonly engine: 'relaxed-simd' | 'simd' | 'javascript';
  /** The whole text as one sound. */
  speak(text: Text, options?: SpeakOptions): Promise<Audio>;
  /** The sound piece by piece, the first after some milliseconds, also while the text is still being written. */
  stream(text: Text, options?: SpeakOptions): SoundStream;
  /**
   * Say it aloud. Only in web pages. It ends what is still being said on the same output (the loudspeaker, or this
   * `destination`). Several texts one after the other are one `play`, which `stop()` ends as a whole:
   *
   *     tts.play(texts.map((text) => `${text}\n`));
   *
   * With other options for each of them, wait for the one before:
   *
   *     for (const { text, voice } of lines) if (!(await tts.play(text, { voice }).finished)) break;
   */
  play(text: Text, options?: PlayOptions): Playing;
  /** Be silent and free the memory. Nothing can be said after that. */
  close(): void;
}

/** The text as it is read, line by line: numbers, dates, units and abbreviations in words, without Markdown and empty lines. */
export function normalize(text: string, options?: { edition?: 'light' | 'pro' }): Promise<string>;
