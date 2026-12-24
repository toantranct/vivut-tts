/** The engine in a Worker, so that the page never stops while it works. remote.js talks to it. */
import { breather } from './clock.js';
import { Core, Speech } from './core.js';
import { loader } from './files.js';
// All that these need in turn: named here, they come together, and not one after the other with a trip to the server each.
import './engine.js';
import './fft.js';
import './file.js';
import './kernels.js';
import './live.js';
import './options.js';
import './simd.js';
import './sizes.js';
import './sounds.js';
import './tags.js';
import './text/html.js';
import './text/normalizer.js';
import './text/pauses.js';
import './text/python.js';
import './text/rules.js';
import './text/sounds.js';
import './text/syllables.js';
import './text/tables.js';
import './text/text.js';
import './text/words.js';

const VERSION = '1.0.0-rc.1'; // tools/version.mjs writes it
const AHEAD = 20; // seconds of sound that are made before the listener needs them
const QUIET = 1000; // milliseconds without a wish after which there is time to practise
const speeches = new Map(); // id -> { speech, resume }
let core;

/** An error as a message: only its name and its words arrive for sure. */
const told = (error) => ({ name: error?.name ?? 'Error', message: error?.message ?? String(error) });

async function speak({ id, options, text }) {
  const speech = new Speech(core, options, text), entry = { speech, taken: 0, resume: null };
  speeches.set(id, entry);
  speech.onTaken = () => postMessage({ type: 'taken', id });
  const { signal } = (entry.abort = new AbortController());
  const pieces = speech.pieces();
  let made = 0;
  try {
    while (!signal.aborted) {
      const { value, done } = await pieces.next();
      if (signal.aborted) return;
      if (done) break;
      made += value.length;
      const { words, work } = value;
      postMessage({ type: 'chunk', id, samples: value, words, work }, [value.buffer]);
      await core.turn(); // for messages, and for the others who speak
      while (!signal.aborted && made - entry.taken > AHEAD * core.sampleRate) await new Promise((resolve) => (entry.resume = resolve));
    }
    postMessage({ type: 'end', id });
  } catch (error) {
    if (!signal.aborted) postMessage({ type: 'error', id, error: told(error) });
  } finally {
    speech.stop();
    speeches.delete(id);
  }
}

const actions = {
  async load({ files, urls, kernels }) {
    const get = loader(urls);
    try {
      core = await Core.load((name) => files[name] ?? get(name), kernels, () => postMessage({ type: 'step' })); // the page wants signs of life
      files = {}; // the memory is free, and the recordings that a text may want later are asked for
      postMessage({ type: 'ready', voices: core.voices, sampleRate: core.sampleRate, kernels: core.engine.kind });
      // Whoever has just pressed a button speaks at once, and practising would only be in the way.
      await new Promise((resolve) => setTimeout(resolve, QUIET));
      for (const practice = core.warmUp(); !speeches.size && !practice.next().done;) await breather();
    } catch (error) {
      postMessage({ type: 'failed', error: told(error) });
    }
  },
  open: speak,
  push: ({ id, text }) => speeches.get(id)?.speech.push(text),
  close: ({ id }) => speeches.get(id)?.speech.close(),
  pace({ id, taken, end }) {
    const entry = speeches.get(id);
    if (!entry) return;
    entry.taken = taken;
    entry.speech.pace(taken, end);
    entry.resume?.();
  },
  stop({ id }) {
    const entry = speeches.get(id);
    if (!entry) return;
    entry.abort.abort();
    entry.speech.stop();
    entry.resume?.();
  },
  ping: () => postMessage({ type: 'pong' }),
};

addEventListener('message', ({ data }) => actions[data.type]?.(data));
postMessage({ type: 'hello', version: VERSION });
