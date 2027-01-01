/**
 * The voice of this site: the package `vivut` as everybody gets it, loaded once for the whole page.
 *
 *     load();                                    // may be called at any time, more than once
 *     load('pro');                               // ViVút Pro, 6 MB: only for those who have asked for it
 *     const speech = say(text, { voice, mood, speed }, { first, chunk, frame, end });
 *     speech.stop();
 */
const RATE = 24000;
const listeners = new Set();
const nobody = { ready: false, loading: false, failed: null, loaded: 0, total: 0, voices: [] };
/** Of the two editions. `loaded` and `total` are bytes, `voices` those of the package. */
export const states = { light: { ...nobody }, pro: { ...nobody } }, state = states.light;
const promises = {};
let library = null;

export function onState(listener) {
  listeners.add(listener);
  listener();
}

export function load(edition = 'light') {
  const { package: address, pro } = document.documentElement.dataset; // `pro` is the folder of the package if this site has the model, too
  const change = (values) => {
    Object.assign(states[edition], values);
    for (const listener of listeners) listener();
  };
  return (promises[edition] ??= (async () => {
    change({ loading: true, failed: null, loaded: 0 });
    try {
      library = await import(address);
      const tts = await library.ViVut.load({ edition, baseUrl: edition === 'pro' ? pro : undefined, onProgress: ({ loaded, total }) => change({ loaded, total }) });
      change({ ready: true, loading: false, voices: tts.voices });
      // The service worker keeps the files, so that the page speaks without a network next time.
      navigator.serviceWorker?.ready.then(({ active }) => active?.postMessage(edition === 'pro' ? 'keep pro' : 'keep everything'));
      return tts;
    } catch (error) {
      promises[edition] = null;
      change({ loading: false, failed: error });
      throw error;
    }
  })());
}

/** Whether this browser cannot run the voice, so that another attempt would not help. A network that is gone is a TypeError, too. */
export const tooOld = ({ name, message }) => name === 'SyntaxError' || name === 'ReferenceError' || (name === 'TypeError' && !/fetch|import|load|network/i.test(message));

/** Load when the page has nothing else to do, unless the visitor pays for every byte. */
export function loadWhenIdle() {
  const { saveData, effectiveType = '4g' } = navigator.connection ?? {};
  if (saveData || effectiveType !== '4g') return;
  const idle = window.requestIdleCallback ?? ((f) => setTimeout(f, 500));
  const go = () => setTimeout(() => idle(() => load().catch(() => {}), { timeout: 5000 }), 1200);
  if (document.readyState === 'complete') go();
  else window.addEventListener('load', go, { once: true });
}

/** A WAV file of the chunks that were heard. */
export function wav(chunks) {
  const samples = new Float32Array(chunks.reduce((n, chunk) => n + chunk.length, 0));
  chunks.reduce((at, chunk) => (samples.set(chunk, at), at + chunk.length), 0);
  return new library.Audio(samples, RATE).toWav();
}

/** The same for a text that nobody has listened to: the sound is that of `say`, with ViVút Pro if the `seed` is the same. */
export const file = async (text, options, edition) => (await (await load(edition)).speak(text, options())).toWav();

const PATIENCE = 4000; // milliseconds without a sound after which something is wrong
const REST = 10000; // milliseconds after which the loudspeaker is switched off: an open one costs a phone its battery
let context = null, current = null, resting = 0;

// The same stop key works in the player, tone keys and spoken examples.
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && !event.defaultPrevented) current?.stop();
});
// The browser keeps the page for the way back: without this, it would go on in the middle of the sentence.
window.addEventListener('pagehide', () => current?.stop());

/** The way to the loudspeaker. Browsers want it to be opened while a click or a key is being handled. */
function speaker() {
  clearTimeout(resting);
  if (!context) {
    if (navigator.audioSession) navigator.audioSession.type = 'playback'; // iPhone: heard like a video, whatever the switch says
    context = new AudioContext({ sampleRate: RATE, latencyHint: 'interactive' });
  }
  context.resume();
  return context;
}

// Opening the loudspeaker takes a tenth of a second: begin when the mouse button goes down, not when it comes up.
document.addEventListener('pointerdown', ({ target, pointerType }) => {
  if (pointerType === 'mouse' && target.closest?.('.speak, .say, #write, .staff button, .examples button')) speaker();
});

const nothing = () => {};

/**
 * Speak a text, or a stream of text pieces, in the handler of a click. What is being said elsewhere on
 * the page stops. `first(numbers)`: it can be heard; `chunk(samples)`: more sound, before it is heard;
 * `frame(seconds)`: for every picture, how far the voice is; `end(numbers)`: over, or stopped, or given up (`blocked`). `silent(why)`: nothing
 * can be heard after some seconds, because the engine does not answer ("stuck") or the browser plays nothing ("blocked").
 * `options` can be a function, which is called when the voice is there: nobody knows those of ViVút Pro before.
 */
export function say(source, options, { first = nothing, chunk = nothing, frame = nothing, end = nothing, silent = nothing } = {}, edition = 'light') {
  current?.stop();
  const pressed = performance.now(), { destination } = speaker(), waited = !states[edition].ready;
  // Milliseconds, and seconds of speech. `compute` is the work of the model alone.
  const numbers = { waited, load: 0, first: 0, compute: 0, seconds: 0, stopped: false, blocked: false, failed: null };
  let playing = null, over = false, asked = pressed, told = false;

  const finish = () => {
    if (over) return;
    over = true;
    if (current === speech) current = null;
    resting = setTimeout(() => context.suspend(), REST);
    end(numbers);
  };
  const late = () => context.outputLatency || context.baseLatency || 0; // seconds until it leaves the loudspeaker
  const tick = () => {
    if (over) return;
    const seconds = playing.currentTime - late();
    if (playing.currentTime > 0) {
      if (!numbers.first) {
        numbers.first = performance.now() - seconds * 1000 - asked;
        first(numbers);
      }
      frame(Math.max(seconds, 0));
    } else if (!told && performance.now() - asked > PATIENCE) {
      told = true;
      silent(numbers.seconds ? 'blocked' : 'stuck');
    }
    requestAnimationFrame(tick);
  };
  const speech = {
    stop() {
      if (over) return;
      numbers.stopped = true;
      playing?.stop();
      finish();
    },
  };
  (async () => {
    const tts = await load(edition);
    if (over) return;
    if (waited) asked = performance.now();
    numbers.load = asked - pressed;
    playing = tts.play(source, {
      ...(typeof options === 'function' ? options() : options),
      destination,
      onChunk(samples) {
        numbers.seconds += samples.length / RATE;
        numbers.compute += samples.work ?? 0;
        chunk(samples);
      },
    });
    tick();
    await playing.finished;
    finish();
  })().catch((error) => {
    // Without a loudspeaker the speech is given up after a while. The voice is there, so it has not failed.
    if (error.code === 'NO_SOUND') {
      numbers.blocked = true;
      silent('blocked');
    } else numbers.failed = error;
    finish();
  });
  current = speech;
  return speech;
}
