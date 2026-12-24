/** The engine in a Worker, seen from the page. If the Worker dies, it is started again. */
import { addresses, folderOf, loader, NEEDED } from './files.js';

const PATIENCE = 8000; // milliseconds without an answer after which a Worker counts as dead: it answers within 0.1 s

const near = (url) => new URL(url).origin === globalThis.location?.origin;

/**
 * Browsers only start Workers from the server of the page, but such a one may load modules from elsewhere, for
 * example from a CDN. It is no module itself, because Chrome does not start those in a file that somebody has
 * opened with a double click.
 */
function startFrom(address) {
  if (near(address)) return new Worker(address, { type: 'module' });
  const code = `import(${JSON.stringify(address)}).catch((error) => setTimeout(() => { throw error; }));`;
  const url = URL.createObjectURL(new Blob([code], { type: 'text/javascript' })), worker = new Worker(url);
  setTimeout(() => URL.revokeObjectURL(url), 60000);
  return worker;
}

/** Ways to start the Worker, the best one first. `folder` is where the package is, if the caller says so. */
const ways = (folder) => [...(folder ? [() => startFrom(`${folder}worker.js`)] : []), () => {
  const here = import.meta.url;
  if (here.startsWith('http') && !near(here)) return startFrom(new URL('worker.js', here).href);
  return new Worker(new URL('./worker.js', import.meta.url), { type: 'module' }); // bundlers know just this form
}];

/**
 * A Worker that has said hello, or an error that tells why there is none. `data` is a promise of all that it
 * needs: that is far more than its code, so when it is here, the Worker has to be there soon.
 */
async function startWorker(folder, data, patience) {
  let reason;
  for (const way of ways(folder)) {
    let worker, timer;
    try {
      worker = way();
      await new Promise((resolve, reject) => {
        // Where a site has a worker.js of its own, that one may have started. It will not say hello.
        worker.onmessage = ({ data: message }) => message?.type === 'hello' && resolve();
        worker.onerror = (event) => {
          event.preventDefault?.();
          reject(new Error(event.message || 'its file could not be loaded'));
        };
        data.then(() => (timer = setTimeout(() => reject(new Error('it does not answer')), patience)), reject);
      });
      worker.onmessage = worker.onerror = null;
      return worker;
    } catch (error) {
      worker?.terminate();
      reason = error;
    } finally {
      clearTimeout(timer);
    }
  }
  const hint = typeof Worker === 'function' ? 'Does the policy of the page allow it (worker-src)?' : 'There are none here: leave out { worker: true }.';
  throw Object.assign(new Error(`ViVut could not start its Worker: ${reason.message}. ${hint}`, { cause: reason }), { code: 'NO_WORKER' });
}

function errorOf({ name, message }) {
  const kinds = { TypeError, RangeError };
  return Object.assign(new (kinds[name] ?? Error)(message), { name });
}

export class Remote {
  #worker = null;
  #ready = null; // a promise
  #listeners = new Map(); // id -> what to do with a message for it
  #last = 0; // id
  #heardOf = 0; // when the Worker last said something
  #watch = 0; // timer
  #setup;

  static async load({ baseUrl, onProgress, kernels, patience = PATIENCE }) {
    const remote = new Remote({ folder: folderOf(baseUrl), urls: addresses(baseUrl), kernels, onProgress, patience });
    await remote.#start();
    remote.#setup.onProgress = null; // a Worker that takes the place of this one is nobody's progress
    return remote;
  }

  constructor(setup) {
    this.#setup = setup;
  }

  /** Start the Worker, or give the promise of the one that is starting. */
  #start() {
    this.#ready ??= this.#load().catch((error) => {
      this.#ready = null;
      throw error;
    });
    return this.#ready;
  }

  async #load() {
    const { folder, urls, kernels, onProgress, patience } = this.#setup, get = loader(urls, onProgress);
    // The data comes while the Worker is still starting: that saves a phone several trips to the server.
    const data = Promise.all(NEEDED.map(async (name) => [name, await get(name)]));
    data.catch(() => {}); // it is waited for below
    let worker;
    try {
      worker = await startWorker(folder, data, patience);
    } catch (error) {
      throw Object.assign(error, { files: Object.fromEntries(await data) }); // if there is no data, that is the error to tell
    }
    const files = await data.catch((error) => {
      worker.terminate();
      throw error;
    });
    this.#worker = worker;
    await new Promise((resolve, reject) => {
      const fail = (error) => {
        this.#bury(worker, error);
        reject(error);
      };
      worker.onmessage = ({ data: message }) => {
        this.#heardOf = performance.now();
        if (message.type === 'ready') {
          Object.assign(this, { voices: message.voices, sampleRate: message.sampleRate, kernels: message.kernels });
          resolve();
        } else if (message.type === 'failed') fail(errorOf(message.error));
        else this.#listeners.get(message.id)?.(message);
      };
      worker.onerror = (event) => {
        event.preventDefault?.();
        fail(new Error(`The Worker of ViVut stopped: ${event.message || 'the browser did not say why'}. The next text starts a new one.`));
      };
      worker.postMessage({ type: 'load', files: Object.fromEntries(files), urls, kernels }, files.map(([, bytes]) => bytes.buffer));
    });
  }

  /** Everybody who waits for this Worker hears that it is dead; the next request starts another one. */
  #bury(worker, error) {
    worker.terminate();
    if (worker !== this.#worker) return;
    this.#worker = this.#ready = null;
    const listeners = [...this.#listeners.values()];
    this.#listeners.clear();
    this.#rest();
    for (const listener of listeners) listener({ type: 'error', error });
  }

  /** While somebody waits for an answer: ask a silent Worker whether it is still there. */
  #guard() {
    if (this.#watch) return;
    this.#heardOf = performance.now();
    const { patience } = this.#setup;
    let asked = 0;
    this.#watch = setInterval(() => {
      if (performance.now() - this.#heardOf < patience / 2) asked = 0;
      else if (!asked++) this.#worker?.postMessage({ type: 'ping' });
      else if (asked > 3 && this.#worker) { // the clocks of pages in the background are slow: it has to be silent several times
        this.#bury(this.#worker, new Error('The Worker of ViVut does not answer any more. The next text starts a new one.'));
      }
    }, patience / 6);
  }

  #rest() {
    clearInterval(this.#watch);
    this.#watch = 0;
  }

  #listen(listener) {
    const id = ++this.#last;
    this.#listeners.set(id, listener);
    this.#guard();
    return id;
  }

  #forget(id) {
    this.#listeners.delete(id);
    if (!this.#listeners.size) this.#rest();
  }

  /** One speech, as in local.js. */
  open(options, text) {
    const arrived = [];
    let wake = null, over = false, id = 0;
    const waiting = []; // messages for a Worker that is not there yet
    const send = (message) => (id ? this.#worker?.postMessage({ ...message, id }) : waiting.push(message));
    const finish = () => {
      if (id) this.#forget(id);
      over = true;
    };
    this.#start().then(() => {
      if (over) return;
      id = this.#listen((message) => {
        arrived.push(message);
        wake?.();
      });
      send({ type: 'open', options, text });
      for (const message of waiting.splice(0)) send(message);
    }, (error) => {
      arrived.push({ type: 'error', error });
      wake?.();
    });
    return {
      push: (more) => send({ type: 'push', text: more }),
      close: () => send({ type: 'close' }),
      pace: (taken, end) => over || send({ type: 'pace', taken, end }),
      stop: () => {
        if (!over) send({ type: 'stop' });
        finish();
        wake?.();
      },
      next: async () => {
        while (!arrived.length && !over) await new Promise((resolve) => (wake = resolve));
        const message = arrived.shift();
        if (message?.type === 'chunk') return Object.assign(message.samples, { words: message.words, work: message.work });
        finish();
        if (message?.type === 'error') throw message.error instanceof Error ? message.error : errorOf(message.error);
        return null;
      },
    };
  }

  end() {
    if (this.#worker) this.#bury(this.#worker, new Error('ViVut was closed.'));
  }
}
