/** What the package has to know of ViVút Pro before any of it is loaded: its files, its options, its Worker. */
import { addresses, bytesOf, loader, onServer, provided } from '../files.js';
import { noOthers, resolve } from '../options.js';
import { SIZES } from '../sizes.js';
import { ADDRESS, FILES, TEXT } from './sizes.js';

// The model and the recordings are not in the package, which would be four times as large with them for everybody. They are
// fetched when somebody first asks for them, and kept. With { baseUrl } all files come from there, <baseUrl>/pro/model.bin and the
// others, but if it is a copy of the package, these are not in it and are fetched, too.
const PLACES = {
  ...Object.fromEntries(Object.keys(FILES).map((name) => [`pro/${name}`, () => new URL(ADDRESS + name)])),
  'pro/text.bin': () => new URL('./text.bin', import.meta.url),
  'text.bin': () => new URL('../text.bin', import.meta.url),
};
const NEEDED = ['pro/model.bin', 'pro/text.bin', 'text.bin'], BYTES = [FILES['model.bin'].bytes, TEXT.bytes, SIZES['text.bin']]; // before the first word
const OPTIONS = 'voice, mood, strength, speed, pitch, phrasing, pace, liveliness, seed and signal, as in { voice: "gia-huy", mood: "vui" }';
const MOST = 3; // standard deviations of the voice
const SIMD = Uint8Array.of(0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11); // a function that uses it

/** In plain JavaScript this edition is ten times slower than a phone may be. The light one is fast enough in it. */
export const noSimd = () => Object.assign(new Error('ViVút Pro needs WebAssembly with SIMD, and there is none here. Safari has it since version 16.4, Chrome since 91 and Firefox ' +
  'since 89; a page with a Content-Security-Policy has to allow it with "script-src \'wasm-unsafe-eval\'". The light edition speaks here, too: leave out { edition }.'), { code: 'NO_SIMD' });

export const PRO = {
  /** An error if this edition cannot work here, before anything is fetched. Who asks for certain `kernels` knows what he does. */
  check({ kernels }) {
    if (provided('kernels.wasm')) throw Object.assign(new Error('ViVút Pro cannot run in Cloudflare Workers, which compile no WebAssembly. The light edition can: leave out { edition }.'), { code: 'NO_SIMD' });
    if (kernels) return;
    let works = globalThis.WebAssembly?.validate(SIMD);
    try {
      works &&= new WebAssembly.Module(SIMD); // the policy of the page can forbid it, and validate() does not know that
    } catch {
      works = false;
    }
    if (!works) throw noSimd();
  },
  needed: NEEDED,
  addresses(baseUrl) {
    const all = addresses(baseUrl, PLACES); // also without a baseUrl this may be the folder of the package, which does not have these
    return baseUrl ? all : { ...all, ...Object.fromEntries(Object.keys(FILES).map((name) => [`pro/${name}`, ADDRESS + name])) };
  },
  loader: (urls, onProgress) => loader(urls, onProgress, NEEDED, Object.fromEntries(NEEDED.map((name, i) => [name, BYTES[i]])), fetched),
  core: async () => (await import('./core.js')).ProCore,
  file: 'pro/worker.js',
  start: () => new Worker(new URL('./worker.js', import.meta.url), { type: 'module' }), // bundlers know just this form

  /** As `resolve` of ../options.js. Without a seed every text is read in another way each time. */
  resolve(voices, { voice, mood, strength = 1, speed, pitch, phrasing, pace = 0, liveliness = 0, seed, signal, markdown, patient, ...rest } = {}) {
    noOthers(rest, OPTIONS);
    if (typeof strength !== 'number' || !(strength >= 0 && strength <= 1.5)) throw new RangeError(`strength must be a number from 0 (no mood) to 1.5 (exaggerated), not ${strength}.`);
    for (const [name, x] of [['pace', pace], ['liveliness', liveliness]]) {
      if (typeof x !== 'number' || !(Math.abs(x) <= MOST)) throw new RangeError(`${name} must be a number from -${MOST} to ${MOST}, where 0 is what is usual for the voice, not ${x}.`);
    }
    seed ??= Math.floor(Math.random() * 2 ** 32);
    if (!(Number.isSafeInteger(seed) && seed >= 0)) throw new RangeError(`seed must be a whole number, 0 or more, not ${seed}.`);
    const usual = Object.entries({ voice, mood, speed, pitch, phrasing, markdown, patient }).filter(([, x]) => x !== undefined);
    return { ...resolve(voices, Object.fromEntries(usual)), strength, pace, liveliness, seed };
  },
};

/**
 * The bytes of a file. One that is not in the package is looked for beside this module and in the cache first. Some servers answer with a
 * page of their own, or that it is forbidden, when they do not have a file: then it comes from the usual address, too.
 */
async function fetched(url, onBytes, name) {
  const file = name.replace('pro/', ''), about = FILES[file], address = ADDRESS + file;
  if (!about) return bytesOf(url, onBytes);
  if (url !== address) {
    try {
      const bytes = await bytesOf(url, onBytes);
      if (bytes[0] !== 60) return bytes; // "<"
    } catch (error) {
      if (![403, 404, 'ENOENT'].includes(error.cause?.code)) throw error;
    }
  }
  const kept = await (globalThis.process?.versions?.node ? onDisk : inBrowser)(file, about);
  let bytes = await kept?.get();
  if (bytes) onBytes?.(bytes.length);
  else {
    bytes = await bytesOf(address, onBytes, about.bytes);
    if (bytes.length !== about.bytes || await isOther(bytes, about)) throw new Error(`${address} is not the file that belongs to this version of ViVút.`);
    await kept?.put(bytes);
  }
  return bytes;
}

/** What a cache gave, or null if it is damaged or belongs to another version: then it is fetched again. */
const whole = async (bytes, about) => (bytes?.length === about.bytes && !(await isOther(bytes, about)) ? bytes : null);

async function isOther(bytes, { sha256 }) {
  const digest = await globalThis.crypto?.subtle?.digest('SHA-256', bytes); // pages without https cannot tell
  return digest && Array.from(new Uint8Array(digest), (x) => x.toString(16).padStart(2, '0')).join('') !== sha256;
}

/** The cache of a browser for pages of this site; null if it has none. The address of the file would bring it again and again. */
async function inBrowser(name, about) {
  try {
    const { href } = new URL('/vivut-pro/', globalThis.location.origin), key = (sum) => href + sum, { sha256 } = about, cache = await globalThis.caches.open('vivut-pro'); // a page from the disk has no origin
    return {
      async get() {
        const found = await cache.match(key(sha256)).catch(() => null);
        return whole(found && new Uint8Array(await found.arrayBuffer()), about);
      },
      put(bytes) { // nobody waits for this, and there may be no room
        cache.put(key(sha256), new Response(bytes)).catch(() => {});
        const own = Object.values(FILES).map((file) => key(file.sha256));
        cache.keys().then((all) => all.forEach((old) => own.includes(old.url) || cache.delete(old))).catch(() => {}); // those of another version
      },
    };
  } catch {
    return null;
  }
}

/** Beside this module, where a copy of the repository has it, or the folder for files that can be fetched again: VIVUT_CACHE, or what the system has. */
async function onDisk(name, about) {
  const [{ mkdir, readFile, rename, rm, writeFile }, { homedir }, { join }] = await Promise.all(['node:fs/promises', 'node:os', 'node:path'].map(onServer));
  const { env, pid, platform } = process, home = homedir();
  const usual = platform === 'win32' ? env.LOCALAPPDATA ?? join(home, 'AppData', 'Local') : platform === 'darwin' ? join(home, 'Library', 'Caches') : env.XDG_CACHE_HOME || join(home, '.cache');
  const folder = join(env.VIVUT_CACHE || join(usual, 'vivut'), 'pro-js'), file = join(folder, `${about.sha256.slice(0, 12)}-${name}`);
  const read = (path) => readFile(path).then((bytes) => whole(new Uint8Array(bytes), about), () => null), here = import.meta.url; // some bundlers leave none
  return {
    get: async () => (here && await read(new URL(here.replace(/[^/]*$/, name)))) || read(file),
    async put(bytes) { // it gets its name when all of it is there, so several programs can do this at the same time
      const part = `${file}.${pid}.part`;
      try {
        await mkdir(folder, { recursive: true });
        await writeFile(part, bytes);
        await rename(part, file);
      } catch { // a disk that nobody may write to: then it is fetched every time
        await rm(part, { force: true }).catch(() => {});
      }
    },
  };
}
