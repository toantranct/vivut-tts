/**
 * Keeps the pages and the voice for the time without a network. build.mjs fills in the names.
 * Files under a name that contains a version or a hash never change: once kept, they are not asked for again.
 *
 * ViVút Pro is only kept for those who have chosen it. The package has a cache of its own for the large files of this edition, where
 * their names are their SHA-256 (pro/edition.js). Those that come from this site go into the same one, so a new version of the site does
 * not bring them again.
 */
const ASSETS = '%ASSETS%', VOICE = '%VOICE%', PRO = 'vivut-pro';
const SHELL = ['%SHELL%'], ALL_PAGES = ['%ALL_PAGES%'], VOICE_FILES = ['%VOICE_FILES%'], PRO_FILES = ['%PRO_FILES%'];
const LARGE = '%LARGE%'; // address on this site -> name in the cache PRO
const PAGES = `pages ${ASSETS}`, KEPT = [PAGES, ASSETS, VOICE, PRO];

// A newer one of these waits until all pages of the old site are closed: they still need their files.
self.addEventListener('install', (event) => {
  event.waitUntil((async () => {
    const [pages, assets] = await Promise.all([caches.open(PAGES), caches.open(ASSETS)]);
    await Promise.all([assets.addAll(SHELL.filter((url) => url.startsWith(ASSETS))), pages.addAll(SHELL.filter((url) => !url.startsWith(ASSETS)))]);
  })());
});

self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    for (const name of await caches.keys()) if (!KEPT.includes(name)) await caches.delete(name);
    if (await caches.has(PRO)) { // the files of another version of ViVút Pro
      const cache = await caches.open(PRO), own = Object.values(LARGE);
      for (const { url } of await cache.keys()) if (!own.includes(new URL(url).pathname)) await cache.delete(url);
    }
    await self.clients.claim();
  })());
});

/** The cache for a file of this site, and its name there. */
async function placeOf(path) {
  const cache = LARGE[path] ? PRO : path.startsWith(ASSETS) ? ASSETS : path.startsWith(VOICE) ? VOICE : PAGES;
  return [await caches.open(cache), LARGE[path] ?? path];
}

const arriving = new Set(); // what is on its way into a cache, so that nobody asks for it a second time
function put(cache, name, answer) {
  const done = cache.put(name, answer).finally(() => arriving.delete(done));
  arriving.add(done);
  return done;
}

/** What is not there yet. Files that the page has just used come from the cache of the browser. */
async function keep(paths) {
  await Promise.allSettled(arriving);
  for (const path of paths) {
    const [cache, name] = await placeOf(path);
    if (await cache.match(name, { ignoreVary: true })) continue;
    const answer = await fetch(path);
    if (!answer.ok) throw new Error(`${path}: ${answer.status}`);
    await cache.put(name, answer);
  }
}

// Once somebody has loaded the voice, everything else is small in comparison. The code of ViVút Pro has another address in every version
// of the site: whoever has its model already gets that, too.
self.addEventListener('message', (event) => {
  if (event.data === 'keep pro') event.waitUntil(keep(PRO_FILES).catch(() => {}));
  if (event.data === 'keep everything') event.waitUntil((async () => {
    await keep([...VOICE_FILES, ...ALL_PAGES]);
    if (await caches.match(LARGE[`${VOICE}/src/pro/model.bin`], { cacheName: PRO })) await keep(PRO_FILES);
  })().catch(() => {}));
});

self.addEventListener('fetch', (event) => {
  const { request } = event, { origin, pathname } = new URL(request.url);
  if (request.method !== 'GET' || origin !== location.origin) return;
  if (pathname.startsWith(ASSETS) || pathname.startsWith(VOICE)) {
    event.respondWith((async () => {
      const [cache, name] = await placeOf(pathname), kept = await cache.match(name, { ignoreVary: true });
      if (kept) return kept;
      const answer = await fetch(request);
      if (answer.status === 200) event.waitUntil(put(cache, name, answer.clone()));
      return answer;
    })());
  } else if (request.mode === 'navigate') {
    event.respondWith((async () => {
      const cache = await caches.open(PAGES);
      try {
        const answer = await fetch(request);
        if (answer.status === 200) event.waitUntil(cache.put(request, answer.clone()));
        return answer;
      } catch (error) {
        const kept = (await cache.match(request, { ignoreSearch: true })) ?? (await cache.match(pathname.startsWith('/en/') ? '/en/' : '/'));
        if (kept) return kept;
        throw error;
      }
    })());
  }
});
