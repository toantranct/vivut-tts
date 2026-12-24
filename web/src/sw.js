/**
 * Keeps the pages and the voice for the time without a network. build.mjs fills in the names.
 * Files under a name that contains a version or a hash never change: once kept, they are not asked for again.
 */
const ASSETS = '%ASSETS%', VOICE = '%VOICE%';
const SHELL = ['%SHELL%'], ALL_PAGES = ['%ALL_PAGES%'], VOICE_FILES = ['%VOICE_FILES%'];
const PAGES = `pages ${ASSETS}`, KEPT = [PAGES, ASSETS, VOICE];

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
    await self.clients.claim();
  })());
});

/** What is not there yet. Files that the page has just used come from the cache of the browser. */
async function keep(name, urls) {
  const cache = await caches.open(name), there = new Set((await cache.keys()).map(({ url }) => new URL(url).pathname));
  for (const url of urls) if (!there.has(url)) await cache.add(url);
}

// Once somebody has loaded the voice, everything else is small in comparison.
self.addEventListener('message', (event) => {
  if (event.data === 'keep everything') event.waitUntil(keep(VOICE, VOICE_FILES).then(() => keep(PAGES, ALL_PAGES)).catch(() => {}));
});

self.addEventListener('fetch', (event) => {
  const { request } = event, { origin, pathname } = new URL(request.url);
  if (request.method !== 'GET' || origin !== location.origin) return;
  if (pathname.startsWith(ASSETS) || pathname.startsWith(VOICE)) {
    event.respondWith((async () => {
      const cache = await caches.open(pathname.startsWith(ASSETS) ? ASSETS : VOICE);
      const kept = await cache.match(request, { ignoreVary: true });
      if (kept) return kept;
      const answer = await fetch(request);
      if (answer.status === 200) event.waitUntil(cache.put(request, answer.clone()));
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
