/** Where ViVút Pro gets its model from, and that it is fetched once: with a small random one, and a server of our own. */
import assert from 'node:assert/strict';
import { existsSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { after, before, test } from 'node:test';
import { pathToFileURL } from 'node:url';
import { start } from '../bench/phone.mjs';
import { chrome, launch, serve } from './browser/chrome.mjs';
import { same, smallPro } from './helpers.js';

const asked = [], cache = process.env.VIVUT_CACHE;
let server, address, folder, far, answers = null, pro; // the module of the package in `folder`

before(async () => {
  server = createServer((request, response) => {
    const name = request.url.slice(1), bytes = (answers ?? far)[name];
    asked.push(name);
    response.writeHead(bytes ? 200 : 404, { 'access-control-allow-origin': '*' }).end(bytes);
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  address = `http://127.0.0.1:${server.address().port}/`;
  ({ folder, far } = smallPro(address));
  process.env.VIVUT_CACHE = `${folder}/cache`;
  pro = await import(pathToFileURL(`${folder}/index.js`));
});
after(async () => {
  if (cache === undefined) delete process.env.VIVUT_CACHE;
  else process.env.VIVUT_CACHE = cache;
  server.closeAllConnections();
  await new Promise((resolve) => server.close(resolve));
  rmSync(folder, { recursive: true, force: true, maxRetries: 5 });
});

test('the model is fetched when somebody asks for this edition, once', async () => {
  const light = await pro.ViVut.load();
  assert.deepEqual([asked, light.edition, light.voices.length], [[], 'light', 4]);
  assert.throws(() => light.stream('a', { seed: 1 }), /Unknown option "seed"/);
  const seen = [], first = await pro.ViVut.load({ edition: 'pro', voice: 'gia-huy', onProgress: ({ loaded, total }) => seen.push(loaded / total) });
  assert.deepEqual([asked.splice(0), first.edition, first.voices.map((v) => v.id)], [['model.bin'], 'pro', ['bao-trang', 'tien-dat', 'kim-oanh', 'gia-huy']]);
  assert.ok(seen.at(-1) === 1 && seen.every((x, i) => !i || x >= seen[i - 1]));
  const second = await pro.ViVut.load({ edition: 'pro', voice: 'Gia Huy' }), sounds = [];
  for (const tts of [first, second]) sounds.push((await tts.speak('Xin chào [cười] bạn!', { seed: 2 })).samples);
  assert.deepEqual(asked.splice(0), ['sounds-gia-huy.bin']);
  assert.ok(same(...sounds));
  assert.equal(readdirSync(`${folder}/cache/pro-js`).length, 2);
  assert.ok(!same((await first.speak('Xin chào')).samples, (await first.speak('Xin chào')).samples), 'without a seed every reading is another one');
  for (const tts of [light, first, second]) tts.close();
});

test('what is not the right file is not used, and not kept', async () => {
  rmSync(`${folder}/cache`, { recursive: true });
  const other = Buffer.from(far['model.bin']);
  other[5000] ^= 1;
  for (const [bytes, message] of [[other, /model.bin is not the file that belongs to this version/], [other.subarray(0, 9000), /is not the file that belongs/], [Buffer.concat([other, other]), /is longer than the \d+ bytes/], [undefined, /could not be loaded: 404/]]) {
    answers = { 'model.bin': bytes };
    await assert.rejects(pro.ViVut.load({ edition: 'pro' }), message);
    assert.ok(!existsSync(`${folder}/cache`));
  }
  answers = null;
});

test('a damaged file in the cache is fetched again', async () => {
  rmSync(`${folder}/cache`, { recursive: true, force: true });
  (await pro.ViVut.load({ edition: 'pro' })).close();
  const [name] = readdirSync(`${folder}/cache/pro-js`), path = `${folder}/cache/pro-js/${name}`, bytes = readFileSync(path);
  writeFileSync(path, Buffer.alloc(bytes.length));
  asked.length = 0;
  for (const wanted of [['model.bin'], []]) {
    (await pro.ViVut.load({ edition: 'pro' })).close();
    assert.deepEqual(asked.splice(0), wanted);
  }
  assert.ok(readFileSync(path).equals(bytes));
});

test('somebody else can have the files, and mistakes are told at once', async () => {
  asked.length = 0;
  const { ViVut } = pro;
  await assert.rejects(ViVut.load({ edition: 'large' }), /Unknown edition "large". Available: light, pro/);
  answers = Object.fromEntries(Object.entries(far).map(([name, bytes]) => [`own/pro/${name}`, bytes]));
  for (const name of ['text.bin', 'pro/text.bin']) answers[`own/${name}`] = readFileSync(`${folder}/${name}`);
  (await ViVut.load({ edition: 'pro', baseUrl: `${address}own` })).close();
  assert.deepEqual(asked.splice(0).sort(), ['own/pro/model.bin', 'own/pro/text.bin', 'own/text.bin']);
  for (const [name, bytes] of Object.entries(far)) [answers[name], answers[`own/pro/${name}`]] = [bytes, undefined]; // a copy of the package does not have them
  rmSync(`${folder}/cache`, { recursive: true, force: true });
  (await ViVut.load({ edition: 'pro', baseUrl: `${address}own/` })).close();
  assert.deepEqual(asked.splice(0).sort(), ['model.bin', 'own/pro/model.bin', 'own/pro/text.bin', 'own/text.bin']);
  (await ViVut.load({ edition: 'pro', baseUrl: folder })).close(); // a folder of this machine
  assert.deepEqual(asked.splice(0), [], 'it is in the cache now');
  answers = null;
  await assert.rejects(ViVut.load({ edition: 'pro', baseUrl: `${address}nowhere/` }), /text.bin could not be loaded: 404/);
  await assert.rejects(ViVut.load({ edition: 'pro', voice: 'adam' }), /Unknown voice "adam". Available: bao-trang, tien-dat, kim-oanh, gia-huy/);
  for (const [status, body] of [[200, '<!DOCTYPE html><title>Not here</title>'], [403, 'AccessDenied']]) { // servers that do not say 404 for what they do not have
    rmSync(`${folder}/cache`, { recursive: true, force: true });
    const other = createServer((request, response) => {
      const name = request.url.slice(1), own = /text\.bin$/.test(name);
      response.writeHead(own ? 200 : status).end(own ? readFileSync(`${folder}/${name}`) : body);
    });
    await new Promise((resolve) => other.listen(0, '127.0.0.1', resolve));
    asked.length = 0;
    (await ViVut.load({ edition: 'pro', baseUrl: `http://127.0.0.1:${other.address().port}/` })).close();
    assert.deepEqual(asked, ['model.bin'], `${status}`);
    other.closeAllConnections();
    await new Promise((resolve) => other.close(resolve));
  }
  const { Module } = WebAssembly;
  WebAssembly.Module = class { constructor() { throw new WebAssembly.CompileError('the policy forbids it'); } }; // as in a page, where validate() still says yes
  asked.length = 0;
  await assert.rejects(ViVut.load({ edition: 'pro' }), { code: 'NO_SIMD', message: /Safari has it since version 16.4.*The light edition speaks here, too/ });
  WebAssembly.Module = Module;
  assert.deepEqual(asked, [], 'nothing is fetched for that');
});

test('the server for our phones gives out the package and its page, and nothing else', async () => {
  const told = [], phones = await start(0, '127.0.0.1', (text) => told.push(text)), { port } = phones.address(), get = (path, init) => fetch(`http://127.0.0.1:${port}${path}`, init);
  try {
    for (const [path, type] of [['/', 'text/html; charset=utf-8'], ['/src/index.js', 'text/javascript'], ['/slow/50000/src/pro/live.js', 'text/javascript'], ['/src/text.bin', 'application/octet-stream']]) {
      const answer = await get(path);
      assert.deepEqual([answer.status, answer.headers.get('content-type'), answer.headers.get('cache-control')], [200, type, 'no-store'], path);
      await answer.arrayBuffer();
    }
    assert.equal(await (await get('/slow/50000/src/pro/live.js')).text(), await (await get('/src/pro/live.js')).text());
    for (const [accepted, encoding] of [['gzip, deflate, br, zstd', 'br'], ['gzip, deflate', 'gzip'], ['identity', null]]) { // a phone, which has no https here, takes no Brotli
      const answer = await get('/', { headers: { 'accept-encoding': accepted } });
      assert.equal(answer.headers.get('content-encoding'), encoding);
      assert.match(await answer.text(), /ViVút trên điện thoại/);
    }
    for (const path of ['/package.json', '/src/../package.json', '/src/%2e%2e/package.json', '/src/..%2fpackage.json', '/src/..%5cpackage.json', '/src', '/src/', '/src/nothing.js', '/bench/phone.mjs', '/slow/1/README.md', '//etc/passwd', '/%00']) {
      assert.equal((await get(path)).status, 404, path);
    }
    assert.equal((await get('/report', { method: 'POST', body: 'Nhanh: 50 lần' })).status, 204);
    assert.deepEqual(told, ['Nhanh: 50 lần']);
  } finally {
    phones.closeAllConnections();
    phones.close();
  }
});

test('in a page: the Worker, the cache of the browser, and laughs', { skip: chrome ? false : 'no Chrome here; set CHROME to its path' }, async () => {
  const site = await serve(folder, { answer: (_, response, path) => path === '/' && response.writeHead(200, { 'content-type': 'text/html' }).end('<!DOCTYPE html><title>t</title><link rel="icon" href="data:,">') });
  const browser = await launch('--autoplay-policy=no-user-gesture-required');
  try {
    asked.length = 0;
    for (const wanted of [['model.bin', 'sounds-tien-dat.bin'], []]) { // the second page finds all of it in the cache
      const page = await browser.open(`${site.url}/`), { edition, voices, words, same, gap, played, light } = await page.evaluate(async () => {
        const { ViVut } = await import('/index.js'), tts = await ViVut.load({ edition: 'pro', voice: 'tien-dat' });
        let gap = 0, last = performance.now();
        const timer = setInterval(() => ([gap, last] = [Math.max(gap, performance.now() - last), performance.now()]), 1);
        const [a, b] = [await tts.speak('Xin chào [cười] bạn, see you!', { seed: 1 }), await tts.speak('Xin chào [cười] bạn, see you!', { seed: 1 })];
        clearInterval(timer);
        const playing = tts.play((async function* () { yield 'Chào bạn. '; yield '[vui] Vui quá!'; })(), { seed: 3 }), played = await playing.finished;
        return { edition: tts.edition, voices: tts.voices.length, words: a.words.map((w) => w.text), same: a.samples.every((x, i) => x === b.samples[i]), gap, played, light: (await ViVut.load()).voices[0].id };
      });
      assert.deepEqual([edition, voices, words.join(' '), same, played, light, page.errors], ['pro', 4, 'Xin chào bạn, see you!', true, true, 'mai-anh', []]);
      assert.ok(gap < 200, `the page stood still for ${gap} ms`);
      assert.deepEqual(asked.splice(0), wanted);
      await page.close();
    }
    // What only the Worker finds out arrives with its code, so that a page can take the light edition.
    writeFileSync(`${folder}/pro/worker.js`, `WebAssembly.compile = async () => { throw new WebAssembly.CompileError(); };\n${readFileSync(`${folder}/pro/worker.js`, 'utf8')}`);
    const page = await browser.open(`${site.url}/`);
    assert.equal(await page.evaluate(async () => (await import('/index.js')).ViVut.load({ edition: 'pro' }).then(() => 'loaded', ({ code }) => code)), 'NO_SIMD');
    await page.close();
  } finally {
    await browser.close();
    await site.close();
  }
});
