/**
 * The player of the first page in Chrome, with both editions: ViVút Pro is fetched when somebody chooses it and not before, it is there
 * without a network afterwards, also in the next version of the site, and when it cannot be had the light edition goes on.
 *
 * The model of ViVút Pro is a small one with random numbers, which babbles. Hugging Face is this program.
 */
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { existsSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { extname, join } from 'node:path';
import { after, before, test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { chrome, launch, serve } from '../../js/test/browser/chrome.mjs';
import { smallPro } from '../../js/test/helpers.js';
import { ADDRESS } from '../../js/src/pro/sizes.js';

const WEB = fileURLToPath(new URL('..', import.meta.url)), options = { skip: chrome ? false : 'no Chrome here; set CHROME to its path' };
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.svg': 'image/svg+xml' };
const MIXED = 'Chào bạn, see you!', LIGHT = ['Mai Anh', 'Đức Trí', 'Kim Thanh', 'Adam'], PRO = ['Bảo Trang', 'Tiến Đạt', 'Kim Oanh', 'Gia Huy'];
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
let folder, far, own, without, browser, events; // the package, the large files, the site with and without them, and what the browser tells

const build = (site) => promisify(execFile)(process.execPath, ['build.mjs'], { cwd: WEB, env: { ...process.env, VIVUT_JS: folder, VIVUT_SITE: site } });

before(async () => {
  if (!chrome) return;
  ({ folder, far } = smallPro(ADDRESS, { command: true }));
  [own, without] = [join(folder, 'own'), join(folder, 'without')];
  await build(without);
  for (const [name, bytes] of Object.entries(far)) writeFileSync(join(folder, 'src/pro', name), bytes);
  await build(own);
  const { WebSocket } = globalThis;
  globalThis.WebSocket = class extends WebSocket { // launch() keeps the events to itself
    constructor(address) {
      super(address);
      events = this;
    }
  };
  browser = await launch();
  globalThis.WebSocket = WebSocket;
});
after(async () => {
  await browser?.close();
  if (folder) rmSync(folder, { recursive: true, force: true, maxRetries: 5 });
});

/** A site under an address of its own. `asked` has the paths that somebody wanted. The answer for those that `trouble` names breaks off, as soon as `patience` is over. */
async function host(t, site) {
  const control = { site, asked: [], trouble: () => false, patience: null };
  const server = await serve(site, { answer(request, response, path) {
    control.asked.push(path);
    const file = join(control.site, path.endsWith('/') ? `${path}index.html` : path);
    if (control.trouble(path)) Promise.resolve(control.patience).then(() => request.socket.destroy());
    else if (!existsSync(file)) response.writeHead(404).end();
    else {
      const [, policy] = /Content-Security-Policy: (.*)/.exec(readFileSync(join(control.site, '_headers'), 'utf8'));
      response.writeHead(200, { 'content-type': TYPES[extname(file)] ?? 'application/octet-stream', 'content-security-policy': policy.replace('; upgrade-insecure-requests', ''),
        'cache-control': /^\/(assets|vivut)\//.test(path) ? 'public, max-age=31536000, immutable' : 'no-cache' }).end(readFileSync(file));
    }
    return true;
  } });
  let open = true;
  const close = () => open && ((open = false), server.close());
  t.after(close);
  return Object.assign(control, { url: server.url, close, pro: () => control.asked.filter((path) => path.includes('/src/pro/')) });
}

/** The first page with what a person sees and does there. `answer(url)` speaks for all other servers: { status, headers, body }. `elsewhere` has what they were asked for. */
async function visit(t, { url }, { before = '', answer, path = '/' } = {}) {
  const page = await browser.open('about:blank', { before: `addEventListener('securitypolicyviolation', (e) => (window.violations ??= []).push(e.violatedDirective + ' ' + e.blockedURI)); ${before}` });
  let left = false;
  const leave = () => left || ((left = true), page.close());
  t.after(leave);
  page.elsewhere = [];
  const hear = ({ data }) => {
    const { method, params } = JSON.parse(data);
    if (left || method !== 'Fetch.requestPaused') return;
    const { requestId, request } = params, { status = 404, headers = {}, body = '' } = answer?.(request.url) ?? {};
    page.elsewhere.push(request.url);
    page.send('Fetch.fulfillRequest', { requestId, responseCode: status, body: Buffer.from(body).toString('base64'),
      responseHeaders: Object.entries({ 'access-control-allow-origin': '*', ...headers }).map(([name, value]) => ({ name, value })) }).catch(() => {});
  };
  events.addEventListener('message', hear);
  t.after(() => events.removeEventListener('message', hear));
  await page.send('Fetch.enable', { patterns: [{ urlPattern: 'https://*' }] });
  const loaded = new Promise((resolve) => (page.loaded = resolve));
  await page.send('Page.navigate', { url: url + path });
  await loaded;
  const see = () => page.evaluate(() => {
    const words = (selector) => [...document.querySelectorAll(selector)].map((element) => element.firstChild.data.trim()), $ = (selector) => document.querySelector(selector);
    return {
      edition: $('[name=edition]:checked').value, note: $('#edition-note').textContent.replaceAll('\u00a0', ' '), loaded: $('#edition-loaded').textContent, voices: words('#voices label > span'), voice: $('[name=voice]:checked').parentNode.innerText.split('\n')[0].trim(),
      disabled: $('#voices').disabled, samples: words('.examples button:not([hidden])'), button: $('#speak').dataset.state, readout: $('#readout').textContent, text: $('#text').value, violations: window.violations ?? [],
    };
  });
  const until = async (what, seconds = 20) => {
    let seen;
    for (const end = Date.now() + 1000 * seconds; Date.now() < end; await wait(50)) if (what((seen = await see()))) return seen;
    throw new Error(`${what} did not come true: ${JSON.stringify(seen, null, 1)} ${page.errors}`);
  };
  const press = async (selector) => page.click(...await page.evaluate((s) => {
    const element = document.querySelector(s);
    element.scrollIntoView({ block: 'center' });
    const { x, y, width, height } = element.getBoundingClientRect();
    return [x + width / 2, y + height / 2];
  }, selector));
  const key = async (name) => {
    for (const type of ['keyDown', 'keyUp']) await page.send('Input.dispatchKeyEvent', { type, key: name, code: name, windowsVirtualKeyCode: { ArrowLeft: 37, ArrowRight: 39 }[name] });
  };
  return Object.assign(page, {
    see, until, press, key, leave,
    write: (text) => page.evaluate((text) => {
      document.querySelector('#text').value = text;
      document.querySelector('#text').dispatchEvent(new Event('input'));
    }, text),
    choose: (edition) => press(`[name=edition][value=${edition}]`),
    /** Whatever the service worker wants to keep is there. */
    kept: () => page.evaluate(async () => {
      await navigator.serviceWorker.ready;
      for (let before = -1, now = 0; before !== now; await new Promise((resolve) => setTimeout(resolve, 700))) {
        before = now;
        now = 0;
        for (const name of await caches.keys()) now += (await (await caches.open(name)).keys()).length;
      }
      return Promise.all((await caches.keys()).map(async (name) => [name, (await (await caches.open(name)).keys()).map(({ url }) => new URL(url).pathname)])).then(Object.fromEntries);
    }),
  });
}
const heard = ({ button, readout }) => button === 'idle' && /Tạo [\d,]+ giây âm thanh/.test(readout), isReady = ({ voices, disabled }) => voices[0] === PRO[0] && !disabled;

test('ViVút Pro is fetched when it is chosen, brings its voices and a sample, and the text stays', options, async (t) => {
  const site = await host(t, own), page = await visit(t, site, { before: `const { createObjectURL } = URL;
    URL.createObjectURL = (thing) => (thing.type === 'audio/wav' && (window.saved ??= []).push(thing.size), createObjectURL(thing));` });
  const first = await page.see();
  assert.deepEqual([first.edition, first.voices, first.samples[0]], ['light', LIGHT, 'Số tiền']);
  assert.match(first.note, /ViVút Pro .* tải thêm khoảng \d MB, một lần/);
  await page.write(MIXED);
  await page.press('#speak');
  await page.until(heard);
  const caches = await page.kept();
  assert.deepEqual([site.pro(), Object.keys(caches).includes('vivut-pro')], [[], false], 'nothing of ViVút Pro is fetched for somebody who has not chosen it');

  await page.press('#voices label:nth-of-type(4)'); // a man of the South, heard at once
  await page.until(heard);
  await page.choose('pro'); // and so is the other edition
  const { edition, voices, voice, samples, text, note } = await page.until(isReady);
  assert.deepEqual([edition, voices, voice, samples[0], text], ['pro', PRO, 'Gia Huy', 'Việt và Anh', MIXED]);
  assert.match(note, /mỗi lần một khác/);
  await page.until(heard);

  // The file is what was heard. Without a new press of the button nothing is read again.
  const seconds = Number(/Tạo ([\d,]+) giây/.exec((await page.see()).readout)[1].replace(',', '.'));
  await page.press('#save');
  await page.until(({ readout }) => /Đã tạo chao-ban-see-you\.wav/.test(readout));
  assert.ok(Math.abs((await page.evaluate(() => window.saved))[0] / 48000 - seconds) < 0.06);

  // With the keys it is only chosen, and back again it is there at once
  await page.evaluate(() => document.querySelector('[name=edition][value=pro]').focus());
  await page.key('ArrowLeft');
  const back = await page.see();
  assert.deepEqual([back.edition, back.voices, back.voice, back.samples[0], back.text, back.button], ['light', LIGHT, 'Adam', 'Số tiền', MIXED, 'idle']);
  assert.match(back.note, /Bản nhẹ rõ hơn/);
  await page.press('#speak');
  await page.until(heard);
  const asked = site.asked.length;
  await page.choose('pro');
  assert.ok(isReady(await page.see()));
  await page.press('.examples button:not([hidden])');
  const sample = await page.until(({ button }) => button === 'speaking');
  assert.match(sample.text, /The deadline is Friday/);
  await page.press('#speak');
  assert.equal((await page.see()).button, 'idle');
  assert.deepEqual([site.asked.slice(asked).filter((path) => /model/.test(path)), site.pro().filter((path) => path.endsWith('model.bin')).length, sample.violations, page.errors], [[], 1, [], []]);
});

test('while it is on its way, the page says how far it is, and somebody can turn back', options, async (t) => {
  const site = await host(t, own), page = await visit(t, site, { before: `const usual = window.fetch;
    window.fetch = async (url, ...more) => { if (/pro.model/.test(url)) await new Promise((resolve) => (window.goOn = resolve)); return usual(url, ...more); };` });
  await page.choose('pro');
  const waiting = await page.until(({ loaded }) => loaded);
  assert.deepEqual([waiting.edition, waiting.disabled, waiting.voices, waiting.button], ['pro', true, LIGHT, 'idle']);
  assert.match(`${waiting.note} ${waiting.loaded}`, /^Đang tải ViVút Pro\. \d,\d \/ \d,\d MB$/);
  await page.press('#speak');
  assert.equal((await page.see()).button, 'loading');
  await page.choose('light'); // what waited for ViVút Pro is over, and the light edition speaks when it is asked
  const back = await page.see();
  assert.deepEqual([back.edition, back.disabled, back.loaded, back.voices], ['light', false, '', LIGHT]);
  await page.write(MIXED);
  await page.press('#voices label:nth-of-type(2)');
  await page.until(heard);
  await page.evaluate(() => window.goOn());
  await page.until(({ note }) => /Bản nhẹ rõ hơn/.test(note)); // it has come all the same
  assert.deepEqual((await page.see()).voices, LIGHT);
  await page.choose('pro');
  assert.equal((await page.until(isReady)).voice, 'Tiến Đạt');
});

test('without a network: whoever has chosen it has it, also in the next version of the site', options, async (t) => {
  const site = await host(t, own), page = await visit(t, site);
  await page.choose('pro');
  await page.until(isReady);
  const caches = await page.kept();
  assert.equal(caches['vivut-pro'].length, 1);
  assert.match(caches['vivut-pro'][0], /^\/vivut-pro\/[\da-f]{64}$/);
  assert.equal(site.pro().filter((path) => path.endsWith('model.bin')).length, 1);

  // This version goes without the large files: the package looks for them in its own cache, and that is where the site has put them.
  site.site = without;
  await page.leave();
  let isNew = false;
  for (const end = Date.now() + 90000; !isNew && Date.now() < end; await wait(200)) { // the service worker of the old version ends some time after all of its pages are closed
    const next = await visit(t, site);
    await next.press('#text'); // the light edition is loaded, and with it comes the new code of ViVút Pro
    const caches = await next.kept(), folder = await next.evaluate(() => document.documentElement.dataset.package.replace('/src/index.js', ''));
    isNew = Object.keys(caches).length === 4 && caches[folder]?.includes(`${folder}/src/pro/worker.js`);
    await next.leave();
  }
  assert.ok(isNew, 'the new version of the site has taken over');
  await site.close();
  const offline = await visit(t, site);
  await offline.choose('pro');
  await offline.until(isReady);
  await offline.write(MIXED);
  await offline.press('#speak');
  const { note, violations } = await offline.until(heard);
  assert.match(note, /mỗi lần một khác/);
  assert.deepEqual([violations, offline.elsewhere], [[], []]);
});

test('from Hugging Face, when the site does not have the files: the policy allows it, and it is fetched once', options, async (t) => {
  const store = 'https://us.aws.cdn.hf.co/some/place', answer = (url) => ({ [`${ADDRESS}model.bin`]: { status: 302, headers: { location: store } }, [store]: { status: 200, body: far['model.bin'] } })[url];
  const site = await host(t, without), page = await visit(t, site, { answer });
  await page.write(MIXED);
  await page.choose('pro');
  await page.until(isReady);
  await page.press('#speak');
  const { violations } = await page.until(heard);
  assert.deepEqual([page.elsewhere, site.pro().some((path) => path.endsWith('.bin') && !path.endsWith('text.bin')), violations, page.errors], [[`${ADDRESS}model.bin`, store], false, [], []]);
  await page.kept();
  await page.leave();
  await site.close();
  const offline = await visit(t, site);
  await offline.choose('pro');
  await offline.until(isReady);
  assert.deepEqual(offline.elsewhere, []);
});

test('when it cannot be had, the page says so, and the light edition goes on', options, async (t) => {
  const site = await host(t, own), page = await visit(t, site);
  let breakOff;
  Object.assign(site, { trouble: (path) => path.endsWith('/pro/model.bin'), patience: new Promise((resolve) => (breakOff = resolve)) });
  await page.write(MIXED);
  await page.choose('pro');
  await page.press('#speak'); // somebody is waiting for it already
  assert.equal((await page.see()).button, 'loading');
  breakOff();
  const failed = await page.until(({ edition }) => edition === 'light');
  assert.deepEqual([failed.voices, failed.disabled, failed.button, failed.readout, failed.text], [LIGHT, false, 'idle', '', MIXED]);
  assert.match(failed.note, /^Không tải được ViVút Pro, trang vẫn dùng bản nhẹ/);
  await page.press('#speak');
  await page.until(heard);
  site.trouble = () => false;
  await page.choose('pro');
  await page.until(isReady);
  await page.until(heard);
});

test('a sentence of the documentation speaks with ViVút Pro when it is pressed, and nothing is fetched before', options, async (t) => {
  const site = await host(t, own), page = await visit(t, site, { path: '/docs/pro/' }), sentence = '.say[data-voice=kim-oanh]';
  const [x, y] = await page.evaluate((s) => {
    const element = document.querySelector(s);
    element.scrollIntoView({ block: 'center' });
    const box = element.getBoundingClientRect();
    return [box.x + box.width / 2, box.y + box.height / 2];
  }, sentence), state = () => page.evaluate((s) => document.querySelector(s).dataset.state ?? '', sentence);
  await page.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y });
  await wait(500);
  assert.deepEqual([await state(), site.asked.filter((path) => path.startsWith('/vivut/'))], ['', []]);
  await page.click(x, y);
  for (const end = Date.now() + 20000; Date.now() < end && (await state()) !== 'speaking';) await wait(50);
  assert.deepEqual([await state(), page.errors], ['speaking', []]);
  await page.click(x, y);
  assert.equal(await state(), '');
  assert.ok(site.pro().some((path) => path.endsWith('model.bin')) && !site.asked.some((path) => path.endsWith('/src/model.bin')), 'the light edition is not needed for that');
});

test('without SIMD nothing is fetched, and the light edition goes on', options, async (t) => {
  const site = await host(t, own), page = await visit(t, site, { before: 'WebAssembly.validate = () => false;' });
  await page.choose('pro');
  const { edition, voices, note } = await page.until(({ note }) => /không chạy được/.test(note));
  assert.deepEqual([edition, voices, note], ['light', LIGHT, 'Trình duyệt này không chạy được ViVút Pro, trang vẫn dùng bản nhẹ.']);
  assert.ok(!site.pro().some((path) => path.endsWith('.bin')));
  await page.write(MIXED);
  await page.press('#speak');
  await page.until(heard);
});
