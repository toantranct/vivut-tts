/**
 * The package and the website in a browser of the environment: BROWSER=firefox node --test test/real.test.js
 * (chrome, firefox, safari, iphone; see browser/webdriver.mjs). .github/workflows/browsers.yml runs it on GitHub's machines.
 */
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { appendFileSync, existsSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { ViVut } from '../src/index.js';
import { serve } from './browser/chrome.mjs';
import { start } from './browser/webdriver.mjs';

const { BROWSER, DEVICE, GITHUB_STEP_SUMMARY } = process.env, wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const TEXT = 'Hôm nay trời đẹp quá, chúng ta cùng đi dạo và kể cho nhau nghe một câu chuyện nhé!', LOUD = 0.003;
const CSP = "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; connect-src 'self'; img-src data:; style-src 'self'";
const SITE = fileURLToPath(new URL('../../web/dist/site/', import.meta.url));

/** Pages of this folder under a strict policy, the sound that Node makes, and an answer that comes word by word. */
async function package_() {
  const { samples } = await (await ViVut.load()).speak(TEXT);
  return serve(fileURLToPath(new URL('..', import.meta.url)), { headers: (path) => (path.endsWith('.html') ? { 'content-security-policy': CSP } : {}), answer(request, response, path) {
    if (path === '/real/sound') response.writeHead(200, { 'content-type': 'application/octet-stream' }).end(Buffer.from(samples.buffer));
    else if (path === '/real/events') {
      response.writeHead(200, { 'content-type': 'text/event-stream' });
      (async () => {
        for (const content of TEXT.split(/(?<= )/)) {
          response.write(`data: ${JSON.stringify({ choices: [{ delta: { content } }] })}\n\n`);
          await wait(40);
        }
        response.end('data: [DONE]\n\n');
      })();
    } else return false;
    return true;
  } });
}

/** What the telephone shows, as a small picture in the log: SCREEN and base64. */
function show() {
  const file = join(tmpdir(), 'screen');
  try {
    execFileSync('xcrun', ['simctl', 'io', DEVICE, 'screenshot', `${file}.png`]);
    execFileSync('sips', ['-Z', '800', '-s', 'format', 'jpeg', '-s', 'formatOptions', '35', `${file}.png`, '--out', `${file}.jpg`]);
    for (const part of readFileSync(`${file}.jpg`).toString('base64').match(/.{1,2000}/g)) console.error(`SCREEN ${part}`);
  } catch (error) {
    console.error(`No picture: ${error.message}`);
  }
}

/** The website as it is built, with an ear in its first page. */
const website = () => serve(SITE, { answer(request, response, path) {
  if (path === '/ear.js') response.writeHead(200, { 'content-type': 'text/javascript' }).end(readFileSync(new URL('browser/ear.js', import.meta.url)));
  else if (path === '/') {
    const policy = /Content-Security-Policy: (.*)/.exec(readFileSync(`${SITE}_headers`, 'utf8'))?.[1].replace('; upgrade-insecure-requests', '') ?? '';
    response.writeHead(200, { 'content-type': 'text/html; charset=utf-8', 'content-security-policy': policy });
    response.end(readFileSync(`${SITE}index.html`, 'utf8').replace(/<head>/, '<head><script src="/ear.js"></script>'));
  } else if (existsSync(`${SITE}${path.slice(1)}/index.html`)) response.writeHead(200, { 'content-type': 'text/html; charset=utf-8' }).end(readFileSync(`${SITE}${path.slice(1)}/index.html`));
  else return false;
  return true;
} });

test(`the voice in ${BROWSER ?? 'a real browser'}`, { skip: BROWSER ? false : 'set BROWSER to chrome, firefox, safari or iphone', timeout: 900000 }, async (t) => {
  const server = await package_();
  t.after(() => server.close()); // whatever happens: an open server would keep the program alive
  const browser = await start(BROWSER), page = `${server.url.replace('127.0.0.1', 'localhost')}/test/browser/real.html`, seen = {};
  t.after(() => browser.close());
  t.diagnostic(`${browser.version}, ${browser.platform}`);
  let arrives = true; // whether clicks do
  /** One step. What is new in the page is told, whether it was right or not, and the next one is taken in any case. */
  const step = (name, f, { touch = false } = {}) => t.test(name, { skip: touch && !arrives && 'no click arrives here' }, async (t) => {
    try {
      await f();
    } finally {
      const state = await browser.ask(() => window.state).catch((error) => ({ gone: error.message }));
      for (const [key, value] of Object.entries(state ?? {})) if (JSON.stringify(seen[key]) !== JSON.stringify(value)) t.diagnostic(`${key}: ${JSON.stringify(value)}`);
      Object.assign(seen, state);
    }
  });
  const open = async (more = '') => {
    await browser.open(page + more);
    assert.ok(await browser.until(() => window.state?.ready, 60), 'the voice was not loaded within a minute');
  };
  const press = async (id) => {
    await browser.ask((id) => window.enlarge(id), id);
    await browser.click(`#${id}`);
  };
  const heard = (sound, least) => {
    assert.ok(sound, 'nothing was said');
    assert.ok(sound.loudest > LOUD && sound.sound > 0, `silence: ${sound.loudest}`);
    assert.ok(sound.time > least, `only ${sound.time} s`);
  };

  await step('the sound is that of Node, and how fast it is', async () => { // without any touch
    await open();
    await browser.ask(() => void window.measure());
    const { same, speed, engine } = await browser.until(() => window.state.same !== undefined && window.state, 180);
    assert.notEqual(engine, 'javascript', 'this browser has refused the kernels in WebAssembly'); // it would still speak, but 20 times slower
    assert.ok(speed.work > 0);
    assert.ok(same < 1e-3, String(same));
  });
  await t.test('a click arrives', async (t) => {
    const touches = () => browser.ask(() => window.state.touches.splice(0));
    await open();
    await browser.click('#nothing');
    await wait(1000);
    const small = await touches(), size = await browser.ask((id) => window.enlarge(id), 'nothing');
    await browser.click('#nothing');
    await browser.until(() => window.state.touches.some((touch) => /^click/.test(touch)), 10);
    const large = await touches();
    arrives = large.some((touch) => /^click .* on nothing$/.test(touch));
    t.diagnostic(`on a small button: ${small.join('; ') || 'nothing'}`);
    t.diagnostic(`on one as large as the page (${size}): ${large.join('; ') || 'nothing'}`);
    if (arrives) return;
    console.error('No click arrives at this page, although the driver says that it has clicked: what needs a touch is left out.');
    if (BROWSER === 'iphone') show();
  });
  await step('what is said before the first touch is heard after it', async () => {
    await open('?early');
    await wait(800);
    seen.touch = !(await browser.ask(() => window.state.early.started)); // whether this browser wants one
    await press('nothing');
    const early = await browser.until(() => window.state.early.finished !== null && window.state.early);
    assert.equal(early.finished, true);
    heard(early, 0.8);
  }, { touch: true });
  await step('a click, and then an answer that takes a while: the first sound of the page comes without another touch', async () => {
    await open();
    await press('late');
    const late = await browser.until(() => window.state.late?.finished != null && window.state.late);
    assert.equal(late.finished, true);
    heard(late, 0.6);
  }, { touch: true });
  await step('play() from a click: sound, words and the end', async () => {
    await press('say');
    const say = await browser.until(() => window.state.say?.finished != null && window.state.say);
    assert.equal(say.finished, true);
    heard(say, 3);
    assert.equal(say.words, 19);
  }, { touch: true });
  await step('stop() is silent', async () => {
    await press('long');
    await browser.until(() => window.state.long?.words > 2);
    await press('stop');
    await browser.until(() => window.state.after !== undefined);
    const { long, after } = await browser.ask(() => window.state);
    heard(long, 0.3);
    assert.equal(long.finished, false);
    assert.ok(after < LOUD, `${after} after stop()`);
  }, { touch: true });
  await step('a second play() ends the first', async () => {
    await press('twice');
    await browser.until(() => window.state.two?.finished != null);
    const { one, two } = await browser.ask(() => window.state);
    assert.deepEqual([one.finished, two.finished], [false, true]);
    heard(two, 0.6);
  }, { touch: true });
  await step('the answer of fetch, while it comes', async () => {
    await press('fetch');
    const answer = await browser.until(() => window.state.fetch?.finished != null && window.state.fetch);
    assert.equal(answer.finished, true);
    heard(answer, 3);
    assert.equal(answer.words, 19);
  }, { touch: true });
  await step('nothing went wrong on the way, also under a strict policy', async () => assert.deepEqual(await browser.ask(() => window.state.problems), []));

  await t.test('the button "Nghe" of the website', { skip: arrives ? !existsSync(`${SITE}index.html`) && 'the website is not built' : 'no click arrives here' }, async (t) => {
    const site = await website();
    try {
      await browser.open(`${site.url.replace('127.0.0.1', 'localhost')}/`);
      // The driver of the iPhone does not always hit small things, see above. The other browsers have to find the button as it is.
      if (BROWSER === 'iphone') await browser.ask(() => void (document.querySelector('#speak').style.cssText = 'position: fixed; inset: 0; width: 100%; height: 100%; z-index: 99999'));
      const pressed = Date.now();
      await browser.click('#speak');
      const loud = await browser.until((least) => (window.level() > least ? window.level() : 0), 30, LOUD);
      seen.site = Date.now() - pressed;
      await browser.until(() => document.querySelector('#speak').dataset.state === 'idle', 30);
      const [readout, state] = await browser.ask(() => [document.querySelector('#readout').textContent, document.querySelector('#speak').dataset.state]);
      t.diagnostic(`loudness ${loud}, sound after ${seen.site} ms, "${readout}"`);
      assert.ok(loud > LOUD, `silence; the page says "${readout}"`);
      assert.equal(state, 'idle');
    } finally {
      await site.close();
    }
  });
  await step('the voice goes on while the page is hidden', async () => { // the last one, because an iPhone may lose its driver here
    await open();
    await press('long');
    await wait(500);
    if (BROWSER === 'iphone') { // somebody looks into the settings of the telephone
      execFileSync('xcrun', ['simctl', 'launch', DEVICE, 'com.apple.Preferences']);
      await wait(2000);
      execFileSync('xcrun', ['simctl', 'launch', DEVICE, 'com.apple.mobilesafari']);
    } else await browser.hide(2000);
    if (!(await browser.until(() => window.state.long.finished !== null, 15))) await press('nothing'); // an iPhone may want a touch now
    const long = await browser.until(() => window.state.long.finished !== null && window.state.long);
    assert.equal(long.finished, true);
    heard(long, 6);
  }, { touch: true });

  if (GITHUB_STEP_SUMMARY && seen.speed) {
    if (!existsSync(GITHUB_STEP_SUMMARY) || !readFileSync(GITHUB_STEP_SUMMARY, 'utf8').includes('| Browser |')) {
      appendFileSync(GITHUB_STEP_SUMMARY, '| Browser | Engine | Milliseconds of work for a second of speech, median (best) | Times faster than speech | First chunk of a text | From the click to the sound | Loading |\n|---|---|---|---|---|---|---|\n');
    }
    const { engine, speed, say, load } = seen, ms = (x) => `${Math.round(x)} ms`;
    appendFileSync(GITHUB_STEP_SUMMARY, `| ${browser.version}, ${browser.platform} | ${engine} | ${speed.work.toFixed(1)} (${speed.best.toFixed(1)}) | ${Math.round(1000 / speed.work)} | ${ms(speed.first)} | ${say ? ms(say.sound) : ''} | ${ms(load)} |\n`);
  }
});
