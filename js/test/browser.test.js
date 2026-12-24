/** The package in Chrome, if there is one: the Worker, playback, strict policies, and what goes wrong in browsers. */
import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { ViVut } from '../src/index.js';
import { chrome, launch, serve } from './browser/chrome.mjs';

const CSP = "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; connect-src 'self'; style-src 'none'; img-src data:";
const options = { skip: chrome ? false : 'no Chrome here; set CHROME to its path' };
const TEXT = 'Hôm nay trời đẹp quá, chúng ta cùng đi dạo và kể cho nhau nghe một câu chuyện nhé!';
let server, other, browser, strict = [], asked = []; // the last two: what the page and the CDN were asked for

/** Runs in the page: things that several tests need. */
const TOOLS = `
  addEventListener('securitypolicyviolation', (e) => (window.violations ??= []).push(e.violatedDirective + ' ' + e.blockedURI));
  window.get = async (options) => (await import('/src/index.js')).ViVut.load(options);
  window.join = (chunks) => { const all = new Float32Array(chunks.reduce((n, c) => n + c.length, 0)); chunks.reduce((at, c) => (all.set(c, at), at + c.length), 0); return all; };
  window.hash = (samples) => { let h = 0; for (const x of new Int32Array(samples.buffer, samples.byteOffset, samples.length)) h = (Math.imul(h, 31) + x) | 0; return h; };
  /** What really comes out of a node: it is recorded in the thread of the sound, where nothing is lost on a busy computer. */
  window.record = async (rate) => {
    const context = new AudioContext(rate ? { sampleRate: rate } : {}), input = context.createGain(), heard = [];
    await context.audioWorklet.addModule('/recorder.js');
    const tap = new AudioWorkletNode(context, 'recorder');
    tap.port.onmessage = (e) => heard.push(e.data);
    input.connect(tap).connect(context.destination);
    return { input, context, sound: async () => { await new Promise((r) => setTimeout(r, 300)); return join(heard); } };
  };
  /** The place of the first loud sample. */
  window.begin = (samples, least = 1e-3) => samples.findIndex((x) => Math.abs(x) > least);
`;

before(async () => {
  if (!chrome) return;
  const answer = (request, response, path) => {
    strict.push(path);
    if (path === '/' || path === '/no-worker') {
      response.writeHead(200, { 'content-type': 'text/html', 'content-security-policy': path === '/' ? CSP : CSP.replace("worker-src 'self'", "worker-src 'none'") })
        .end('<!DOCTYPE html><title>t</title><link rel="icon" href="data:,"><script src="/tools.js"></script>');
    } else if (path === '/site/worker.js') { // of the site, and none of ours
      response.writeHead(200, { 'content-type': 'text/javascript' }).end("postMessage('something else');");
    } else if (path.startsWith('/mixed/')) { // a cache has kept this file of an older version
      const code = readFileSync(new URL(`../src/${path.slice(7)}`, import.meta.url), 'utf8');
      response.writeHead(200, { 'content-type': 'text/javascript' }).end(path.endsWith('remote.js') ? code.replace(/const VERSION = '[^']*/, "const VERSION = '0.9.0") : code);
    } else if (path === '/late/model.bin') setTimeout(() => response.writeHead(404).end(), 500); // when the Worker has long been at work
    else if (path.startsWith('/late/')) response.writeHead(200, { 'content-type': path.endsWith('.js') ? 'text/javascript' : 'application/octet-stream' }).end(readFileSync(new URL(`../src/${path.slice(6)}`, import.meta.url)));
    else if (path.startsWith('/site/')) { // the package, moved by a bundler that knows nothing of Workers
      const file = new URL(`../src/${path.slice(6)}`, import.meta.url);
      if (!existsSync(file)) return false;
      response.writeHead(200, { 'content-type': path.endsWith('.js') ? 'text/javascript' : 'application/octet-stream' }).end(readFileSync(file));
    } else if (path.startsWith('/answer/')) {
      const words = TEXT.split(/(?<= )/), [type, body] = {
        text: ['text/plain; charset=utf-8', words],
        events: ['text/event-stream', words.map((content) => `data: ${JSON.stringify({ choices: [{ delta: { content } }] })}\n\n`)],
        lines: ['application/x-ndjson', words.map((content) => `${JSON.stringify({ message: { content } })}\n`)],
        json: ['application/json', ['{}']],
        page: ['text/html', ['<!DOCTYPE html>']],
      }[path.slice(8)] ?? [];
      if (!type) return false;
      response.writeHead(200, { 'content-type': type });
      for (const piece of body) response.write(piece);
      response.end();
    } else if (path === '/recorder.js') {
      response.writeHead(200, { 'content-type': 'text/javascript' }).end(`registerProcessor('recorder', class extends AudioWorkletProcessor {
        process([[channel]]) { this.port.postMessage(channel ? channel.slice() : new Float32Array(128)); return true; }
      });`);
    } else if (path === '/tools.js') response.writeHead(200, { 'content-type': 'text/javascript' }).end(TOOLS);
    else return false;
    return true;
  };
  const folder = fileURLToPath(new URL('..', import.meta.url));
  const cdn = (request, response, path) => { // it has the package under a name with its version, and answers for the name alone, too
    asked.push(path);
    const name = /^\/npm\/vivut@[\w.-]+(\/src\/[^?]*)?$/.exec(path);
    if (!name) return false;
    response.writeHead(200, { 'content-type': path.endsWith('.bin') ? 'application/octet-stream' : 'text/javascript', 'access-control-allow-origin': '*' })
      .end(readFileSync(new URL(`..${name[1] ?? '/src/global.js'}`, import.meta.url)));
    return true;
  };
  [server, other, browser] = await Promise.all([serve(folder, { answer }), serve(folder, { answer: cdn }),
    launch('--autoplay-policy=no-user-gesture-required')]);
});
after(async () => {
  await browser?.close();
  await Promise.all([server?.close(), other?.close()]);
});

const open = () => browser.open(server.url);

test('under a strict policy, in a Worker of its own: the same sound as in Node', options, async () => {
  const page = await open(), node = await (await ViVut.load()).speak(TEXT);
  const seen = await page.evaluate(async (text, samples) => {
    const progress = [], tts = await get({ onProgress: (p) => progress.push(p) }), audio = await tts.speak(text), chunks = [];
    for await (const chunk of tts.stream(text)) chunks.push(chunk);
    const wav = audio.toWav(), most = audio.samples.reduce((m, x, i) => Math.max(m, Math.abs(x - samples[i])), 0);
    return { most, same: hash(audio.samples) === hash(join(chunks)), words: audio.words.length, wav: [wav instanceof Blob, wav.size], progress, voices: tts.voices.length,
      violations: window.violations ?? [], isolated: crossOriginIsolated };
  }, TEXT, Array.from(node.samples));
  assert.ok(seen.same && seen.most < 1e-4, `${seen.same} ${seen.most}`); // sines of two versions of V8 differ in the last bit
  assert.deepEqual([seen.words, seen.voices, seen.violations, seen.isolated], [19, 4, [], false]);
  assert.deepEqual(seen.wav, [true, 44 + 2 * node.samples.length]);
  assert.ok(seen.progress.length >= 3 && seen.progress.at(-1).loaded === seen.progress.at(-1).total);
  assert.deepEqual(page.errors, []);
  assert.ok(strict.includes('/src/worker.js') && !strict.some((path) => path.includes('sounds-')), strict.join(' '));
  await page.close();
});

test('what is heard is the sound without a gap or a click, at the rates of all sound cards', options, async () => {
  const page = await open();
  for (const rate of [24000, 44100, 48000]) {
    const { exact, worst, words, time } = await page.evaluate(async (text, rate) => {
      const { Resampler } = await import('/src/player.js'), tts = await get(), whole = (await tts.speak(text)).samples;
      const { input, sound } = await record(rate), chunks = [], playing = tts.play(text, { destination: input, onChunk: (c) => chunks.push(c) });
      await playing.finished;
      const heard = await sound(), resampler = new Resampler(rate);
      const wanted = rate === 24000 ? whole : join([resampler.push(whole), resampler.push(new Float32Array(16))]);
      // Both begin with the same silence, so compare from the first sound on.
      const a = begin(heard), b = begin(wanted);
      let worst = 0;
      for (let i = -20; i < wanted.length - b - 20; i++) worst = Math.max(worst, Math.abs(heard[a + i] - wanted[b + i]));
      return { worst, exact: hash(join(chunks)) === hash(whole), words: playing.words.length, time: playing.currentTime - whole.length / 24000 };
    }, TEXT, rate);
    assert.ok(worst < 1e-6, `${rate} Hz: ${worst}`);
    assert.deepEqual([exact, words, Math.abs(time) < 256 / rate], [true, 19, true], `${rate} Hz: ${time}`); // the clock goes in blocks of 128 samples
  }
  await page.close();
});

test('the resampler keeps all that can be heard, and does not keep the page', async () => {
  const { Resampler } = await import('../src/player.js');
  for (const rate of [48000, 44100, 44099, 192000]) {
    const resampler = new Resampler(rate), second = new Float32Array(24000).fill(0.5), start = performance.now();
    for (let i = 0; i < 10; i++) assert.ok(resampler.push(second).every((x, n) => (!i && n < 0.001 * rate) || Math.abs(x - 0.5) < 0.002));
    const time = performance.now() - start;
    assert.ok(time < 0.02 * rate, `${time} ms for 10 s at ${rate} Hz`); // it took 60 ms for every second
  }
  for (const rate of [44100, 48000, 22050]) {
    for (const hz of [200, 3000, 9000]) {
      const tone = Float32Array.from({ length: 9600 }, (_, i) => Math.sin((2 * Math.PI * hz * i) / 24000)), resampler = new Resampler(rate), parts = [];
      for (let at = 0; at < tone.length; at += 700) parts.push(...resampler.push(tone.subarray(at, at + 700)));
      let worst = 0; // sample n is the time n / rate
      for (let n = 200; n < parts.length - 200; n++) worst = Math.max(worst, Math.abs(parts[n] - Math.sin((2 * Math.PI * hz * n) / rate)));
      assert.ok(worst < 0.02, `${hz} Hz at ${rate}: ${worst}`);
    }
  }
});

test('stop() is silent within 50 ms and does not disturb another speech', options, async () => {
  const page = await open();
  const seen = await page.evaluate(async (text) => {
    const tts = await get(), { input, context, sound } = await record(24000), second = await record(24000);
    const one = tts.play(text, { destination: input }), two = tts.play(text, { destination: second.input, voice: 'adam' });
    await Promise.all([one.started, two.started]);
    await new Promise((r) => setTimeout(r, 700));
    const at = one.currentTime;
    one.stop();
    one.stop();
    await one.finished;
    const heard = await sound(), first = begin(heard), last = heard.length - 1 - begin(heard.slice().reverse(), 0);
    await two.finished;
    const whole = await tts.speak(text, { voice: 'adam' }), other = await second.sound();
    let worst = 0;
    const a = begin(other), b = begin(whole.samples);
    for (let i = 0; i < whole.samples.length - b - 20; i++) worst = Math.max(worst, Math.abs(other[a + i] - whole.samples[b + i]));
    return { after: (last - first) / 24000 - at, worst, state: context.state };
  }, TEXT);
  assert.ok(seen.after < 0.05, `${seen.after} s`);
  assert.ok(seen.worst < 1e-6);
  await page.close();
});

test('a new play ends the one before it on the same output', options, async () => {
  const page = await open();
  const seen = await page.evaluate(async (text) => {
    const tts = await get(), { input, sound } = await record(24000), whole = (await tts.speak('Xin chào các bạn.')).samples;
    const one = tts.play(text, { destination: input });
    while (one.currentTime < 0.4) await new Promise((r) => setTimeout(r, 10)); // the clock of a sound card may be slower than ours
    const two = tts.play('Xin chào các bạn.', { destination: input });
    await one.finished;
    const time = one.currentTime;
    await two.finished;
    const heard = await sound();
    // The second one alone is in the end of the recording.
    let most = Infinity;
    const b = begin(whole), tail = heard.length - 1 - begin(heard.slice().reverse(), 0);
    for (let at = tail - whole.length - 9600; at < tail - b && most > 1e-6; at++) {
      let worst = 0;
      for (let i = 0; i < whole.length - b - 40 && worst < most; i += 7) worst = Math.max(worst, Math.abs((heard[at + i] ?? 1) - whole[b + i]));
      most = Math.min(most, worst);
    }
    const [a, c] = [tts.play(text), tts.play('Xin chào.')]; // the loudspeaker, twice in the same moment
    await a.finished;
    await c.finished;
    return { later: one.currentTime - time, time, most, first: a.currentTime, second: c.currentTime };
  }, TEXT);
  assert.ok(seen.later === 0 && seen.time > 0.3 && seen.time < 2 && seen.first === 0 && seen.second > 0.4, JSON.stringify(seen));
  assert.ok(seen.most < 1e-6, `${seen.most}`);
  assert.deepEqual(page.errors, []);
  await page.close();
});

test('a text that is still being written is heard at once', options, async () => {
  const page = await open();
  const seen = await page.evaluate(async (text) => {
    async function* model() {
      for (const word of text.split(' ')) {
        await new Promise((r) => setTimeout(r, 40));
        yield { choices: [{ delta: { content: `${word} ` } }] };
      }
    }
    const tts = await get(), start = performance.now(), playing = tts.play(model());
    await playing.started;
    const first = performance.now() - start;
    await playing.finished;
    return { first, words: playing.words.map((w) => w.text).join(' '), time: playing.currentTime };
  }, TEXT);
  assert.ok(seen.first < 600, `${seen.first} ms`); // the text takes 0.7 s
  assert.equal(seen.words, TEXT);
  await page.close();
});

test('the answer of `fetch` is read while it comes, in every form', options, async () => {
  const page = await open();
  const seen = await page.evaluate(async (text) => {
    const tts = await get(), out = [];
    for (const form of ['text', 'events', 'lines']) out.push((await tts.speak(await fetch(`/answer/${form}`))).words.map((word) => word.text).join(' ') === text);
    for (const form of ['json', 'page', 'nothing']) out.push(await tts.speak(await fetch(`/answer/${form}`)).catch((e) => e.message.slice(0, 38)));
    return out;
  }, TEXT);
  assert.deepEqual(seen, [true, true, true, 'The server answered with application/j', 'The server answered with text/html. Vi', 'The language model answered 404 Not Fo']);
  await page.close();
});

test('errors arrive in `finished`', options, async () => {
  const page = await open();
  assert.deepEqual(await page.evaluate(async () => {
    async function* broken() { yield 'xin chào các bạn, '; throw new RangeError('fell over'); }
    const tts = await get(), out = [], said = tts.play(broken()), whole = (await tts.speak('xin chào các bạn')).duration;
    await said.finished.catch((e) => out.push(`${e.name} ${e.message}`, said.currentTime > 0.9 * whole)); // first it says what has come
    await tts.play('xin chào', { onChunk() { throw new Error('mine'); } }).finished.catch((e) => out.push(e.message));
    for (const play of [() => tts.play('xin', { voice: 'x' }), async () => tts.play(await fetch('/answer/nothing')), () => tts.play(5), () => tts.play('xin', { destination: new AudioContext() }), () => tts.play('xin', { signal: 5 })]) {
      const playing = await play();
      await playing.finished.catch((e) => out.push(e.message.slice(0, 17)));
      playing.stop();
      out.push(playing.currentTime);
    }
    await get({ baseUrl: '/nowhere/' }).catch((e) => out.push(/nowhere\/\w+.bin could not be loaded: 404/.test(e.message)));
    return out;
  }), ['RangeError fell over', true, 'mine', 'Unknown voice "x"', 0, 'The language mode', 0, 'ViVut can read a ', 0, 'destination must ', 0, 'signal must be an', 0, true]);
  assert.deepEqual(page.errors.filter((error) => !error.includes('404')), []);
  await page.close();
});

test('an error that nobody waits for is shown by the browser, an end that was asked for is not', options, async () => {
  const page = await open();
  await page.evaluate(async () => {
    const tts = await get(), control = new AbortController();
    async function* broken() { yield { type: 'error', error: { message: 'Invalid API key' } }; }
    const ended = tts.play('Xin chào các bạn.', { signal: control.signal });
    await ended.started;
    control.abort();
    tts.play('Xin chào.').stop();
    tts.play(broken());
    await new Promise((r) => setTimeout(r, 300));
  });
  assert.equal(page.errors.length, 1, page.errors.join('\n'));
  assert.match(page.errors[0], /reported an error: Invalid API key/);
  await page.close();
});

test('a long text is not made long before it is heard', options, async () => {
  const page = await open();
  const { ahead, more } = await page.evaluate(async (text) => {
    const tts = await get(), playing = tts.play(`${text} `.repeat(200), { onChunk: (c) => (made += c.length / 24000) });
    let made = 0;
    await playing.started;
    await new Promise((r) => setTimeout(r, 1000));
    const ahead = made - playing.currentTime, before = made;
    await new Promise((r) => setTimeout(r, 1500));
    playing.stop();
    return { ahead, more: made - before };
  }, TEXT);
  assert.ok(ahead > 5 && ahead < 12, `${ahead} s ahead`);
  assert.ok(more > 0.5 && more < 3, `${more} s more in 1.5 s`);
  await page.close();
});

test('after an interruption the next touch goes on, but a pause of the page stays', options, async () => {
  const page = await browser.open(server.url, { before: 'const Real = AudioContext; window.contexts = []; window.AudioContext = class extends Real { constructor(...a) { super(...a); contexts.push(this); } };' });
  const time = (wait) => page.evaluate(async (wait) => { await new Promise((r) => setTimeout(r, wait)); return playing.currentTime; }, wait);
  await page.evaluate(async (text) => {
    window.tts = await get();
    window.playing = tts.play(text);
    await playing.started;
    const { resume } = contexts[0]; // as a phone does when somebody calls: then only a touch helps
    contexts[0].resume = () => Promise.reject(new Error('not now'));
    document.addEventListener('pointerdown', () => delete contexts[0].resume, true);
    await contexts[0].suspend();
  }, TEXT);
  const [a, b] = [await time(0), await time(200)];
  await page.click();
  const c = await time(300);
  assert.ok(a === b && c > b + 0.1, `${a} ${b} ${c}`);
  await page.evaluate(async (text) => {
    playing.stop();
    const own = (window.own = new AudioContext());
    window.playing = tts.play(text, { destination: own.destination });
    await playing.started;
    await own.suspend();
  }, TEXT);
  const d = await time(0);
  await page.click();
  const e = await time(200);
  await page.evaluate(() => own.resume());
  const f = await time(300);
  assert.ok(d === e && f > e + 0.1, `${d} ${e} ${f}`);
  await page.close();
});

test('close() while the voice speaks is quiet, and no Worker is started again', options, async () => {
  const page = await browser.open(server.url, { before: 'const Real = Worker; window.workers = 0; window.Worker = class extends Real { constructor(...a) { super(...a); workers++; } };' });
  const seen = await page.evaluate(async (text) => {
    const tts = await get(), { input } = await record(24000), one = tts.play(text), two = tts.play(text, { destination: input });
    await Promise.all([one.started, two.started]);
    tts.close();
    await Promise.all([one.finished, two.finished]);
    const late = await tts.speak('Xin chào').catch((e) => e.message);
    await new Promise((r) => setTimeout(r, 200));
    return [late.slice(0, 21), workers];
  }, TEXT);
  assert.deepEqual(seen, ['This ViVut was closed', 1]);
  assert.deepEqual(page.errors, []);
  await page.close();
});

test('`finished` tells whether all was heard', options, async () => {
  const page = await open();
  assert.deepEqual(await page.evaluate(async () => {
    const tts = await get(), say = (text) => tts.play(text).finished, out = [await say('Vâng.'), await say('')], stopped = tts.play('Xin chào.'), first = say('Xin chào.');
    stopped.stop();
    out.push(await stopped.finished, await Promise.all([first, say('Vâng.')]));
    // Two clicks on a button that reads a list: the first loop ends, the second goes on.
    const read = async (name) => { for (const text of ['Một.', 'Hai.', 'Ba.']) if (!(await say(text))) return name; return `${name} to the end`; };
    const one = read('one');
    await new Promise((r) => setTimeout(r, 150));
    return [...out, await Promise.all([one, read('two')]), await say(['Một.', 'Hai.'].map((text) => `${text}\n`))];
  }), [true, true, false, [false, true], ['one', 'two to the end'], true]);
  await page.close();
});

test('the sound card may rest when nobody has spoken for a while', options, async () => {
  const page = await browser.open(server.url, { before: `const Real = AudioContext; window.contexts = []; window.AudioContext = class extends Real { constructor(...a) { super(...a); contexts.push(this); } };
    const later = setTimeout; window.setTimeout = (f, ms, ...a) => later(f, ms === 10000 ? 300 : ms, ...a);` });
  const seen = await page.evaluate(async () => {
    const tts = await get(), wait = (ms) => new Promise((r) => setTimeout(r, ms)), out = [];
    await tts.play('Vâng.').finished;
    out.push(contexts[0].state);
    await wait(600);
    out.push(contexts[0].state);
    const again = tts.play('Xin chào các bạn, hôm nay trời đẹp quá.'); // without a touch
    await again.started;
    await wait(600);
    out.push(contexts[0].state, await again.finished, contexts.length);
    tts.play('Xin chào.');
    tts.close();
    await wait(600);
    return [...out, contexts[0].state];
  });
  assert.deepEqual(seen, ['running', 'suspended', 'running', true, 1, 'suspended']);
  await page.close();
});

test('a signal ends what is heard, also when all of it is made', options, async () => {
  const page = await open();
  const seen = await page.evaluate(async (text) => {
    const tts = await get(), out = [];
    for (const said of [text, `${text} `.repeat(9)]) {
      const { input, sound } = await record(24000), control = new AbortController(), playing = tts.play(said, { destination: input, signal: control.signal });
      await playing.started;
      await new Promise((r) => setTimeout(r, 700));
      const at = playing.currentTime;
      control.abort();
      const error = await playing.finished.catch((e) => e.name), end = playing.currentTime, heard = await sound();
      out.push({ error, still: playing.currentTime === end, late: end - at, sound: (heard.length - 1 - begin(heard.slice().reverse(), 0) - begin(heard)) / 24000 - end });
    }
    return out;
  }, TEXT);
  for (const { error, still, late, sound } of seen) assert.ok(error === 'AbortError' && still && late >= 0 && late < 0.2 && sound < 0.05, JSON.stringify(seen));
  assert.deepEqual(page.errors, []);
  await page.close();
});

test('an AudioContext that the page closes ends the voice', options, async () => {
  const page = await open();
  const seen = await page.evaluate(async (text) => {
    const tts = await get(), context = new AudioContext(), freed = [];
    async function* model() { try { for (;;) { yield `${text} `; await new Promise((r) => setTimeout(r, 20)); } } finally { freed.push('model'); } }
    const playing = tts.play(model(), { destination: context.destination });
    await playing.started;
    await new Promise((r) => setTimeout(r, 300));
    await context.close();
    await playing.finished;
    await new Promise((r) => setTimeout(r, 50));
    return [freed, playing.currentTime > 0.1, await tts.play(text, { destination: context.destination }).finished.catch((e) => e.message)];
  }, TEXT);
  assert.deepEqual(seen, [['model'], true, 'The AudioContext of this destination is closed.']);
  assert.deepEqual(page.errors, []);
  await page.close();
});

test('a Worker that died is started again', options, async () => {
  const page = await browser.open(server.url, { before: 'const Real = Worker; window.workers = []; window.Worker = class extends Real { constructor(...a) { super(...a); workers.push(this); } };' });
  const seen = await page.evaluate(async (text) => {
    const tts = await get({ patience: 600 }), first = hash((await tts.speak(text)).samples), out = [];
    const long = async () => { for await (const _ of tts.stream(`${text} `.repeat(50))) workers[0].terminate(); }; // at the first sound, however fast it is
    await long().catch((e) => out.push(e.message));
    out.push(hash((await tts.speak(text)).samples) === first, workers.length);
    workers[1].dispatchEvent(new ErrorEvent('error', { message: 'out of memory' }));
    out.push(hash((await tts.speak(text)).samples) === first, workers.length);
    tts.close();
    return out;
  }, TEXT);
  assert.match(seen.shift(), /does not answer. Try again/);
  assert.deepEqual(seen, [true, 2, true, 3]);
  await page.close();
});

test('without WebAssembly SIMD, and without a Worker', options, async () => {
  const page = await browser.open(server.url, { before: "WebAssembly.instantiate = () => Promise.reject(new Error('no SIMD here'));" });
  const { size, plain, engines } = await page.evaluate(async () => {
    const slow = await get({ worker: false }), fast = await get({ kernels: ':float' }), text = 'Xin chào các bạn.';
    const plain = await slow.speak(text), usual = await fast.speak(text);
    let most = 0;
    plain.samples.forEach((x, i) => (most = Math.max(most, Math.abs(x - usual.samples[i]))));
    return { size: plain.samples.length === usual.samples.length, plain: most, engines: [slow.engine, fast.engine] };
  });
  assert.ok(size && plain > 0 && plain < 0.01, `${plain}`);
  assert.deepEqual(engines, ['javascript', 'relaxed-simd']);
  await page.close();
});

test('where no Worker may start, the page does the work', options, async () => {
  const page = await browser.open(`${server.url}/no-worker`);
  const seen = await page.evaluate(async () => {
    const audio = await (await get()).speak('Xin chào các bạn.');
    return [audio.duration > 0.8, await get({ worker: true }).catch((e) => e.message)];
  });
  assert.equal(seen[0], true);
  assert.match(seen[1], /could not start its Worker.*worker-src/);
  await page.close();
});

test('whatever goes wrong on the way to the Worker is an error of the speech', options, async () => {
  const page = await browser.open(server.url, { before: `const { postMessage } = Worker.prototype; window.broken = null;
    Worker.prototype.postMessage = function (message, ...more) { if (message.type === broken) { if (broken === 'open') throw new DOMException('it cannot be cloned', 'DataCloneError'); return; } return postMessage.call(this, message, ...more); };` });
  const seen = await page.evaluate(async () => {
    const tts = await get({ patience: 600 }), out = [];
    broken = 'open';
    out.push(await tts.play('Xin chào').finished.catch((e) => e.name), await tts.speak('Xin chào').catch((e) => e.name));
    broken = 'load'; // it says hello and then nothing any more
    const start = performance.now();
    out.push(await get({ patience: 600 }).catch((e) => e.message), performance.now() - start < 3000);
    broken = null;
    return [...out, (await (await get({ patience: 600 })).speak('Xin chào')).duration > 0.4, (await tts.speak('Xin chào')).duration > 0.4];
  });
  assert.deepEqual(seen, ['DataCloneError', 'DataCloneError', 'The Worker of ViVut does not answer. Try again, that starts a new one.', true, true, true]);
  assert.deepEqual(page.errors, []);
  await page.close();
});

test('a Worker that has no time is not dead: nothing is decided while the page is hidden', options, async () => {
  const page = await browser.open(server.url, { before: `const { postMessage } = Worker.prototype; let seen = true; window.mute = false;
    Object.defineProperty(Document.prototype, 'hidden', { get: () => !seen }); window.hide = (hidden) => (seen = !hidden);
    Worker.prototype.postMessage = function (message, ...more) { if (!mute) postMessage.call(this, message, ...more); };` });
  const seen = await page.evaluate(async () => {
    const tts = await get({ patience: 400 }), wait = (ms) => new Promise((r) => setTimeout(r, ms));
    mute = true; // the Worker hears nothing and says nothing
    hide(true);
    let error = null;
    tts.speak('Xin chào').catch((e) => (error = e.message));
    await wait(2000);
    const before = error;
    hide(false);
    for (let i = 0; i < 100 && !error; i++) await wait(50);
    mute = false;
    return [before, error, (await tts.speak('Xin chào')).duration > 0.4];
  });
  assert.deepEqual(seen, [null, 'The Worker of ViVut does not answer. Try again, that starts a new one.', true]);
  await page.close();
});

test('files of two versions say so', options, async () => {
  const page = await open();
  assert.match(await page.evaluate(async () => (await import('/mixed/index.js')).ViVut.load().catch((e) => e.message)), /index.js belongs to version \S+ of ViVut and remote.js to 0.9.0. A cache has mixed them/);
  assert.match(await page.evaluate(async () => {
    const { Remote } = await import('/mixed/remote.js');
    return Remote.load({ baseUrl: '/src/', version: '0.9.0' }).catch((e) => e.message);
  }), /worker.js belongs to version \S+ of ViVut and remote.js to 0.9.0/);
  await page.close();
});

test('a worker.js that belongs to the site is not taken for ours', options, async () => {
  const page = await open();
  const seen = await page.evaluate(async () => {
    const { ViVut } = await import('/site/index.js'), loaded = [], out = [];
    const right = await ViVut.load({ baseUrl: '/src/', worker: true });
    out.push((await right.speak('Xin chào')).duration > 0.4);
    // Nobody says where the package is: then the page does the work, with what it has loaded.
    const own = await ViVut.load({ patience: 300, onProgress: (p) => loaded.push(p.loaded / p.total) });
    out.push((await own.speak('Xin chào')).duration > 0.4, loaded.every((x, i) => !i || x >= loaded[i - 1]), loaded.at(-1));
    out.push(await ViVut.load({ patience: 300, worker: true }).catch((e) => /could not start its Worker: it does not answer/.test(e.message)));
    return out;
  });
  assert.deepEqual(seen, [true, true, true, 1, true]);
  assert.equal(strict.filter((path) => path === '/site/model.bin').length, 2); // once for each of the last two
  await page.close();
});

test('from another server than the page, as from a CDN, with and without modules', options, async () => {
  const page = await browser.open(`${server.url}/test/browser/blank.html`);
  const seen = await page.evaluate(async (from) => {
    const { ViVut } = await import(`${from}/src/index.js`), tts = await ViVut.load({ worker: true });
    const module = (await tts.speak('Xin chào [cười] các bạn.')).duration;
    await new Promise((onload, onerror) => document.head.append(Object.assign(document.createElement('script'), { src: from, onload, onerror })));
    const own = await window.ViVut.load({ voice: 'adam' });
    return [module, (await own.speak('Xin chào')).duration, await window.ViVut.normalize('Xin chào')];
  }, `${other.url}/npm/vivut@1`);
  const { version } = JSON.parse(readFileSync(new URL('../package.json', import.meta.url)));
  assert.ok(asked.includes(`/npm/vivut@${version}/src/worker.js`)); // the script tag asks for exactly its own version
  assert.ok(seen[0] > 1 && seen[1] > 0.4 && seen[2].startsWith('xin chào'), JSON.stringify(seen));
  await page.close();
});

test('a file that somebody opens with a double click', options, async () => {
  const folder = mkdtempSync(join(tmpdir(), 'vivut-page-')), file = join(folder, 'chao.html');
  try {
    writeFileSync(file, `<!DOCTYPE html><title>t</title><script src="${other.url}/npm/vivut@1"></script><script>const voice = ViVut.load({ worker: true });</script>`);
    const page = await browser.open(pathToFileURL(file).href);
    assert.ok(await page.evaluate(async () => {
      const playing = (await voice).play('Xin chào!');
      await playing.finished;
      return playing.currentTime;
    }) > 0.4);
    assert.deepEqual(page.errors, []);
    await page.close();
  } finally { rmSync(folder, { recursive: true }); }
});

test('where sound may only begin during a touch, as in Safari, the touch may come long before the sound', options, async () => {
  const strict = `const Real = AudioContext; window.AudioContext = class extends Real {
    #free = false;
    constructor(...a) { super(...a); super.suspend(); }
    resume() {
      if (['pointerup', 'touchend', 'keydown', 'click'].includes(window.event?.type)) this.#free = true;
      return this.#free ? super.resume() : new Promise(() => {});
    }
  };`;
  for (const when of ['before', 'during', 'tag']) { // the voice was loaded before the touch, or only because of it, also by the script tag
    const page = await browser.open(server.url, { before: strict });
    await page.evaluate(async (when) => {
      const { ViVut } = when === 'tag' ? window : await import('/src/index.js'), early = when === 'before' && await ViVut.load(), wait = (ms) => new Promise((r) => setTimeout(r, ms));
      if (when === 'tag') await new Promise((onload) => document.head.append(Object.assign(document.createElement('script'), { src: '/src/global.js', onload })));
      document.onclick = async () => {
        document.onclick = null;
        const tts = early || await (ViVut ?? window.ViVut).load();
        await wait(300);
        window.first = tts.play('Vâng.').finished;
        await first;
        window.second = tts.play(wait(200).then(() => fetch('/answer/text'))).finished; // a promise will do
      };
    }, when);
    await page.click();
    assert.deepEqual(await page.evaluate(async () => {
      const late = (promise) => Promise.race([promise, new Promise((r) => setTimeout(r, 15000, 'silence'))]);
      while (!window.first) await new Promise((r) => setTimeout(r, 20));
      const heard = await late(first);
      return [heard, heard === 'silence' ? heard : await late(second)];
    }), [true, true], when);
    await page.close();
  }
});

test('sound that may not begin yet waits for the first touch', options, async () => {
  const careful = await launch('--autoplay-policy=document-user-activation-required');
  try {
    const page = await careful.open(server.url);
    const before = await page.evaluate(async () => {
      const tts = await get();
      window.playing = tts.play('Xin chào các bạn.');
      window.started = false;
      playing.started.then((value) => (started = value));
      await new Promise((r) => setTimeout(r, 500));
      return [playing.currentTime, started];
    });
    await page.click();
    const after = await page.evaluate(async () => { await playing.finished; return [playing.currentTime > 0.8, started]; });
    assert.deepEqual([before, after], [[0, false], [true, true]]);
    await page.close();
  } finally { await careful.close(); }
});

test('a computer that cannot play sound says so, but only after a touch', options, async () => {
  const careful = await launch('--autoplay-policy=document-user-activation-required');
  try {
    const page = await careful.open(server.url);
    const before = await page.evaluate(async () => {
      AudioContext.prototype.resume = () => new Promise(() => {}); // as in Firefox without a loudspeaker: it never runs
      (await import('/src/player.js')).Playing.patience = 300;
      const tts = await get();
      window.playing = tts.play('Xin chào các bạn.');
      window.told = null;
      playing.finished.catch((error) => (told = [error.code, error.message]));
      await new Promise((r) => setTimeout(r, 900));
      return told;
    });
    assert.equal(before, null); // it may still be waiting for a touch
    await page.click();
    const after = await page.evaluate(async () => {
      await new Promise((r) => setTimeout(r, 900));
      return { told, started: await playing.started, time: playing.currentTime };
    });
    assert.deepEqual([after.told[0], after.started, after.time], ['NO_SOUND', false, 0]);
    assert.match(after.told[1], /loudspeaker or a headset/);
    await page.close();
  } finally { await careful.close(); }
});

test('a laugh is heard in a page, too, and its recording is asked for once', options, async () => {
  const texts = ['Xin chào [cười] bạn.', '[thở dài] Mệt quá.', '[cười] Vui ghê!'], node = await ViVut.load(), lengths = [];
  for (const text of texts) lengths.push((await node.speak(text)).samples.length);
  for (const [path, options] of [['/', {}], ['/', { progress: true }], ['/', { worker: false }], ['/', { worker: false, progress: true }], ['/no-worker', { progress: true }]]) {
    strict.length = 0;
    const page = await browser.open(server.url + path), seen = await page.evaluate(async (texts, { progress, ...options }) => {
      const tts = await get({ ...options, ...(progress && { onProgress() {} }) }), out = [];
      for (const text of texts) out.push((await tts.speak(text)).samples.length);
      return out;
    }, texts, options);
    assert.deepEqual(seen, lengths, `${path} ${JSON.stringify(options)}`);
    assert.deepEqual(strict.filter((name) => name.includes('sounds-')), ['/src/sounds-mai-anh.bin']);
    if (path === '/') assert.deepEqual(page.errors, []);
    await page.close();
  }
});

test('a model that does not come ends the loading, although the Worker is at work with the other files', options, async () => {
  const page = await browser.open(server.url, { before: 'const Real = Worker; window.workers = []; window.Worker = class extends Real { constructor(...a) { super(...a); workers.push(this); } terminate() { this.over = true; super.terminate(); } };' });
  const seen = await page.evaluate(async (text) => {
    const error = await get({ baseUrl: '/late/' }).catch((e) => e.message), tts = await get(), { duration } = await tts.speak(text);
    return { error, over: workers.map((worker) => Boolean(worker.over)), duration };
  }, TEXT);
  assert.match(seen.error, /late\/model\.bin could not be loaded: 404/);
  assert.deepEqual(seen.over, [true, false]); // the first one is gone, and the next load() has its own
  assert.ok(seen.duration > 1);
  assert.deepEqual(page.errors.filter((e) => !/404/.test(e)), []);
  await page.close();
});
