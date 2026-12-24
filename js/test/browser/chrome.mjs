/** A static server and a Chrome without a window, for tests: no packages, only the DevTools protocol. */
import { spawn } from 'node:child_process';
import { createReadStream, existsSync, mkdtempSync, statSync } from 'node:fs';
import { rm } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { extname, join, normalize } from 'node:path';

const PLACES = [process.env.CHROME, 'C:/Program Files/Google/Chrome/Application/chrome.exe', '/usr/bin/google-chrome',
  '/usr/bin/chromium', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'];
export const chrome = globalThis.WebSocket && PLACES.find((path) => path && existsSync(path)); // Node has that since version 22
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css', '.json': 'application/json' };

/** Serves a folder on 127.0.0.1. `headers(path)` may add some; `answer(request, response)` may take over. */
export async function serve(folder, { headers = () => ({}), answer = () => false } = {}) {
  const server = createServer((request, response) => {
    const path = decodeURIComponent(new URL(request.url, 'http://x').pathname);
    if (answer(request, response, path)) return;
    const file = join(folder, normalize(path));
    if (!file.startsWith(normalize(folder)) || !existsSync(file) || !statSync(file).isFile()) {
      response.writeHead(404).end();
      return;
    }
    response.writeHead(200, { 'content-type': TYPES[extname(file)] ?? 'application/octet-stream', 'content-length': statSync(file).size, ...headers(path) });
    createReadStream(file).pipe(response);
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  return { url: `http://127.0.0.1:${server.address().port}`, close: () => new Promise((resolve) => { server.closeAllConnections(); server.close(resolve); }) };
}

/** Starts Chrome. `open(url)` gives a page with `evaluate(function, ...args)`, `click()`, `send(method, params)`. */
export async function launch(...flags) {
  const profile = mkdtempSync(join(tmpdir(), 'vivut-chrome-'));
  const process_ = spawn(chrome, ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`, '--no-first-run',
    '--no-default-browser-check', '--disable-extensions', '--mute-audio', ...flags, 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });
  const address = await new Promise((resolve, reject) => {
    let text = '';
    process_.stderr.on('data', (data) => {
      text += data;
      const found = /DevTools listening on (\S+)/.exec(text);
      if (found) resolve(found[1]);
    });
    process_.on('exit', () => reject(new Error(`Chrome ended: ${text.slice(-500)}`)));
  });
  const socket = new WebSocket(address), waiting = new Map(), listeners = [];
  await new Promise((resolve) => (socket.onopen = resolve));
  let last = 0;
  socket.onmessage = ({ data }) => {
    const message = JSON.parse(data);
    if (message.id) {
      const { resolve, reject } = waiting.get(message.id);
      waiting.delete(message.id);
      if (message.error) reject(new Error(message.error.message));
      else resolve(message.result);
    } else for (const listener of listeners) listener(message);
  };
  const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
    waiting.set(++last, { resolve, reject });
    socket.send(JSON.stringify({ id: last, method, params, sessionId }));
  });
  return {
    async open(url, { before = '' } = {}) {
      const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
      const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
      const page = { errors: [], send: (method, params) => send(method, params, sessionId) };
      listeners.push((message) => {
        if (message.sessionId !== sessionId) return;
        if (message.method === 'Runtime.exceptionThrown') page.errors.push(message.params.exceptionDetails.exception?.description ?? message.params.exceptionDetails.text);
        if (message.method === 'Log.entryAdded' && message.params.entry.level === 'error') page.errors.push(`${message.params.entry.text} ${message.params.entry.url ?? ''}`);
        if (message.method === 'Page.loadEventFired') page.loaded?.();
      });
      for (const domain of ['Runtime', 'Log', 'Page']) await page.send(`${domain}.enable`);
      if (before) await page.send('Page.addScriptToEvaluateOnNewDocument', { source: before });
      const loaded = new Promise((resolve) => (page.loaded = resolve));
      await page.send('Page.navigate', { url });
      await loaded;
      page.evaluate = async (f, ...args) => {
        const { result, exceptionDetails } = await page.send('Runtime.evaluate', {
          expression: `(${f})(...${JSON.stringify(args)})`, awaitPromise: true, returnByValue: true,
        });
        if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
        return result.value;
      };
      page.click = async (x = 50, y = 50) => {
        for (const type of ['mousePressed', 'mouseReleased']) await page.send('Input.dispatchMouseEvent', { type, x, y, button: 'left', clickCount: 1 });
      };
      page.close = () => send('Target.closeTarget', { targetId });
      return page;
    },
    async close() {
      let late;
      const ended = new Promise((resolve) => {
        process_.once('exit', resolve);
        // After sound it can take half a minute. Windows may even keep a dead one for minutes, when its sound driver does not let go.
        late = setTimeout(() => (process_.kill(), late = setTimeout(resolve, 2000)), 5000);
      });
      send('Browser.close').catch(() => process_.kill());
      await ended;
      clearTimeout(late);
      socket.close();
      process_.stderr.destroy();
      process_.unref();
      // Windows lets go of the files a little later. Each try waits longer than the one before, 52 seconds in all at most.
      await rm(profile, { recursive: true, force: true, maxRetries: 20, retryDelay: 250 }).catch(({ code }) => console.error(`Windows still holds the profile of a Chrome that has ended (${code}). It stays there: ${profile}`));
    },
  };
}
