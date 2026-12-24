/**
 * Real browsers, each by its own driver: W3C WebDriver over HTTP, without packages. Only elements are clicked, no
 * "actions" are performed: after those Safari on an iPhone does not answer any more (https://bugs.webkit.org/show_bug.cgi?id=322937).
 */
import { spawn } from 'node:child_process';
import { join } from 'node:path';

const { env } = process, ELEMENT = 'element-6066-11e4-a52e-4f735466cecf'; // the key of an element in the protocol
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** What GitHub's machines have. `DEVICE` is the UDID of a simulated iPhone that is running. */
const BROWSERS = {
  chrome: { driver: [join(env.CHROMEWEBDRIVER ?? '', 'chromedriver'), '--port=PORT'], wants: { browserName: 'chrome', 'goog:chromeOptions': { args: ['--headless=new'] } } },
  firefox: { driver: [join(env.GECKOWEBDRIVER ?? '', 'geckodriver'), '--port', 'PORT'], wants: { browserName: 'firefox', 'moz:firefoxOptions': { args: ['-headless'] } } },
  safari: { driver: ['safaridriver', '-p', 'PORT'], wants: { browserName: 'safari' } },
  iphone: { driver: ['safaridriver', '-p', 'PORT'], wants: { browserName: 'safari', platformName: 'iOS', 'safari:useSimulator': true, 'safari:deviceUDID': env.DEVICE } },
};

/** Starts a browser. With `WEBDRIVER` in the environment, the address of a driver, none is started for it. */
export async function start(name) {
  const { driver, wants } = BROWSERS[name], port = 4444 + Math.floor(Math.random() * 1000), base = env.WEBDRIVER ?? `http://127.0.0.1:${port}`;
  let said = '', ended = false;
  const process_ = env.WEBDRIVER ? null : spawn(driver[0], driver.slice(1).map((word) => word.replace('PORT', port)), { stdio: ['ignore', 'pipe', 'pipe'] });
  for (const stream of [process_?.stdout, process_?.stderr]) stream?.on('data', (data) => (said = (said + data).slice(-4000)));
  process_?.on('error', (error) => (said += error.message)).on('exit', () => (ended = true));

  const ask = async (method, path, body) => {
    const signal = AbortSignal.timeout(path === '/session' ? 300000 : 60000); // to start a telephone takes minutes; a driver may also never answer
    const response = await fetch(base + path, { method, headers: { 'content-type': 'application/json' }, body: body && JSON.stringify(body), signal })
      .catch((error) => { throw new Error(`${method} ${path}: ${error.message}. The driver said: ${said.slice(-800)}`); });
    const { value } = await response.json();
    if (value?.error) throw new Error(`${method} ${path}: ${value.error}: ${value.message}`);
    return value;
  };
  const end = async () => {
    process_?.kill();
    for (let i = 0; process_ && !ended && i < 50; i++) await wait(100);
  };
  for (let i = 0; ; i++) {
    if (ended || i > 150) throw new Error(`The driver of ${name} did not start: ${said}`);
    if (await ask('GET', '/status').then((value) => value.ready !== false, () => false)) break;
    await wait(200);
  }
  let session;
  try {
    session = await ask('POST', '/session', { capabilities: { alwaysMatch: wants } });
  } catch (error) {
    await end();
    throw new Error(`${error.message}\nThe driver said: ${said}`);
  }
  const { sessionId, capabilities } = session, here = (method, path, body) => ask(method, `/session/${sessionId}${path}`, body);
  const browser = {
    name, version: `${capabilities.browserName} ${capabilities.browserVersion}`, platform: capabilities['safari:platformVersion'] ?? capabilities.platformVersion ?? capabilities.platformName,
    open: (url) => here('POST', '/url', { url }),
    /** What a function gives in the page. It cannot wait for anything there. */
    ask: (f, ...args) => here('POST', '/execute/sync', { script: `return (${f}).apply(null, arguments);`, args }),
    /** The first answer that is no nothing, or the last one when it has taken too long. */
    async until(f, seconds = 20, ...args) {
      for (const late = Date.now() + 1000 * seconds; ; await wait(100)) {
        const value = await browser.ask(f, ...args);
        if (value || Date.now() > late) return value;
      }
    },
    async click(selector) {
      const element = await here('POST', '/element', { using: 'css selector', value: selector });
      await here('POST', `/element/${element[ELEMENT]}/click`, {});
    },
    /** Another page lies before this one for so long. */
    async hide(ms) {
      const mine = await here('GET', '/window'), { handle } = await here('POST', '/window/new', { type: 'tab' });
      await here('POST', '/window', { handle });
      await wait(ms);
      await here('DELETE', '/window');
      await here('POST', '/window', { handle: mine });
    },
    async close() {
      await here('DELETE', '').catch(() => {});
      await end();
    },
  };
  return browser;
}
