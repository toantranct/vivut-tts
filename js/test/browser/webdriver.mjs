/**
 * Real browsers, each by its own driver: W3C WebDriver over HTTP, without packages. Only elements are clicked, no
 * "actions" are performed: after those Safari on an iPhone does not answer any more (https://bugs.webkit.org/show_bug.cgi?id=322937).
 */
import { spawn } from 'node:child_process';
import { join } from 'node:path';

const { env } = process, ELEMENT = 'element-6066-11e4-a52e-4f735466cecf'; // the key of an element in the protocol
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** What GitHub's machines have: the program that drives a browser, and what is asked of it, one after the other until it does it. */
const PHONE = { browserName: 'safari', platformName: 'iOS', 'safari:useSimulator': true };
const BROWSERS = {
  chrome: { driver: [join(env.CHROMEWEBDRIVER ?? '', 'chromedriver'), '--port=PORT'], wants: [{ browserName: 'chrome', 'goog:chromeOptions': { args: ['--headless=new'] } }] },
  firefox: { driver: [join(env.GECKOWEBDRIVER ?? '', 'geckodriver'), '--port', 'PORT'], wants: [{ browserName: 'firefox', 'moz:firefoxOptions': { args: ['-headless'] } }] },
  safari: { driver: ['safaridriver', '-p', 'PORT'], wants: [{ browserName: 'safari' }] },
  // `DEVICE` is the UDID of a simulated iPhone that is running. A session fails now and then: https://bugs.webkit.org/show_bug.cgi?id=205532
  iphone: { driver: ['safaridriver', '-p', 'PORT', '--diagnose'], wants: [{ ...PHONE, 'safari:deviceUDID': env.DEVICE }, { ...PHONE, 'safari:deviceType': 'iPhone' }, PHONE] },
};

/** Starts a browser. With `WEBDRIVER` in the environment, the address of a driver, none is started for it. */
export async function start(name) {
  const { wants } = BROWSERS[name], problems = [];
  for (const want of wants) {
    try {
      return await open(name, want);
    } catch (error) {
      console.error(`${name}, asked for ${JSON.stringify(want)}: ${error.message}`); // at once, whatever happens then
      problems.push(error.message);
    }
  }
  throw new Error(problems.join('\n'));
}

async function open(name, want) {
  const { driver } = BROWSERS[name], port = 4444 + Math.floor(Math.random() * 1000), base = env.WEBDRIVER ?? `http://127.0.0.1:${port}`;
  let said = '', ended = false, lost = null;
  const process_ = env.WEBDRIVER ? null : spawn(driver[0], driver.slice(1).map((word) => word.replace('PORT', port)), { stdio: ['ignore', 'pipe', 'pipe'] });
  for (const stream of [process_?.stdout, process_?.stderr]) stream?.on('data', (data) => (said = (said + data).slice(-4000)));
  process_?.on('error', (error) => ([said, ended] = [said + error.message, true])).on('exit', () => (ended = true));

  const ask = async (method, path, body) => {
    if (lost) throw lost; // a driver that has not answered once does not answer any more
    let answer;
    try {
      const signal = AbortSignal.timeout(path === '/session' ? 90000 : 30000);
      const response = await fetch(base + path, { method, headers: { 'content-type': 'application/json' }, body: body && JSON.stringify(body), signal });
      answer = await response.json();
    } catch (error) {
      const problem = new Error(`${method} ${path}: ${error.message}. The driver said: ${said.slice(-800) || 'nothing'}`);
      if (path !== '/status') lost = problem;
      throw problem;
    }
    if (answer.value?.error) throw new Error(`${method} ${path}: ${answer.value.error}: ${answer.value.message}`);
    return answer.value;
  };
  const end = async () => {
    process_?.kill();
    for (let i = 0; process_ && !ended && i < 50; i++) await wait(100);
    process_?.kill('SIGKILL');
  };
  for (let i = 0; ; i++) {
    if (ended || i > 150) {
      await end();
      throw new Error(`The driver did not start: ${said}`);
    }
    if (await ask('GET', '/status').then((value) => value.ready !== false, () => false)) break;
    await wait(200);
  }
  let session;
  try {
    session = await ask('POST', '/session', { capabilities: { alwaysMatch: want } });
  } catch (error) {
    await end();
    throw error;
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
