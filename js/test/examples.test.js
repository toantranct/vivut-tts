/** The programs that people copy first: those of the READMEs, and the examples in ../examples/js that need no key. */
import assert from 'node:assert/strict';
import { execFile, spawn } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, before, test } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { promisify } from 'node:util';
import { chrome, launch, serve } from './browser/chrome.mjs';

const folder = new URL('../../examples/js/', import.meta.url), here = existsSync(folder);
const start = async (path, ...args) => (await promisify(execFile)(process.execPath, [...node, path, ...args], { cwd: work })).stdout;
const run = (name, ...args) => start(fileURLToPath(new URL(name, folder)), ...args);
let work, node;

before(() => {
  work = mkdtempSync(join(tmpdir(), 'vivut-examples-'));
  // For these programs `vivut` is an installed package. Here it is this folder, so that nothing has to be installed.
  writeFileSync(join(work, 'resolve.mjs'), `export const resolve = (name, context, next) => next(name === 'vivut' ? '${new URL('../src/index.js', import.meta.url).href}' : name, context);`);
  writeFileSync(join(work, 'hook.mjs'), "import { register } from 'node:module'; register('./resolve.mjs', import.meta.url);");
  node = ['--no-warnings', '--import', pathToFileURL(join(work, 'hook.mjs')).href];
});
after(() => rmSync(work, { recursive: true, force: true }));

for (const name of ['README.md', 'README.vi.md']) {
  const blocks = [...readFileSync(new URL(`../${name}`, import.meta.url), 'utf8').matchAll(/```(\w+)\n([\s\S]*?)```/g)];
  const block = (language, word) => blocks.find(([, l, code]) => l === language && code.includes(word))[2];

  test(`${name}: the program for Node`, async () => {
    writeFileSync(join(work, 'copied.mjs'), block('js', 'writeFile'));
    await start(join(work, 'copied.mjs'));
    assert.equal(readFileSync(join(work, 'don-hang.wav')).subarray(0, 4).toString(), 'RIFF');
    rmSync(join(work, 'don-hang.wav'));
  });

  test(`${name}: the pages, with and without modules`, { skip: !chrome }, async () => {
    const pages = {
      '/tag.html': block('html', '<script').replace(/https:\S+?vivut@1/, '/src/global.js'),
      '/module.html': `<button id="button">x</button><script type="module">${block('js', 'button.onclick').replace("'vivut'", "'/src/index.js'")}; window.ready = true;</script>`,
    };
    const server = await serve(fileURLToPath(new URL('..', import.meta.url)), { answer: (request, response, path) => {
      if (!pages[path]) return false;
      response.writeHead(200, { 'content-type': 'text/html; charset=utf-8' }).end(`<!DOCTYPE html><link rel="icon" href="data:,">${pages[path]}`);
      return true;
    } });
    const browser = await launch('--autoplay-policy=document-user-activation-required');
    try {
      for (const path of Object.keys(pages)) {
        const page = await browser.open(server.url + path, { before: 'const Real = AudioContext; window.contexts = []; window.AudioContext = class extends Real { constructor(...a) { super(...a); contexts.push(this); } };' });
        await page.evaluate(async () => { while (typeof ViVut === 'undefined' && !window.ready) await new Promise((r) => setTimeout(r, 20)); });
        await page.click(15, 15);
        const heard = await page.evaluate(async () => {
          for (let i = 0; i < 100 && !(contexts[0]?.currentTime > 0.2); i++) await new Promise((r) => setTimeout(r, 50));
          return contexts[0]?.currentTime > 0.2;
        });
        assert.ok(heard, path);
        assert.deepEqual(page.errors, []);
      }
    } finally {
      await browser.close();
      await server.close();
    }
  });
}

test('a text as a WAV file', { skip: !here }, async () => {
  assert.match(await run('save.mjs', 'Xin chào!', 'chao.wav'), /^chao.wav: \d\.\d s/);
  assert.equal(readFileSync(join(work, 'chao.wav')).subarray(0, 4).toString(), 'RIFF');
});

test('subtitles', { skip: !here }, async () => {
  const lines = (await run('subtitles.mjs')).trim().split('\n\n');
  assert.equal(lines.shift(), 'WEBVTT');
  assert.match(lines[0], /^00:00:0\d\.\d{3} --> 00:00:0\d\.\d{3}\nHôm nay trời đẹp quá,$/);
  assert.ok(lines.length >= 4 && lines.at(-1).endsWith('áo mưa.'));
});

test('the answer of a language model', { skip: !here }, async () => {
  const said = (await run('language-model.mjs')).trim().split('\n'), end = said.pop();
  assert.equal(said.map((line) => line.replace(/^[\d.]+ s {2}/, '')).join(' '),
    'Chào bạn! Hà Nội hôm nay khoảng 18 độ, trời hanh. Bạn nhớ mang theo áo khoác nhé, vì buổi tối sẽ lạnh hơn.');
  assert.match(end, /s of speech, all there after/);
});

test('the pages', { skip: !here || !chrome }, async () => {
  const server = spawn(process.execPath, [...node, fileURLToPath(new URL('browser/server.mjs', folder))], { env: { ...process.env, PORT: 0 }, stdio: ['ignore', 'pipe', 'inherit'] });
  const browser = await launch();
  try {
    const url = await new Promise((resolve, reject) => {
      server.stdout.once('data', (line) => resolve(String(line).split(' ')[0]));
      server.once('exit', () => reject(new Error('the server ended')));
    });
    const click = async (page, button) => { // as people do it: without a touch there is no sound
      const [x, y] = await page.evaluate((button) => { const { x, y, width, height } = document.querySelector(button).getBoundingClientRect(); return [x + width / 2, y + height / 2]; }, button);
      await page.click(x, y);
    };
    const read = await browser.open(url);
    await read.evaluate(async () => { while (document.getElementById('play').disabled) await new Promise((r) => setTimeout(r, 20)); });
    await click(read, '#play');
    const marked = await read.evaluate(async () => {
      for (let i = 0; i < 500 && !document.querySelector('mark'); i++) await new Promise((r) => setTimeout(r, 20));
      return [document.querySelectorAll('mark').length, document.getElementById('words').textContent.slice(0, 9), document.getElementById('voice').length];
    });
    assert.deepEqual(marked, [1, 'Chào bạn!', 4]);

    const chat = await browser.open(`${url}/chat.html`);
    await click(chat, 'button');
    const answer = await chat.evaluate(async () => {
      for (let i = 0; i < 100 && !/câu\. $/.test(document.getElementById('answer').textContent); i++) await new Promise((r) => setTimeout(r, 100));
      return document.getElementById('answer').textContent;
    });
    assert.match(answer, /^Bạn vừa hỏi: Hôm nay trời thế nào\? Mình .* đến hết câu\. $/);
    for (const page of [read, chat]) assert.deepEqual(page.errors.filter((error) => !error.includes('favicon')), []);
  } finally {
    server.kill();
    await browser.close();
  }
});
