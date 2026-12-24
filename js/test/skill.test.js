/** The skill for AI assistants: its form, its links, and every example in it, run as it stands there. */
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { basename, join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { TOOLS } from '../node/tools.js';
import { normalize, ViVut } from '../src/index.js';
import { chrome, launch, serve } from './browser/chrome.mjs';
import { loudspeaker, newFolder, run } from './programs.js';

const package_ = fileURLToPath(new URL('..', import.meta.url)), skills = join(package_, 'skills'), [name, ...others] = readdirSync(skills), skill = join(skills, name);
const read = (path) => readFileSync(join(skill, path), 'utf8').replaceAll('\r\n', '\n');
const pages = ['SKILL.md', ...readdirSync(join(skill, 'references')).map((file) => `references/${file}`)], texts = Object.fromEntries(pages.map((page) => [page, read(page)]));
const blocks = pages.flatMap((page) => [...texts[page].matchAll(/^```(\w+)\n([^]*?)^```/gm)].map(([, language, code]) => ({ page, language, code }))), of = (language) => blocks.filter((block) => block.language === language);
const work = newFolder();

test('it has the form that the open specification wants', () => { // https://agentskills.io/specification
  assert.deepEqual(others, []);
  const [, head, body] = /^---\n([^]*?)\n---\n([^]*)$/.exec(texts['SKILL.md']), fields = Object.fromEntries([...head.matchAll(/^([a-z-]+): ?(.*)$/gm)].map(([, key, value]) => [key, value]));
  assert.deepEqual(Object.keys(fields), ['name', 'description', 'license', 'compatibility', 'metadata']); // others make claude.ai refuse it
  assert.equal(fields.name, name);
  assert.match(name, /^(?!.*--)[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$/);
  assert.ok(fields.description.length <= 1024 && !/[<>]/.test(fields.description), `${fields.description.length} characters`);
  assert.ok(!/: /.test(fields.description), 'a colon with a space ends a plain text of YAML');
  assert.ok(fields.compatibility.length <= 500);
  assert.ok(body.split('\n').length < 200);
});

test('its links lead somewhere, and it leads to all of its pages', () => {
  for (const [page, text] of Object.entries(texts)) {
    for (const [, link] of text.matchAll(/\]\((?!https:)([^)]+)\)/g)) assert.ok(existsSync(join(skill, page, '..', link)), `${page}: ${link}`);
  }
  for (const page of pages.slice(1)) assert.ok(texts['SKILL.md'].includes(`](${page})`), page);
  for (const [, tool] of texts['SKILL.md'].matchAll(/`(speak|save_speech|normalize_text)`/g)) assert.ok(TOOLS.some((one) => one.name === tool));
});

test('what it says about voices and readings is true', async () => {
  const { voices } = await ViVut.load(), table = [...texts['SKILL.md'].matchAll(/^\| `([a-z-]+)`(?: \(default\))? \| (woman|man), (North|South) \|$/gm)];
  assert.deepEqual(table.map(([, id, who, where]) => [id, who === 'man' ? 'male' : 'female', where.toLowerCase()]), voices.map(({ id, gender, region }) => [id, gender, region]));
  const readings = [...texts['references/text.md'].matchAll(/^\| `([^`[]+)` \| (.+) \|$/gm)];
  assert.ok(readings.length >= 3);
  for (const [, written, words] of readings) assert.equal((await normalize(written)).replace(/\.$/, ''), words);
});

/** The words of a line for the shell: "in quotes" or not, the file after <, and no comment. */
function wordsOf(line) {
  const words = [...line.matchAll(/"([^"]*)"|'([^']*)'|(#.*)|([^\s"']+)/g)].filter(([, , , comment]) => !comment).map(([, a, b, , c]) => a ?? b ?? c), at = words.indexOf('<');
  return { args: at < 0 ? words : words.slice(0, at), from: at < 0 ? null : words[at + 1] };
}

test('the commands', async () => {
  const player = loudspeaker(work);
  writeFileSync(join(work, 'truyen.txt'), 'Ngày xưa có một ông lão đánh cá. Ông sống bên bờ biển.');
  const lines = of('sh').flatMap(({ code }) => code.trim().split('\n')).filter((line) => line.startsWith('vivut ') && line !== 'vivut serve');
  assert.equal(lines.length, 4);
  for (const line of lines) {
    const { args: [, ...args], from } = wordsOf(line), { code, err, text } = await run(args, { env: player.env, cwd: work, input: from ? readFileSync(join(work, from)) : '' });
    assert.equal(code, 0, `${line}: ${err}`);
    if (args[0] === 'normalize') assert.match(text, /bảy giờ ba mươi phút thứ hai/);
    const out = args.indexOf('-o');
    if (out > 0) assert.ok(readFileSync(join(work, args[out + 1])).length > 50000);
  }
  assert.equal(player.log.filter(({ what }) => what === 'end').length, 1); // only the first one is heard
});

const ANSWER = ['Chào ', 'bạn! ', 'Hôm ', 'nay ', 'trời ', 'đẹp.'];

test('the programs for Node.js', async () => {
  const openai = `export default class { chat = { completions: { create: async () => (async function* () { for (const content of ${JSON.stringify(ANSWER)}) yield { choices: [{ delta: { content } }] }; })() } } }`;
  const places = { vivut: new URL('../src/index.js', import.meta.url).href, openai: `data:text/javascript,${encodeURIComponent(openai)}` };
  const hook = `import { register } from 'node:module'; register(${JSON.stringify(`data:text/javascript,${encodeURIComponent(`const places = ${JSON.stringify(places)}; export const resolve = (name, context, next) => next(places[name] ?? name, context);`)}`)});`;
  const programs = of('js').filter(({ code }) => /^import /m.test(code));
  assert.equal(programs.length, 3);
  programs.forEach(({ page, code }, i) => {
    const file = join(work, `program ${i}.mjs`);
    writeFileSync(file, code);
    const before = 'globalThis.model = "m"; globalThis.messages = []; let samples = 0; globalThis.send = (chunk) => (samples += chunk.length); process.on("exit", () => console.log("samples", samples));';
    const { status, stdout, stderr } = spawnSync(process.execPath, ['--no-warnings', '--import', `data:text/javascript,${encodeURIComponent(hook + before)}`, file], { cwd: work, encoding: 'utf8' });
    assert.equal(status, 0, `${page}: ${stderr}`);
    if (code.includes('send(')) assert.ok(Number(/samples (\d+)/.exec(stdout)[1]) > 24000);
  });
  for (const file of ['chao.wav', 'don-hang.wav']) assert.equal(readFileSync(join(work, file)).subarray(0, 4).toString(), 'RIFF');
});

test('the web page and its programs', { skip: chrome ? false : 'no Chrome here' }, async () => {
  const [{ code: page }] = of('html'), cdn = `https://cdn.jsdelivr.net/npm/vivut@${JSON.parse(readFileSync(join(package_, 'package.json'))).version}/src/index.js`, parts = of('js').filter(({ code }) => !/^import /m.test(code)).map(({ code }) => code);
  assert.ok(page.includes(cdn) && parts.length === 2);
  const server = await serve(package_, {
    answer(request, response, path) {
      if (path === '/') return response.writeHead(200, { 'content-type': 'text/html' }).end(page.replace(cdn, '/src/index.js').replace('</title>', '</title><link rel="icon" href="data:,">'));
      if (path === '/api/chat') return response.writeHead(200, { 'content-type': 'text/event-stream' }).end(ANSWER.map((content) => `data: ${JSON.stringify({ choices: [{ delta: { content } }] })}\n\n`).join(''));
      return false;
    },
  }), browser = await launch('--autoplay-policy=no-user-gesture-required');
  try {
    const { evaluate, errors, click } = await browser.open(server.url);
    const [x, y] = await evaluate(() => { const { x, y } = document.querySelector('button').getBoundingClientRect(); return [x + 5, y + 5]; });
    await click(x, y);
    for (const code of parts) {
      await evaluate(async (code) => {
        const { ViVut } = await import('/src/index.js'), Async = (async () => {}).constructor;
        const own = /\bconst tts\b/.test(code) ? [] : [await ViVut.load()];
        await new Async('ViVut', 'showProgress', 'question', ...(own.length ? ['tts'] : []), code)(ViVut, () => {}, 'Chào', ...own);
      }, code);
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
    await server.close();
  }
});

const python = [process.env.PYTHON, '../.venv/Scripts/python.exe', '../.venv/bin/python', 'python3', 'python'].filter(Boolean).map((one) => (one.startsWith('..') ? join(package_, one) : one))
  .find((one) => spawnSync(one, ['-c', 'import vivut, sys; sys.exit(not vivut.__file__)'], { cwd: work }).status === 0);

test('the programs for Python', { skip: python ? false : 'no Python with vivut here; set PYTHON to its path' }, () => {
  const fakes = join(work, 'fakes');
  mkdirSync(fakes);
  writeFileSync(join(fakes, 'sounddevice.py'), 'heard = 0\nclass OutputStream:\n    def __init__(self, **options): assert options == {"samplerate": 24000, "channels": 1}\n    def __enter__(self): return self\n    def __exit__(self, *error): pass\n    def write(self, chunk):\n        global heard\n        heard += len(chunk)\n');
  writeFileSync(join(fakes, 'openai.py'), `from types import SimpleNamespace as S
PIECES = [S(choices=[S(delta=S(content=text))]) for text in ${JSON.stringify(ANSWER)}]
class OpenAI:
    def __init__(self): self.chat = S(completions=S(create=self.create))
    def create(self, **options): assert options["stream"]; return iter(PIECES)
class AsyncOpenAI(OpenAI):
    async def create(self, **options):
        async def answer():
            for piece in PIECES: yield piece
        return answer()
`);
  const programs = of('python').filter(({ code }) => !code.includes('127.0.0.1'));
  assert.equal(programs.length, 6);
  writeFileSync(join(work, 'all.py'), `import json, sys
import sounddevice
from vivut import ViVut
sent = []
async def send(data): sent.append(len(data))
shared = ViVut()
for page, code in json.load(open("programs.json", encoding="utf-8")):
    known = {"MODEL": "m", "messages": [], "send": send, "tts": shared, "answer": ["Chào bạn, ", "hôm nay trời đẹp."], "speaker": sounddevice.OutputStream(samplerate=24000, channels=1)}
    print("##", page, flush=True)
    exec(compile(code, page, "exec"), {**known, "__name__": "__main__"})
assert sounddevice.heard > 48000 and sum(sent) > 4 * 24000, (sounddevice.heard, sum(sent))
print("all of them")
`);
  writeFileSync(join(work, 'programs.json'), JSON.stringify(programs.map(({ page, code }) => [page, code])));
  const { stdout, stderr } = spawnSync(python, ['all.py'], { cwd: work, encoding: 'utf8', env: { ...process.env, PYTHONPATH: fakes, PYTHONUTF8: '1', CUDA_VISIBLE_DEVICES: '-1' } });
  assert.match(stdout, /all of them\s*$/, stdout + stderr);
  for (const file of ['hen.wav', 'hen.srt']) assert.ok(readFileSync(join(work, file)).length > 20, basename(file));
});
