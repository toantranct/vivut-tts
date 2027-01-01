/**
 * Checks the built site and runs every example of src/examples: node tools/check.mjs [--pages] [--only NAME] [--modules FOLDER]
 * (--pages: no examples; --only: just the examples with this in their name)
 *
 * The examples run against the real packages: vivut for Python from ../src with the Python of ../.venv (or VIVUT_PYTHON), vivut for JavaScript from ../js, the server
 * of `vivut serve`, and the libraries of OpenAI, Google and Anthropic as far as they are installed (for JavaScript in the
 * node_modules of --modules). Only the services of the language models and the sound card are stand-ins, see fakes/.
 * What needs ViVút Pro is skipped when its model is not here and cannot be fetched.
 */
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { delimiter, dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { providers } from './fakes/providers.mjs';
import { counted } from '../src/texts.mjs';

const WEB = dirname(dirname(fileURLToPath(import.meta.url))), ROOT = dirname(WEB), SITE = join(WEB, 'dist/site'), FAKES = join(WEB, 'tools/fakes');
const PACKAGE = process.env.VIVUT_JS ?? join(ROOT, 'js');
const option = (name) => (process.argv.includes(name) ? process.argv[process.argv.indexOf(name) + 1] : undefined);
const only = option('--only'), modules = option('--modules') ?? join(ROOT, 'js/node_modules');
const PYTHON = process.env.VIVUT_PYTHON ?? [join(ROOT, '.venv/Scripts/python.exe'), join(ROOT, '.venv/bin/python')].find(existsSync) ?? 'python3', SOURCE = join(ROOT, 'src');
const NO_MODEL = /The model of ViVút Pro could not be fetched|https:\/\/huggingface\.co\S+ could not be loaded/;
let wrong = 0, skipped = 0;
const say = (state, what, more = '') => {
  if (state === 'WRONG') wrong++;
  if (state === 'skipped') skipped++;
  console.log(`${state.padEnd(8)}${what}${more && `  ${more}`}`);
};

// The pages

function pages() {
  const all = new Map(readdirSync(SITE, { recursive: true }).map(String).filter((file) => file.endsWith('.html')).map((file) => {
    const path = `/${file.replaceAll('\\', '/')}`.replace(/index\.html$/, '');
    return [path, readFileSync(join(SITE, file), 'utf8')];
  }));
  const ids = (html) => new Set([...html.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1])), titles = new Map(), problems = [];
  for (const [path, html] of all) {
    const problem = (text) => problems.push(`${path} ${text}`);
    const visible = html.replace(/<(script|pre)[^]*?<\/\1>/g, '');
    for (const pattern of [/\[\[|\]\](?!,)/, /\{\{|\}\}/, /\bundefined\b|\bNaN\b/, / style="/, /<script(?![^>]*(?: src=|application\/))/, / on\w+="/]) {
      const found = pattern.exec(visible);
      if (found) problem(`has ${JSON.stringify(visible.slice(Math.max(0, found.index - 30), found.index + 40))}`);
    }
    const own = ids(html), list = [...html.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]);
    for (const id of list.filter((id, i) => list.indexOf(id) !== i)) problem(`has the id ${id} twice`);
    for (const [, to] of html.matchAll(/ href="(\/[^"]*|#[^"]*)"/g)) {
      const [address, anchor] = to.split('#'), target = address || path;
      if (/\.\w+$/.test(target)) {
        if (!existsSync(join(SITE, target))) problem(`links to ${to}, which does not exist`);
      } else if (!all.has(target)) problem(`links to ${to}, which does not exist`);
      else if (anchor && !(target === path ? own : ids(all.get(target))).has(anchor)) problem(`links to ${to}, which has no such part`);
    }
    if (path === '/404.html') continue;
    const title = /<title>([^<]*)/.exec(html)[1], description = /name="description" content="([^"]*)"/.exec(html)?.[1] ?? '';
    if (titles.has(title)) problem(`has the title of ${titles.get(title)}`);
    titles.set(title, path);
    if (title.indexOf('ViVút') < 30) problem(`shows the name so early in its title that a tab can cut it: ${title}`);
    if (description.length < 60 || description.length > 220) problem(`has a description of ${description.length} letters`);
    const other = path.startsWith('/en/') ? path.slice(3) : `/en${path}`;
    if (!all.has(other)) problem(`has no page in the other language, ${other}`);
    else {
      const headings = (page) => [...page.matchAll(/<h2 id="([\w-]+)"/g)].map((m) => m[1]).join(' ');
      if (headings(html) !== headings(all.get(other))) problem('has other parts than the page in the other language');
    }
  }
  if (problems.length) for (const problem of problems) say('WRONG', problem);
  else say('fine', `${all.size} pages: links, anchors, titles, descriptions, both languages, no inline scripts or styles`);
}

/** The documentation as numbered chapters, and the same pages as Markdown for assistants. */
function chapters() {
  const problems = [], plain = (html) => html.replace(/<[^>]*>/g, '').replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/\s+/g, ' ').trim();
  const list = readFileSync(join(SITE, 'llms.txt'), 'utf8');
  let count = 0;
  for (const prefix of ['', 'en/']) {
    let menuBefore = '';
    for (const file of readdirSync(join(SITE, prefix, 'docs')).filter((name) => name.endsWith('.md'))) {
      const name = file.slice(0, -3), html = readFileSync(join(SITE, prefix, name === 'start' ? 'docs/index.html' : `docs/${name}/index.html`), 'utf8'), text = readFileSync(join(SITE, prefix, 'docs', file), 'utf8');
      const problem = (what) => problems.push(`/${prefix}docs/${name}: ${what}`);
      count++;
      const [, chapter] = /<h1[^>]*><span class="n">(\d+)\.<\/span>/.exec(html) ?? [], heads = [...html.matchAll(/<h2 id="([\w-]+)"><span class="n">([\d.]+)<\/span> ([^]*?) <a class="anchor"/g)];
      if (!chapter) problem('has no number');
      if (heads.length !== (html.match(/<h2/g) ?? []).length) problem('has a heading without a number');
      heads.forEach(([, , n], i) => n === `${chapter}.${i + 1}` || problem(`has ${n} where ${chapter}.${i + 1} should be`));
      const menu = /<nav id="menu"[^]*?<\/nav>/.exec(html)[0], inside = [...menu.matchAll(/<a href="#([\w-]+)"><span class="n">([\d.]+)<\/span> ([^]*?)<\/a>/g)];
      if (heads.length > 1 && inside.map(([, id, n, title]) => [id, n, plain(title)].join()).join('|') !== heads.map(([, id, n, title]) => [id, n, plain(title)].join()).join('|')) problem('has other parts in its menu than in its text');
      const all = [...menu.matchAll(/<a href="\/[^>]*><span class="n">(\d+)\.<\/span> ([^<]*)/g)].map(([, n, title]) => `${n}. ${title}`).join('|');
      if (menuBefore && all !== menuBefore) problem('has another menu than the other pages');
      menuBefore = all;
      // The Markdown says the same
      if (!text.startsWith(`# ${chapter}. `)) problem(`${file} does not begin with its number`);
      const words = text.replace(/^```[^]*?^```$/gm, '').split('\n').filter((line) => line.startsWith('## ')).map((line) => line.slice(3).replaceAll('`', ''));
      if (words.join('|') !== heads.map(([, , n, title]) => `${n} ${plain(title)}`).join('|')) problem(`${file} has other headings`);
      for (const pattern of [/\{\{|\}\}/, /\]\((?!https?:|mailto:)/, /\(say:/, /\bundefined\b|\bNaN\b/, /\u0000/, /<!--/]) {
        const found = pattern.exec(text.replace(/^```[^]*?^```$/gm, ''));
        if (found) problem(`${file} has ${JSON.stringify(text.slice(Math.max(0, found.index - 30), found.index + 40))}`);
      }
      if (!list.includes(`/${prefix}docs/${file})`)) problem(`${file} is not in llms.txt`);
    }
  }
  if (problems.length) for (const one of problems) say('WRONG', one);
  else say('fine', `${count} pages of documentation: chapters and parts are numbered alike in text, menu and Markdown, llms.txt has them all`);
}

/**
 * Every letter that a page can show has to be in the font that it is shown with. Otherwise the browser takes it from
 * another font, and a word like "nghĩa" looks broken. The scripts are searched, too: some of their words appear later.
 */
function letters() {
  const folder = join(SITE, 'assets', readdirSync(join(SITE, 'assets'))[0]), css = readFileSync(join(folder, 'css/site.css'), 'utf8');
  const faces = [...css.matchAll(/@font-face\s*\{([^}]*)\}/g)].map(([, rule]) => ({
    family: /font-family:\s*"([^"]+)"/.exec(rule)[1],
    weight: /font-weight:\s*(\d+)/.exec(rule)?.[1] ?? '400',
    ranges: (/unicode-range:([^;]+)/.exec(rule)?.[1] ?? '').split(',').map((r) => /U\+([\dA-F]+)(?:-([\dA-F]+))?/i.exec(r)).filter(Boolean).map(([, a, b]) => [parseInt(a, 16), parseInt(b ?? a, 16)]),
  })).filter(({ ranges }) => ranges.length);
  const has = ({ ranges }, c) => ranges.some(([a, b]) => a <= c && c <= b);
  const text = faces.filter(({ family }) => family === 'Be Vietnam Pro'), code = faces.filter(({ family }) => family === 'JetBrains Mono'), missing = new Map();
  if (text.length < 2 || !code.length) return say('WRONG', 'the fonts are not in the style sheet as expected');
  const look = (where, words, fonts) => {
    for (const letter of words.normalize('NFC')) {
      if (letter.trim() && !/\p{Extended_Pictographic}|\ufe0f/u.test(letter) && !fonts.every((font) => has(font, letter.codePointAt(0)))) {
        const key = `${letter} (U+${letter.codePointAt(0).toString(16).toUpperCase().padStart(4, '0')}) is not in ${fonts[0].family}`;
        missing.set(key, (missing.get(key) ?? new Set()).add(where));
      }
    }
  };
  const names = { amp: '&', lt: '<', gt: '>', quot: '"', nbsp: '\u00a0' };
  const plain = (html) => html.replace(/<[^>]*>/g, ' ').replace(/&#(\d+);/g, (_, n) => String.fromCodePoint(n)).replace(/&(\w+);/g, (all, name) => names[name] ?? all);
  for (const file of readdirSync(SITE, { recursive: true }).map(String).filter((f) => f.endsWith('.html'))) {
    const html = readFileSync(join(SITE, file), 'utf8').replace(/^[^]*?<body/, '<body').replace(/<script[^>]*>[^]*?<\/script>/g, ''), kept = [];
    const rest = html.replace(/<(pre|code)\b[^>]*>([^]*?)<\/\1>/g, (_, tag, inner) => (kept.push(inner), ' '));
    look(file, plain(kept.join(' ')), code);
    look(file, plain(rest) + [...rest.matchAll(/ (?:data-[\w-]+|title|placeholder)="([^"]*)"/g)].map((m) => plain(m[1])).join(' '), text);
  }
  for (const file of readdirSync(join(folder, 'js'))) {
    const words = readFileSync(join(folder, 'js', file), 'utf8').replace(/\/\*[^]*?\*\/|(?<=^|\s)\/\/.*$/gm, '');
    look(`js/${file}`, [...words.matchAll(/'([^'\n]*)'|`([^`]*)`/g)].map((m) => m[1] ?? m[2]).join(' ').replace(/\\u\w{4}|\\\w/g, ''), text);
  }
  if (!missing.size) return say('fine', `every letter of the pages and scripts is in its font (${text.map((f) => `${f.family} ${f.weight}`).join(', ')}, ${code[0].family})`);
  for (const [what, where] of missing) say('WRONG', what, `for example in ${[...where].slice(0, 3).join(', ')}`);
}

/** The score for reading numbers and dates stands in numbers.json, too, for sentences: it has to be that of the raw results. */
function scores() {
  const { text } = JSON.parse(readFileSync(join(WEB, 'src/data/numbers.json'), 'utf8')), problems = [];
  const all = counted((name) => readFileSync(join(ROOT, 'benchmarks/text/results', `${name}.json`), 'utf8')), round = (x) => Math.round(1000 * x) / 10;
  for (const [id, prefix] of [['vivut', ''], ['sea-g2p', 'base']]) {
    const { right, of, share, interval: [low, high] } = all.find((one) => one.id === id), key = (name) => (prefix ? `${prefix}_${name}` : name);
    for (const [name, value] of [['of', of], [prefix || 'right', right], [key('percent'), round(share)], [key('low'), round(low)], [key('high'), round(high)]]) {
      if (text[name] !== value) problems.push(`text.${name} is ${text[name]} in numbers.json, but ${value} in the raw results`);
    }
  }
  if (problems.length) for (const problem of problems) say('WRONG', problem);
  else say('fine', `the score of the text benchmark is that of its raw results (${text.right} of ${text.of})`);
}

/** The first sentence of the site, and all that is offered to try: every word has to be spoken, by each edition that offers it. */
async function sentences() {
  const { ViVut } = await import(pathToFileURL(join(PACKAGE, 'src/index.js')));
  const light = await ViVut.load(), pro = await ViVut.load({ edition: 'pro' }).catch((error) => error), html = readFileSync(join(SITE, 'index.html'), 'utf8');
  if (pro instanceof Error) say(NO_MODEL.test(pro) ? 'skipped' : 'WRONG', 'the samples for ViVút Pro', String(pro.message));
  const texts = [[/<textarea[^>]*>([^<]*)/.exec(html)[1]], [/<p [^>]*id="answer"[^>]*>([^<]*)/.exec(html)[1], 'light'],
    ...[...html.matchAll(/<button (?![^>]*class="ai")(?:[^>]*data-edition="(\w+)")?[^>]*data-text="([^"]*)"/g)].map(([, edition, text]) => [text, edition])];
  for (const [text, tts] of texts.flatMap(([text, edition]) => [light, pro].filter((tts) => tts.edition && (edition ?? tts.edition) === tts.edition).map((tts) => [text, tts]))) {
    const { words } = await tts.speak(text), written = text.replace(/\[[^\]]*\]/g, ' ').split(/\s+/).filter(Boolean).join(' ');
    const spoken = words.map((w) => w.text).join(' ');
    say(spoken === written ? 'fine' : 'WRONG', `all words are spoken (${tts.edition}): ${written.slice(0, 60)}`, spoken === written ? '' : `\n        spoken: ${spoken.slice(0, 300)}`);
  }
}

/** Every text on every ground of src/css/tokens.css has 4.5:1, what is to be seen of a control 3:1 (WCAG AA). */
function colours() {
  const [light, dark] = readFileSync(join(WEB, 'src/css/tokens.css'), 'utf8').split(':root[data-theme=dark]');
  for (const [theme, css] of Object.entries({ dark, light })) {
    const colour = (name) => new RegExp(`--${name}: #(\\w{6})`).exec(css)[1];
    const bright = (name) => [0, 2, 4].map((at) => parseInt(colour(name).slice(at, at + 2), 16) / 255).map((x) => (x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4)).reduce((sum, x, i) => sum + x * [0.2126, 0.7152, 0.0722][i], 0);
    const contrast = (a, b) => ((x, y) => (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05))(bright(a), bright(b)), GROUNDS = ['paper', 'surface', 'hover', 'voice-soft'];
    const pairs = [...['ink', 'ink-soft', 'ink-faint', 'voice-ink'].flatMap((text) => GROUNDS.map((ground) => [text, ground, 4.5])), ...['control', 'focus'].flatMap((edge) => GROUNDS.map((ground) => [edge, ground, 3])),
      ['on-voice', 'voice', 4.5], ['on-voice', 'voice-strong', 4.5]];
    const weak = pairs.filter(([a, b, least]) => contrast(a, b) < least).map(([a, b, least]) => `${a} on ${b} ${contrast(a, b).toFixed(2)} < ${least}`);
    say(weak.length ? 'WRONG' : 'fine', weak.length ? `${theme}: ${weak.join(', ')}` : `${theme}: the contrast of ${pairs.length} pairs of colours, the least is ${Math.min(...pairs.map(([a, b]) => contrast(a, b))).toFixed(1)}`);
  }
}

/** The commands and links for assistants on the first page are those of the page about them, in both languages. */
function assistants() {
  for (const [folder, lang] of [['', 'vi'], ['en', 'en']]) {
    const home = readFileSync(join(SITE, folder, 'index.html'), 'utf8'), manual = readFileSync(join(SITE, folder, 'docs/ai/index.html'), 'utf8');
    const text = (html) => html.replace(/<[^>]+>/g, ''), part = /<section class="helpers[^]*?<\/section>/.exec(home)[0] + /id="panel-ai"[^]*?(?=<\/section>)/.exec(home)[0];
    const wanted = [...[...part.matchAll(/<code>([^]*?)<\/code>/g)].flatMap((m) => text(m[1]).split('\n')), ...[...part.matchAll(/href="((?:cursor|https):[^"]*)"/g)].map((m) => m[1])];
    const missing = wanted.filter((one) => !(one.includes('://') ? manual : text(manual)).includes(one));
    say(missing.length || wanted.length < 7 ? 'WRONG' : 'fine', `the first page (${lang}) installs assistants as chapter 2 does`, missing.length ? `not there: ${missing.join(' | ')}` : `${wanted.length} commands and links`);
  }
}

/** Every public name of both packages has to be on the page "Reference". */
async function names() {
  const words = new Set((readFileSync(join(WEB, 'src/docs/reference.en.md'), 'utf8').match(/`[^`]*`/g) ?? []).join(' ').match(/[A-Za-z_]\w*/g));
  const types = readFileSync(join(ROOT, 'js/index.d.ts'), 'utf8').replace(/\/\*[^]*?\*\//g, '');
  const javascript = [...types.matchAll(/^  (?:static |readonly |private )*(\w+)\??[(:]/gm)].map((m) => m[1]).filter((name) => !['constructor', 'text', 'start', 'end', 'loaded', 'total'].includes(name));
  const program = 'import inspect, vivut\nfrom vivut import ViVut, Audio, Voice\nnames = [n for c in (ViVut, Audio) for n in dir(c) if n[0] != "_"] + [n for n in Voice.__annotations__ if n[0] != "_"] + list(inspect.signature(ViVut).parameters)\nfor f in (ViVut.speak, ViVut.stream, ViVut.astream): names += inspect.signature(f).parameters\nprint(*sorted(set(names) - {"self", "text", "join"} | {n for n in vivut.__all__ if n[0] != "_"}))';
  const { code, out } = await run(PYTHON, ['-c', program], { env: { PYTHONPATH: SOURCE } });
  if (code) return say('skipped', 'the names of the Python package', out.trim().split('\n').at(-1));
  for (const [where, list] of [['JavaScript', javascript], ['Python', out.trim().split(/\s+/)]]) {
    const missing = [...new Set(list)].filter((name) => !words.has(name));
    say(missing.length ? 'WRONG' : 'fine', missing.length ? `the reference does not mention ${missing.join(', ')} (${where})` : `the reference has all ${new Set(list).size} public names of ${where}`);
  }
}

// The examples

function run(command, args, { env = {}, cwd, seconds = 60 } = {}) {
  return new Promise((resolve) => {
    const child = spawn(command, args, { cwd, env: { ...process.env, ...env } });
    let out = '';
    child.stdout.on('data', (data) => (out += data));
    child.stderr.on('data', (data) => (out += data));
    const timer = setTimeout(() => child.kill(), seconds * 1000);
    child.on('error', (error) => resolve({ code: -1, out: String(error) }));
    child.on('close', (code) => (clearTimeout(timer), resolve({ code, out })));
  });
}

const example = (name) => readFileSync(join(WEB, 'src/examples', name), 'utf8').replace(/\[\[((?:(?!\|\|)[^])*)\|\|[^]*?\]\]/g, '$1');

async function examples() {
  const folder = mkdtempSync(join(tmpdir(), 'vivut-examples-')), llm = await providers();
  mkdirSync(join(folder, 'node_modules'));
  symlinkSync(PACKAGE, join(folder, 'node_modules/vivut'), 'junction');
  if (existsSync(modules)) {
    for (const name of readdirSync(modules)) if (name !== 'vivut' && !name.startsWith('.')) symlinkSync(join(modules, name), join(folder, 'node_modules', name), 'junction');
  }
  writeFileSync(join(folder, 'package.json'), '{ "type": "module" }');

  const names = readdirSync(join(WEB, 'src/examples')).filter((name) => !only || name.includes(only));
  const wantsPro = (name) => /vivut-pro/.test(example(name)), servers = [];
  const serve = async (...more) => {
    const port = 18040 + Math.floor(Math.random() * 1000), server = spawn(PYTHON, ['-m', 'vivut', 'serve', '--port', String(port), ...more], { stdio: 'ignore', env: { ...process.env, PYTHONPATH: SOURCE } });
    servers.push(server);
    for (let i = 0; i < 60 && server.exitCode === null; i++) {
      if (await fetch(`http://127.0.0.1:${port}/health`).then((answer) => answer.ok, () => false)) return port;
      await new Promise((resolve) => setTimeout(resolve, 250));
    }
    return null;
  };
  const [light, pro] = await Promise.all([serve(), names.some(wantsPro) ? serve('--edition', 'pro') : null]); // the ports

  const env = {
    PYTHONPATH: [FAKES, SOURCE].join(delimiter), PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8', OPENAI_API_KEY: 'none', OPENAI_BASE_URL: `${llm.address}/v1`, ANTHROPIC_API_KEY: 'none',
    ANTHROPIC_BASE_URL: llm.address, GEMINI_API_KEY: 'none', GOOGLE_GEMINI_BASE_URL: llm.address, NODE_NO_WARNINGS: '1', LC_ALL: 'C.UTF-8',
  };
  const check = async (name) => {
    const port = wantsPro(name) ? pro : light, code = example(name).replaceAll('http://127.0.0.1:11434', llm.address).replaceAll('127.0.0.1:8040', `127.0.0.1:${port}`);
    const kind = name.split('.').at(-1), here = `http://127.0.0.1:${port}`;
    if (!port && /127\.0\.0\.1:8040/.test(example(name))) return say('skipped', name, `the server${wantsPro(name) ? ' with ViVút Pro' : ''} does not start`);
    let result;
    if (kind === 'py') {
      writeFileSync(join(folder, name), code.replace(/^#.*---8<---.*$/gm, ''));
      result = await run(PYTHON, [name], { cwd: folder, env });
      const missing = /No module named '([\w.]+)'/.exec(result.out)?.[1];
      if (missing && !/^(vivut|fakes)/.test(missing)) return say('skipped', name, `${missing} is not installed`);
    } else if (kind === 'js' || kind === 'html') {
      const script = kind === 'html' ? /<script[^>]*>([^]*)<\/script>/.exec(code)[1].replace(/https:[^"]*vivut[^"]*/, 'vivut') : code;
      const inPage = /\.play\(|document/.test(script);
      const start = `import { browser, finish } from ${JSON.stringify(`file:///${FAKES.replaceAll('\\', '/')}/browser.mjs`)};\n${inPage ? `browser(${JSON.stringify(llm.address)});\n` : ''}`;
      writeFileSync(join(folder, `${name}.mjs`), `${start}${script}\nawait finish();\n`);
      result = await run(process.execPath, [`${name}.mjs`], { cwd: folder, env });
      const missing = /Cannot find package '([^']+)'/.exec(result.out)?.[1];
      if (missing) return say('skipped', name, `${missing} is not installed`);
    } else if (kind === 'sh') {
      const commands = code.split(/\n(?=curl)/).filter((part) => part.startsWith('curl')).join('\n').replaceAll('curl ', 'curl -sS --fail-with-body ');
      if (!commands) return say('skipped', name, 'only commands that install or start something');
      // On Windows, curl does not take the letters of its arguments as UTF-8: the body goes into a file.
      writeFileSync(join(folder, name), commands.replace(/(-d|--json) '([^']*)'/g, (_, option, body) => {
        writeFileSync(join(folder, `${name}.json`), body);
        return `${option === '--json' ? '--json' : '--data-binary'} @${name}.json`;
      }));
      result = await run('bash', [name], { cwd: folder, env });
    } else if (kind === 'ps1') {
      if (process.platform !== 'win32') return say('skipped', name, 'only on Windows');
      const own = join(folder, `${name}.out`), script = join(folder, name);
      mkdirSync(own);
      writeFileSync(script, code);
      // As if it had been pasted. From a file, Windows PowerShell would take the letters for those of an old code page.
      result = await run('powershell', ['-NoProfile', '-NonInteractive', '-Command', `& ([scriptblock]::Create([IO.File]::ReadAllText('${script}', [Text.Encoding]::UTF8)))`], { cwd: own, env });
      const body = /'(\{[^']*\})'/.exec(code)[1], right = Buffer.from(await (await fetch(`${here}/v1/audio/speech`, { method: 'POST', body })).arrayBuffer());
      if (!existsSync(join(own, 'chao.mp3')) || !readFileSync(join(own, 'chao.mp3')).equals(right)) result = { code: 1, out: `The file is not what the server says to this request.\n${result.out}` };
    } else return say('skipped', name, 'nothing that can be run here');
    if (result.code && NO_MODEL.test(result.out)) return say('skipped', name, 'the model of ViVút Pro is not here');
    const sound = Number(/HEARD ([\d.]+)/.exec(result.out)?.[1] ?? NaN), mute = sound === 0 && /\.stream\(|\.play\(|astream|WebSocket|stream\?/.test(code) && !/load\.js|normalize/.test(name);
    const good = result.code === 0 && !mute;
    say(good ? 'fine' : 'WRONG', name, good ? (sound ? `${sound} s` : result.out.trim().replace(/\s+/g, ' ').slice(0, 100)) : `\n${mute ? 'It made no sound.\n' : ''}${result.out.trim().slice(-1500)}`);
  };
  // A handler that is only set when the voice is there loses every click before that, without a word.
  for (const name of names) if (/\.onclick = /.test(example(name)) && /await ViVut\.load\(/.test(example(name))) say('WRONG', name, 'a click before the voice is loaded is lost');
  try {
    for (let i = 0; i < names.length; i += 4) await Promise.all(names.slice(i, i + 4).map(check));
  } finally {
    for (const server of servers) server.kill();
    llm.stop();
    rmSync(folder, { recursive: true, force: true });
  }
}

if (!only) {
  pages();
  chapters();
  scores();
  letters();
  colours();
  assistants();
  await names();
  await sentences();
}
if (!process.argv.includes('--pages')) await examples();
console.log(wrong ? `${wrong} WRONG, ${skipped} skipped` : `All fine, ${skipped} skipped.`);
process.exit(wrong ? 1 : 0);
