/**
 * Builds vivut.org into dist/site/: node build.mjs
 *
 * The pages are plain HTML and Markdown in src/. This script puts the frame around them, picks one of
 * the two languages, copies the npm package from ../js, and writes what a static site needs besides
 * (headers, service worker, sitemap). There is no framework and no bundler: what is in src/js and
 * src/css is what the browser gets.
 *
 * Two languages in one file: "[[tiếng Việt||English]]". Pages of documentation are one file each.
 * Another place for the package: VIVUT_JS=path node build.mjs. Another one for the site: VIVUT_SITE=path
 */
import { createHash } from 'node:crypto';
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join, relative } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { brotliCompressSync, constants } from 'node:zlib';
import { browsers, clarity, facts, map, name as nameOf, speed } from './src/charts.mjs';
import { docs } from './src/docs.mjs';
import { escape, highlight, lines } from './src/highlight.mjs';
import { layout } from './src/layout.mjs';
import { measured } from './src/github.mjs';
import { clarityTable, fence, markdownOf, speedTable } from './src/markdown.mjs';
import config from './site.config.mjs';

const ROOT = dirname(fileURLToPath(import.meta.url)), SRC = join(ROOT, 'src');
const SITE = process.env.VIVUT_SITE ?? join(ROOT, 'dist', 'site'), DIST = `${SITE}-new`; // it takes the place of the other one when all has gone well
const LANGUAGES = ['vi', 'en'];
const read = (...path) => readFileSync(join(...path), 'utf8');
const files = (folder) => readdirSync(folder, { recursive: true }).map(String).filter((f) => statSync(join(folder, f)).isFile()).map((f) => f.replaceAll('\\', '/')).sort();

function write(path, data) {
  const to = join(DIST, path);
  mkdirSync(dirname(to), { recursive: true });
  writeFileSync(to, data);
}

/** One of the two languages of a text. */
export const pick = (text, lang) => text.replace(/\[\[((?:(?!\]\]|\|\|)[^])*)\|\|((?:(?!\]\])[^])*)\]\]/g, (_, vi, en) => (lang === 'vi' ? vi : en));

rmSync(DIST, { recursive: true, force: true });

// The package that speaks. Browsers keep its files for ever, so their address changes with their content and not only with
// the version: a browser that had some files of an older build and took the others from a newer one stayed silent.
const packageDir = process.env.VIVUT_JS ?? join(ROOT, '../js');
const voice = JSON.parse(read(packageDir, 'package.json'));
// The model and the recordings of ViVút Pro are too large for the package, which knows them by their SHA-256. If they are here, they
// become a part of the site. Without them a browser gets them where the package gets them, from Hugging Face (see src/_headers).
const { FILES: LARGE, TEXT } = await import(pathToFileURL(join(packageDir, 'src/pro/sizes.js')));
const isPro = (file) => file.startsWith('src/pro/'), isLarge = (file) => isPro(file) && file.slice(8) in LARGE;
const found = Object.keys(LARGE).filter((name) => existsSync(join(packageDir, 'src/pro', name)));
const hasPro = Object.entries(LARGE).every(([name, { sha256 }]) => found.includes(name) && createHash('sha256').update(readFileSync(join(packageDir, 'src/pro', name))).digest('hex') === sha256);
if (found.length && !hasPro) console.warn(`The large files of ViVút Pro in ${join(packageDir, 'src/pro')} are not all there, or not those of src/pro/sizes.js: the site goes without them.`);
const packageFiles = files(join(packageDir, 'src')).map((file) => `src/${file}`).filter((file) => hasPro || !isLarge(file));
const packageHash = createHash('sha256');
for (const file of packageFiles) packageHash.update(file).update(readFileSync(join(packageDir, file)));
const packagePath = `/vivut/${voice.version}-${packageHash.digest('hex').slice(0, 10)}`;
for (const file of packageFiles) {
  mkdirSync(dirname(join(DIST, packagePath, file)), { recursive: true });
  cpSync(join(packageDir, file), join(DIST, packagePath, file));
}

// Styles, scripts, fonts and pictures, under a name that changes with their content.
const assets = new Map();
for (const folder of ['js', 'css', 'img']) {
  if (existsSync(join(SRC, folder))) for (const file of files(join(SRC, folder))) assets.set(`${folder}/${file}`, readFileSync(join(SRC, folder, file)));
}
const brand = join(ROOT, '../brand');
assets.set('css/fonts.css', read(brand, 'fonts/fonts.css').replaceAll('url("', 'url("../fonts/'));
for (const file of files(join(brand, 'fonts'))) if (file.endsWith('.woff2')) assets.set(`fonts/${file}`, readFileSync(join(brand, 'fonts', file)));
// One style sheet instead of four requests.
const css = ['css/fonts.css', 'css/tokens.css', 'css/site.css'].map((name) => assets.get(name).toString()).join('\n');
for (const name of ['css/fonts.css', 'css/tokens.css']) assets.delete(name);
assets.set('css/site.css', Buffer.from(css));
const hash = createHash('sha256');
for (const [name, data] of assets) hash.update(name).update(data);
const assetPath = `/assets/${hash.digest('hex').slice(0, 10)}`;
for (const [name, data] of assets) write(`${assetPath}/${name}`, data);

// Pages
const site = { ...config, logo: read(brand, 'logo-inline.svg').trim(), version: voice.version, assets: assetPath, package: `${packagePath}/${voice.main.replace('./', '')}`, pro: hasPro && `${packagePath}/src/` };
const data = Object.fromEntries(readdirSync(join(SRC, 'data')).map((file) => [file.replace('.json', ''), JSON.parse(read(SRC, 'data', file))]));
const numbers = data.numbers, NEEDED = ['model.bin', 'voices.bin', 'text.bin'];
const webBytes = NEEDED.reduce((n, name) => n + statSync(join(packageDir, 'src', name)).size, 0);
/** About what a server sends while somebody waits. */
const compressed = (bytes) => brotliCompressSync(bytes, { params: { [constants.BROTLI_PARAM_QUALITY]: 5 } }).length;
// What a page downloads before the first word: the data, and the scripts of the package as they are sent. And what ViVút Pro adds to that.
const scripts = (wanted) => packageFiles.filter((file) => file.endsWith('.js') && wanted(file)).reduce((n, file) => n + compressed(readFileSync(join(packageDir, file))), 0);
const download = webBytes + scripts((file) => !isPro(file)), more = LARGE['model.bin'].bytes + TEXT.bytes + scripts(isPro);
// Our models are as large as their files are now.
data.benchmark.systems.find(({ id }) => id === 'vivut-js').files_mb = webBytes / 1e6;
data.benchmark.systems.find(({ id }) => id === 'vivut').files_mb = statSync(join(ROOT, '../src/vivut/assets/vivut-1.0.onnx')).size / 1e6;
// Speed has only one source, the comparison: "{{n.python.work}}" is milliseconds of work for a second of speech, "slowest" on the slowest machine.
measured(data.benchmark, data.github);
for (const [name, id] of [['python', 'vivut'], ['javascript', 'vivut-js']]) {
  const { rtf, first_sound_ms: first, memory_mb: memory, files_mb: size } = data.benchmark.systems.find((system) => system.id === id);
  const slowest = Math.max(...data.github.flatMap(({ systems }) => systems.filter((system) => system.id === id).map((system) => system.rtf)));
  numbers[name] = { work: Math.round(rtf * 1000), slowest: Math.round(slowest * 1000), first, memory, size: Number(size.toFixed(1)) };
}
numbers.speed = { sentences: data.benchmark.sentences, cpu: data.benchmark.cpu };
// All systems whose clarity was measured, also those without a measurement of speed.
const everybody = { systems: [...data.benchmark.systems.filter(({ misheard }) => misheard).map((one) => ({ ...one, size: `${one.files_mb.toFixed(one.files_mb < 9.95 ? 1 : 0)} MB` })), ...numbers.systems] };
/** Who cannot be told apart from ViVút: "whisper" or "pho" for that recognizer, "any" for at least one of the two; "quiet" or "noise". */
const equal = (ear, condition, lang) => new Intl.ListFormat(lang === 'vi' ? 'vi' : 'en-GB').format(everybody.systems
  .filter(({ undecided = {} }) => (ear === 'any' ? ['whisper', 'pho'] : [ear]).some((one) => undecided[one]?.includes(condition))).map(nameOf));
/** Numbers and dates as people write them in a language; "{{n.python.work}}" is a number of numbers.json, "{{n.pro.work.light:1}}" one with a digit behind the point. */
const spoken = (text, lang) => text
  .replace(/\{\{n\.([\w.]+)(?::(\d))?\}\}/g, (_, path, digits = 0) => path.split('.').reduce((o, key) => o[key], numbers).toLocaleString(lang, { minimumFractionDigits: digits }))
  .replace(/\{\{(\w+_)?date\}\}/g, (_, part) => new Date(`${(part ? numbers[part.slice(0, -1)] : numbers).date}T12:00`).toLocaleDateString(lang === 'vi' ? 'vi' : 'en-GB', lang === 'vi' ? {} : { day: 'numeric', month: 'long', year: 'numeric' }))
  .replace(/\{\{(repository|model|pro|email|security)\}\}/g, (_, name) => config[name])
  .replace(/\{\{equal:(whisper|pho|any):(quiet|noise)\}\}/g, (_, ear, condition) => equal(ear, condition, lang))
  .replaceAll('{{web_mb}}', (download / 1e6).toLocaleString(lang, { maximumFractionDigits: 1, minimumFractionDigits: 1 }))
  .replaceAll('{{pro_mb}}', Math.round(more / 1e6));
const pages = [];
function page(path, lang, { title, description, body, kind, scripts = [], file }) {
  const url = lang === 'vi' ? path : `/en${path}`;
  pages.push({ path, lang, url, kind });
  write(`${url}${url.endsWith('/') ? 'index.html' : ''}`, layout({ site, path, lang, title, description, body, kind, scripts, file }));
}
const LANGUAGE = { py: 'python', js: 'js', sh: 'sh', ps1: 'powershell', html: 'html', json: 'json', yml: 'yaml', service: 'yaml' };
const block = (code, language) => `<div class="code${language === 'text' ? ' prose' : ''}"><pre><code>${highlight(code.trimEnd(), language)}</code></pre></div>`;
/** An example is a file in src/examples that tools/check.mjs can run. Only what stands between the lines with ---8<--- is shown. */
const source = (name, lang) => {
  const parts = read(SRC, 'examples', name).replaceAll('\r\n', '\n').split(/^.*---8<---.*\n/m);
  return pick(parts[parts.length > 1 ? 1 : 0], lang).replaceAll('{{repository}}', config.repository).trimEnd();
};
const example = (name, lang) => block(source(name, lang), LANGUAGE[name.split('.').at(-1)]);
let sets = 0;
/** Tabs from [[title, html], ...]. Those with the same title are chosen together on a page, see src/js/code.js. */
const panels = (list, lang, label = lang === 'vi' ? 'Chọn' : 'Choose') => {
  const set = `t${++sets}`;
  return `<div class="tabs" data-tabs><div role="tablist" aria-label="${label}">${list.map(([title], i) => `<button type="button" role="tab" id="${set}-${i}" aria-controls="${set}-${i}-panel" aria-selected="${!i}"${i ? ' tabindex="-1"' : ''}>${title}</button>`).join('')}</div>
${list.map(([, html], i) => `<div role="tabpanel" id="${set}-${i}-panel" aria-labelledby="${set}-${i}"${i ? ' hidden' : ''}>${html}</div>`).join('\n')}</div>`;
};
const tabs = (all, lang) => panels(all.map(([title, name]) => [title, example(name, lang)]), lang, lang === 'vi' ? 'Ngôn ngữ' : 'Language');
/** What people give to their assistant: src/prompts/<name>.<language>.md */
const prompt = (name, lang) => spoken(read(SRC, 'prompts', `${name}.${lang}.md`).replaceAll('\r\n', '\n').trim(), lang);
const MOODS = { vui: '[[Vui||Happy]]', 'an-can': '[[Ân cần||Caring]]', buon: '[[Buồn||Sad]]', 'ngac-nhien': '[[Ngạc nhiên||Surprised]]', gap: '[[Gấp||Urgent]]', buc: '[[Bực||Annoyed]]' };
const moods = config.moods.length ? `<fieldset>
<legend>[[Cảm xúc||Mood]]</legend>
<label><input type="radio" name="mood" value="" checked><span>[[Bình thường||Neutral]]</span></label>
${config.moods.map((id) => `<label><input type="radio" name="mood" value="${id}"><span>${MOODS[id]}</span></label>`).join('\n')}
</fieldset>` : '';
/** The button that copies a prompt. */
const forAssistants = (name, lang) => pick(`<button type="button" class="ai" data-text="${escape(prompt(name, lang)).replaceAll('"', '&quot;').replaceAll('\n', '&#10;')}" data-done="[[Dán vào Claude Code, Codex hoặc Cursor.||Paste it into Claude Code, Codex or Cursor.]]">[[Sao chép prompt cho AI||Copy prompt for AI]]</button>`, lang);
// The copy of the sentence that gives its field the right height, so that nothing moves when the scripts start.
const home = read(SRC, 'pages/home.html').replace('{{moods}}', moods).replace('<form id="demo"', '<form id="demo" data-size="l"')
  .replace(/<div class="field">(?=<textarea[^>]*>([^<]*))/, (_, sentence) => `<div class="field" data-value="${sentence} ">`);
for (const lang of LANGUAGES) {
  page('/', lang, {
    kind: 'home',
    title: pick('[[Chuyển văn bản tiếng Việt thành giọng nói | ViVút||Open-source Vietnamese text to speech | ViVút]]', lang),
    description: pick('[[ViVút chuyển văn bản tiếng Việt thành giọng nói ngay trên máy bạn. Nghe thử trong trình duyệt, cài gói Python, JavaScript hoặc chạy máy chủ REST.||ViVút is an open-source Vietnamese text-to-speech model. Try it in your browser, install the Python or JavaScript package, or run a local REST server.]]', lang),
    body: spoken(pick(home, lang), lang)
      .replace('{{facts}}', () => facts(data.benchmark, data.browsers, lang))
      .replace('{{browsers}}', () => browsers(data.browsers, lang))
      .replace('{{speed}}', () => speed(data.benchmark, lang))
      .replace('{{map}}', () => map(data.benchmark, lang))
      .replace('{{clarity}}', () => clarity(data.benchmark, lang, { labelledby: 'clear-title' }))
      .replace(/\{\{data\.(\w+)\.(\w+)\}\}/g, (_, file, key) => JSON.stringify(data[file][key]))
      .replace(/\{\{ai:(\w+)\}\}/g, (_, name) => forAssistants(name, lang))
      // An option such as --marketplace is not broken behind its hyphens.
      .replace(/\{\{code:(\w+):([^}]*)\}\}/g, (_, language, code) => block(code, language).replace(/--[\w-]+/g, '<span class="whole">$&</span>'))
      .replace(/\{\{example:([\w.]+)\}\}/g, (_, name) => example(name, lang).replace(/<code>([^]*)<\/code>/, (_, code) => `<code>${lines(code)}</code>`)),
    scripts: ['js/demo.js', 'js/tones.js', 'js/writing.js', 'js/say.js', 'js/code.js'],
  });
}
const chart = (machine, lang) => clarity(everybody, lang, { machine });
const { normalize } = await import(pathToFileURL(join(packageDir, voice.main)));
const manual = await docs({ LANGUAGES, config, exists: (path) => existsSync(join(SRC, path)), read: (...path) => read(SRC, ...path), spoken, block, example, tabs, panels, prompt, chart, speed: (lang) => speed(data.benchmark, lang, { labelledby: 'speed', device: false, open: true }), runs: data.github, normalize });
for (const one of manual) page(one.path, one.lang, one);
write('/404.html', layout({
  site, path: '/404.html', lang: 'vi', kind: 'missing', title: 'Không có trang này | ViVút', description: '',
  body: read(SRC, 'pages/404.html'), scripts: [],
}));

// The documentation for assistants: every page as Markdown, a list of them (llmstxt.org), and all in one file.
for (const one of manual) {
  one.markdown = markdownOf(one, {
    url: config.url, example: (name) => fence(source(name, one.lang), LANGUAGE[name.split('.').at(-1)]), prompt: (name) => prompt(name, one.lang),
    speed: () => speedTable(data.benchmark, one.lang), chart: (machine) => clarityTable(everybody, machine, one.lang),
  });
  write(one.file, one.markdown);
}
const listed = (lang) => manual.filter((one) => one.lang === lang).map(({ n, heading, file, description }) => `- [${n}. ${heading}](${config.url}${file}): ${description}`).join('\n');
write('/llms.txt', spoken(read(SRC, 'llms.md').replaceAll('\r\n', '\n'), 'en').replace('{{english}}', () => listed('en')).replace('{{vietnamese}}', () => listed('vi')).replaceAll('{{url}}', config.url));
write('/llms-full.txt', manual.filter(({ lang }) => lang === 'en').map(({ markdown }) => markdown.trim()).join('\n\n---\n\n') + '\n');

// What a static site needs besides its pages.
const shell = ['/', '/en/', ...[...assets.keys()].map((name) => `${assetPath}/${name}`)];
write('/sw.js', read(SRC, 'sw.js')
  .replace("'%ASSETS%'", JSON.stringify(assetPath))
  .replace("'%VOICE%'", JSON.stringify(packagePath))
  .replace("['%SHELL%']", JSON.stringify(shell))
  .replace("['%ALL_PAGES%']", JSON.stringify(pages.map(({ url }) => url)))
  .replace("['%VOICE_FILES%']", JSON.stringify(packageFiles.filter((file) => !isPro(file)).map((file) => `${packagePath}/${file}`)))
  // Of ViVút Pro all that is needed before the first word. A recording is kept when somebody has heard it.
  .replace("['%PRO_FILES%']", JSON.stringify(packageFiles.filter((file) => isPro(file) && !file.includes('/sounds-')).map((file) => `${packagePath}/${file}`)))
  .replace("'%LARGE%'", JSON.stringify(Object.fromEntries(Object.entries(LARGE).map(([name, { sha256 }]) => [`${packagePath}/src/pro/${name}`, `/vivut-pro/${sha256}`])))));
// The Markdown of a page says of itself that the page is the original.
const originals = manual.map(({ file, lang, path }) => `${file}\n  Content-Type: text/markdown; charset=utf-8\n  Link: <${config.url}${lang === 'en' ? '/en' : ''}${path}>; rel="canonical"\n`);
write('/_headers', `${read(SRC, '_headers').trimEnd()}\n\n${originals.join('\n')}`);
// Where people who find a weakness should write (RFC 9116). It has to name a day on which it is out of date.
write('/.well-known/security.txt', `Contact: mailto:${config.security}
Expires: ${new Date(Date.now() + 365 * 864e5).toISOString().slice(0, 10)}T00:00:00.000Z
Preferred-Languages: vi, en
Canonical: ${config.url}/.well-known/security.txt
Policy: ${config.repository}/blob/main/SECURITY.md
`);
write('/robots.txt', `User-agent: *\nAllow: /\n\nSitemap: ${config.url}/sitemap.xml\n`);
const alternates = (path) => LANGUAGES.map((lang) => `<xhtml:link rel="alternate" hreflang="${lang}" href="${config.url}${lang === 'vi' ? path : `/en${path}`}"/>`).join('');
write('/sitemap.xml', `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:xhtml="http://www.w3.org/1999/xhtml">
${pages.map(({ url, path }) => `<url><loc>${config.url}${url}</loc>${alternates(path)}</url>`).join('\n')}
</urlset>
`);
for (const file of ['favicon.svg', 'favicon.ico', 'apple-touch-icon.png', 'icon-192.png', 'icon-512.png', 'icon-maskable-512.png', 'share-vi.png', 'share-en.png']) {
  write(`/${file}`, readFileSync(join(brand, file)));
}
write('/site.webmanifest', JSON.stringify({
  name: config.name, short_name: config.name, lang: 'vi', start_url: '/', display: 'standalone', background_color: '#ffffff', theme_color: '#ffffff',
  description: 'Giọng đọc tiếng Việt chạy ngay trên máy của bạn',
  icons: [
    { src: '/icon-192.png', sizes: '192x192', type: 'image/png' },
    { src: '/icon-512.png', sizes: '512x512', type: 'image/png' },
    { src: '/icon-maskable-512.png', sizes: '512x512', type: 'image/png', purpose: 'maskable' },
  ],
}));

rmSync(SITE, { recursive: true, force: true, maxRetries: 5 });
renameSync(DIST, SITE);

// How heavy the first view is, as a browser gets it.
const sent = (path) => {
  const bytes = readFileSync(join(SITE, path));
  return /\.(html|css|js|json|svg)$/.test(path) ? compressed(bytes) : bytes.length;
};
const first = ['/index.html', `${assetPath}/css/site.css`, ...['demo', 'score', 'pitch', 'speed', 'voice', 'tones', 'writing', 'code', 'offline', 'old', 'theme'].map((name) => `${assetPath}/js/${name}.js`),
  ...[...assets.keys()].filter((name) => name.endsWith('.woff2')).map((name) => `${assetPath}/${name}`)].filter((path) => existsSync(join(SITE, path)));
const sizes = first.map((path) => [relative(assetPath, path).replaceAll('\\', '/'), sent(path)]);
console.log(sizes.map(([name, size]) => `${(size / 1000).toFixed(1).padStart(7)} KB  ${name}`).join('\n'));
console.log(`${(sizes.reduce((n, [, size]) => n + size, 0) / 1000).toFixed(1).padStart(7)} KB  first view, compressed`);
console.log(`${pages.length} pages, the voice is vivut ${voice.version} (${(packageFiles.reduce((n, file) => n + statSync(join(packageDir, file)).size, 0) / 1e6).toFixed(1)} MB), ViVút Pro comes from ${hasPro ? 'the site itself' : 'Hugging Face'}`);
