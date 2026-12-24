/** Writes the version of package.json wherever else it stands: node tools/version.mjs [check] */
import { existsSync, readFileSync, writeFileSync } from 'node:fs';

const file = (name) => new URL(`../${name}`, import.meta.url), { version } = JSON.parse(readFileSync(file('package.json')));
const CODE = /(const VERSION = ')[^']*/, JSON_FILE = /("version": ")[^"]*/; // the first in the file
// A page that imports the module from a CDN needs the full version: files of `vivut@1` are kept for days, and after a release a browser would mix two versions.
const ADDRESS = /(npm\/vivut@)[^/'"]+(?=\/src\/index\.js)/;
for (const [name, place] of [['src/index.js', CODE], ['src/remote.js', CODE], ['src/worker.js', CODE], ['src/global.js', CODE], // they tell each other theirs
  ['plugin.json', JSON_FILE], ['.claude-plugin/plugin.json', JSON_FILE], ['server.json', new RegExp(JSON_FILE, 'g')],
  ['skills/vivut-vietnamese-tts/references/javascript.md', ADDRESS], ['../web/src/examples/page.html', ADDRESS], ['../examples/js/browser/index.html', ADDRESS]]) {
  if (name.startsWith('../') && !existsSync(file(name))) continue; // the npm package by itself
  const text = readFileSync(file(name), 'utf8'), right = text.replace(place, `$1${version}`);
  if (text.search(place) < 0) throw new Error(`${name} has no version`);
  if (right === text) continue;
  if (process.argv[2] === 'check') throw new Error(`${name} tells another version than ${version}: run node tools/version.mjs`);
  writeFileSync(file(name), right);
}
