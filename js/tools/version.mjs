/** Writes the version of package.json wherever else it stands: node tools/version.mjs [check] */
import { readFileSync, writeFileSync } from 'node:fs';

const file = (name) => new URL(`../${name}`, import.meta.url), { version } = JSON.parse(readFileSync(file('package.json')));
const CODE = /(const VERSION = ')[^']*/, JSON_FILE = /("version": ")[^"]*/; // the first in the file
for (const [name, place] of [['src/index.js', CODE], ['src/remote.js', CODE], ['src/worker.js', CODE], ['src/global.js', CODE], // they tell each other theirs
  ['plugin.json', JSON_FILE], ['.claude-plugin/plugin.json', JSON_FILE], ['server.json', new RegExp(JSON_FILE, 'g')]]) {
  const text = readFileSync(file(name), 'utf8'), right = text.replace(place, `$1${version}`);
  if (!place.test(text)) throw new Error(`${name} has no version`);
  if (right === text) continue;
  if (process.argv[2] === 'check') throw new Error(`${name} tells another version than ${version}: run node tools/version.mjs`);
  writeFileSync(file(name), right);
}
