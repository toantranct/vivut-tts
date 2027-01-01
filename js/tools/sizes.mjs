/**
 * Writes src/sizes.js: the bytes of all data files, for the progress of `ViVut.load`. And src/pro/sizes.js: the same for ViVút
 * Pro, and where those of its files are that are not in the package.
 */
import { createHash } from 'node:crypto';
import { existsSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';

const src = new URL('../src/', import.meta.url), at = (name) => new URL(name, src), list = (folder) => readdirSync(at(folder)).filter((f) => f.endsWith('.bin')).sort();
const sizes = Object.fromEntries(list('.').map((f) => [f, statSync(at(f)).size])), first = '// Written by tools/sizes.mjs: do not edit.\n';
writeFileSync(at('sizes.js'), `${first}export const SIZES = ${JSON.stringify(sizes, null, 2)};\n`);

if (existsSync(at('pro/model.bin'))) { // the package by itself does not have it, and needs no other numbers
  const ADDRESS = `${JSON.parse(readFileSync(new URL('../../src/vivut/pro.json', import.meta.url), 'utf8')).address}js/`; // as for Python
  const files = Object.fromEntries(list('pro/').filter((f) => f !== 'text.bin').map((f) => {
    const bytes = readFileSync(at(`pro/${f}`));
    return [f, { bytes: bytes.length, sha256: createHash('sha256').update(bytes).digest('hex') }];
  }));
  writeFileSync(at('pro/sizes.js'), `${first}export const ADDRESS = '${ADDRESS}';\nexport const FILES = ${JSON.stringify(files, null, 2)};\nexport const TEXT = { bytes: ${statSync(at('pro/text.bin')).size} };\n`);
}
