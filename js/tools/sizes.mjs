/** Writes src/sizes.js: the bytes of all data files, for the progress of `ViVut.load`. */
import { readdirSync, statSync, writeFileSync } from 'node:fs';

const src = new URL('../src/', import.meta.url);
const sizes = Object.fromEntries(readdirSync(src).filter((f) => f.endsWith('.bin')).sort().map((f) => [f, statSync(new URL(f, src)).size]));
writeFileSync(new URL('sizes.js', src), `// Written by tools/sizes.mjs: do not edit.\nexport const SIZES = ${JSON.stringify(sizes, null, 2)};\n`);
