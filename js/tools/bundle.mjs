/**
 * Makes vivut.mcpb, which Claude Desktop installs with a double click: node tools/bundle.mjs [FOLDER]
 *
 * It is a zip file with the server, the voices and a manifest. Claude Desktop brings its own Node, so that people need
 * nothing else. The file belongs to a release and is never kept in git. FOLDER is ../dist if nothing is said.
 * https://github.com/modelcontextprotocol/mcpb/blob/main/MANIFEST.md
 */
import { spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { cp } from 'node:fs/promises'; // on Windows, cpSync of Node 22 loses folders whose path has other letters than English
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { TOOLS } from '../node/tools.js';

const PACKER = '@anthropic-ai/mcpb@2.1.2'; // checks the manifest, too
const home = fileURLToPath(new URL('..', import.meta.url)), { name, version, license, homepage, repository, bugs, author } = JSON.parse(readFileSync(join(home, 'package.json'), 'utf8'));

export const manifest = {
  manifest_version: '0.3',
  name,
  display_name: 'ViVút',
  version,
  description: 'Đọc tiếng Việt thành tiếng và tạo tệp âm thanh ngay trên máy của bạn. Vietnamese text to speech on your own computer.',
  long_description: 'Claude đọc văn bản tiếng Việt ra loa và ghi tệp WAV với bốn giọng miền Bắc và miền Nam. Không cần khoá API, không gửi văn bản ra khỏi máy.\n\n'
    + 'Claude reads Vietnamese text aloud and writes WAV files with four voices from the North and the South. No API key, and no text leaves the computer.',
  author: { name: author, url: homepage },
  repository: { type: 'git', url: repository.url.replace(/^git\+/, '') },
  homepage,
  documentation: `${homepage}/docs/ai/`,
  support: bugs,
  icon: 'icon.png',
  server: { type: 'node', entry_point: 'index.js', mcp_config: { command: 'node', args: ['${__dirname}/index.js'] } },
  tools: TOOLS.map((tool) => ({ name: tool.name, description: tool.description })),
  keywords: ['vietnamese', 'tiếng việt', 'text-to-speech', 'tts', 'giọng đọc'],
  license,
  compatibility: { platforms: ['darwin', 'win32', 'linux'], runtimes: { node: '>=20.0.0' } },
};

/** Put everything that belongs into the bundle into a folder. */
export async function stage(folder) {
  mkdirSync(folder, { recursive: true });
  // Without ViVút Pro: the server has no way to ask for it.
  for (const part of ['node', 'src', 'LICENSE', 'NOTICE']) await cp(join(home, part), join(folder, part), { recursive: true, filter: (path) => !/src[\\/]pro$/.test(path) });
  await cp(join(home, 'assets/icon.png'), join(folder, 'icon.png'));
  writeFileSync(join(folder, 'package.json'), `${JSON.stringify({ name, version, license, type: 'module' }, null, 2)}\n`);
  writeFileSync(join(folder, 'index.js'), "import { serve } from './node/mcp.js';\n\nserve();\n");
  writeFileSync(join(folder, 'manifest.json'), `${JSON.stringify(manifest, null, 2)}\n`);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const out = resolve(process.argv[2] ?? join(home, '../dist')), file = join(out, 'vivut.mcpb'), folder = mkdtempSync(join(tmpdir(), 'vivut-bundle-'));
  try {
    await stage(folder);
    mkdirSync(out, { recursive: true });
    const { status } = spawnSync(`npx -y ${PACKER} pack "${folder}" "${file}"`, { shell: true, stdio: ['ignore', 'ignore', 'inherit'] });
    if (status) throw new Error(`${PACKER} ended with ${status}`);
    console.log(`${file}: ViVút ${version}, ${(statSync(file).size / 1e6).toFixed(1)} MB`);
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
}
