/** What goes into vivut.mcpb for Claude Desktop runs on its own, from any folder. Packing it needs the network: npm run bundle. */
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import { pathToFileURL } from 'node:url';
import { TOOLS } from '../node/tools.js';
import { ViVut } from '../src/index.js';
import { manifest, stage } from '../tools/bundle.mjs';
import { Client, loudspeaker, newFolder } from './programs.js';

const folder = newFolder(), bundle = join(folder, 'Claude Extensions', 'vivut');
await stage(bundle);

test('the manifest names what is there', () => {
  assert.deepEqual(JSON.parse(readFileSync(join(bundle, 'manifest.json'), 'utf8')), manifest);
  assert.equal(manifest.version, JSON.parse(readFileSync(join(bundle, 'package.json'), 'utf8')).version);
  for (const file of [manifest.icon, manifest.server.entry_point, 'LICENSE', 'NOTICE']) assert.ok(existsSync(join(bundle, file)), file);
  assert.deepEqual(manifest.server.mcp_config, { command: 'node', args: [`\${__dirname}/${manifest.server.entry_point}`] });
  assert.ok(manifest.description.length < 200);
});

test('the server in it', async () => {
  const player = loudspeaker(folder), entry = join(bundle, manifest.server.entry_point);
  for (const [i, args] of [[entry], ['-e', `process.stdin.setEncoding('utf8'); import(${JSON.stringify(pathToFileURL(entry).href)})`]].entries()) { // the second one gets text, not bytes
    const client = new Client({ ...player, args }), { result } = await client.request('tools/list'), path = join(folder, `${i}.wav`), text = 'Xin chào từ Claude Desktop, nghiêng ngả.';
    assert.deepEqual(result.tools.map(({ name, description }) => ({ name, description })), manifest.tools);
    assert.equal(result.tools.length, TOOLS.length);
    assert.equal((await client.call('speak', { text, wait: true })).given.status, 'heard');
    assert.ok(!(await client.call('save_speech', { text, path })).isError);
    assert.ok(readFileSync(path).equals((await (await ViVut.load()).speak(text)).toWav('bytes')));
    assert.deepEqual([await client.close(), client.errors], [{ code: 0, signal: null }, '']);
  }
});
