/**
 * How ViVút does on a phone: node bench/phone.mjs [port]
 *
 * Open the address that it prints on a phone in the same network. The page (phone.html) loads the package from here, measures it
 * and shows the result, which is also printed here. Nothing leaves this computer and the phone. The size of the download is that
 * of a usual server: text is compressed, the data files are sent as they are. Browsers take Brotli only through https and from
 * their own computer, so a phone gets gzip here, which is a little larger.
 */
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { networkInterfaces } from 'node:os';
import { extname, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { brotliCompressSync, gzipSync } from 'node:zlib';

const ROOT = fileURLToPath(new URL('..', import.meta.url)), TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.bin': 'application/octet-stream' };
const packed = new Map(); // path -> what is sent, by its encoding

function read(path, accepted = '') {
  if (!packed.has(path)) {
    const raw = readFileSync(ROOT + path), isText = extname(path) !== '.bin';
    packed.set(path, { raw, ...(isText && { br: brotliCompressSync(raw), gzip: gzipSync(raw, { level: 9 }) }) });
  }
  const found = packed.get(path), encoding = ['br', 'gzip'].find((name) => found[name] && new RegExp(`\\b${name}\\b`).test(accepted));
  return { bytes: found[encoding ?? 'raw'], encoding };
}

/** A slow network: so many kilobits per second, and a tenth of a second for every trip. */
async function drip(response, bytes, speed) {
  const size = Math.ceil((speed * 125) / 20), start = performance.now();
  await new Promise((resolve) => setTimeout(resolve, 100));
  for (let at = 0, n = 1; at < bytes.length && !response.destroyed; at += size, n++) {
    response.write(bytes.subarray(at, at + size));
    await new Promise((resolve) => setTimeout(resolve, Math.max(100 + n * 50 - (performance.now() - start), 0)));
  }
  response.end();
}

/** Also for the test, which wants no address in the network. */
export async function start(port = 0, host = '127.0.0.1', tell = console.log) {
  for (const name of readdirSync(`${ROOT}src`, { recursive: true })) if (name.endsWith('.js')) read(`src/${name.replaceAll('\\', '/')}`); // so that nobody waits for that
  const server = createServer(async (request, response) => {
    if (request.method === 'POST' && request.url === '/report') {
      const chunks = [];
      for await (const chunk of request) chunks.push(chunk);
      tell(Buffer.concat(chunks).toString().slice(0, 5000));
      response.writeHead(204).end();
      return;
    }
    const [, speed, rest] = /^(?:\/slow\/(\d+))?(\/[^?]*)/.exec(request.url) ?? [], path = normalize(rest === '/' ? '/bench/phone.html' : rest ?? '').replaceAll('\\', '/').slice(1);
    if (!/^(src\/|bench\/phone\.html$)/.test(path) || !existsSync(ROOT + path) || !extname(path)) {
      response.writeHead(404).end();
      return;
    }
    const { bytes, encoding } = read(path, request.headers['accept-encoding']);
    response.writeHead(200, { 'content-type': TYPES[extname(path)] ?? 'application/octet-stream', 'content-length': bytes.length, 'cache-control': 'no-store',
      ...(encoding && { 'content-encoding': encoding }) });
    if (speed) await drip(response, bytes, Number(speed));
    else response.end(bytes);
  });
  await new Promise((resolve, reject) => server.once('error', reject).listen(port, host, resolve));
  return server;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  if (!existsSync(`${ROOT}src/pro/model.bin`)) throw new Error('src/pro/model.bin is not here. tools/build_pro_model.py makes it.');
  const { port } = (await start(Number(process.argv[2] ?? 8790), '0.0.0.0')).address();
  const own = Object.values(networkInterfaces()).flat().filter(({ family, internal }) => family === 'IPv4' && !internal);
  console.log(`Open one of these on the phone, which has to be in the same network:\n${own.map(({ address }) => `  http://${address}:${port}/`).join('\n')}\nCtrl+C ends it.\n`);
}
