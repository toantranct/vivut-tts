/**
 * Shows dist/site/ at http://127.0.0.1:8050 the way Cloudflare Pages does: with the headers of _headers,
 * compressed, folders with their index.html, and 404.html for what does not exist. node serve.mjs [port] [address]
 * With an address of this computer in the network, such as 192.168.1.20, phones there can open it, too.
 */
import { existsSync, readFileSync, statSync } from 'node:fs';
import { createServer } from 'node:http';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { brotliCompressSync, constants } from 'node:zlib';

const DIST = join(fileURLToPath(import.meta.url), '../dist/site'), port = Number(process.argv[2] ?? 8050), host = process.argv[3] ?? '127.0.0.1';
const TYPES = {
  '.html': 'text/html; charset=utf-8', '.css': 'text/css; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.json': 'application/json',
  '.webmanifest': 'application/manifest+json', '.svg': 'image/svg+xml', '.png': 'image/png', '.woff2': 'font/woff2', '.txt': 'text/plain; charset=utf-8',
  '.xml': 'application/xml', '.wasm': 'application/wasm', '.md': 'text/markdown; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
};

/** The rules of _headers: [{ pattern, headers }]. */
function rules() {
  const out = [];
  for (const line of readFileSync(join(DIST, '_headers'), 'utf8').split('\n')) {
    if (/^\S/.test(line)) out.push({ pattern: new RegExp(`^${line.trim().replace(/[.+?^${}()|[\]\\]/g, '\\$&').replaceAll('*', '.*')}$`), headers: [] });
    else if (line.includes(':')) out.at(-1).headers.push([line.slice(0, line.indexOf(':')).trim(), line.slice(line.indexOf(':') + 1).trim()]);
  }
  return out;
}

const packed = new Map(); // what was compressed before, by its content
function pack(bytes) {
  const key = bytes.toString('latin1');
  if (!packed.has(key)) packed.set(key, brotliCompressSync(bytes, { params: { [constants.BROTLI_PARAM_QUALITY]: 5 } }));
  return packed.get(key);
}

createServer((request, answer) => {
  const { pathname } = new URL(request.url, 'http://localhost');
  let file = join(DIST, normalize(decodeURIComponent(pathname))), status = 200;
  if (!file.startsWith(DIST)) file = DIST;
  if (existsSync(file) && statSync(file).isDirectory()) {
    if (!pathname.endsWith('/')) return answer.writeHead(308, { Location: `${pathname}/` }).end();
    file = join(file, 'index.html');
  }
  if (!existsSync(file) && existsSync(`${file}.html`)) file += '.html';
  if (!existsSync(file) || /_headers$/.test(file)) [file, status] = [join(DIST, '404.html'), 404];
  let body = readFileSync(file);
  answer.setHeader('Content-Type', TYPES[extname(file)] ?? 'application/octet-stream');
  if (/\bbr\b/.test(request.headers['accept-encoding'] ?? '') && /\.(html|css|js|json|svg|txt|md|xml|webmanifest)$/.test(file)) {
    body = pack(body);
    answer.setHeader('Content-Encoding', 'br');
  }
  answer.setHeader('Content-Length', body.length);
  answer.setHeader('Cache-Control', 'public, max-age=0, must-revalidate');
  for (const { pattern, headers } of rules()) if (pattern.test(pathname)) for (const [name, value] of headers) answer.setHeader(name, name === 'Content-Security-Policy' ? value.replace('; upgrade-insecure-requests', '') : value);
  answer.writeHead(status);
  answer.end(request.method === 'HEAD' ? undefined : body);
}).listen(port, host, () => console.log(`http://${host}:${port}`));
