/**
 * The pages of this folder, and a language model that is only made up: node browser/server.mjs
 * In a site of your own a bundler such as Vite takes the place of this server.
 */
import { createReadStream, existsSync } from 'node:fs';
import { createServer } from 'node:http';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';

const PORT = Number(process.env.PORT ?? 8080);
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.bin': 'application/octet-stream' };
const here = fileURLToPath(new URL('.', import.meta.url)), vivut = fileURLToPath(new URL('.', import.meta.resolve('vivut')));

/** Put a real one here: it is enough to pass on the text as it comes, see openai.mjs and the others. */
async function* answer(question) {
  const text = `Bạn vừa hỏi: ${question} Mình chỉ là một mô hình giả để làm ví dụ, nên lúc nào cũng trả lời như vậy. ` +
    'Nhưng bạn thấy đấy, giọng đọc bắt đầu ngay khi mình còn đang viết, và không phải chờ đến hết câu.';
  for (const piece of text.match(/.{1,6}/gsu)) {
    await new Promise((resolve) => setTimeout(resolve, 40));
    yield piece;
  }
}

const server = createServer(async (request, response) => {
  const path = decodeURIComponent(new URL(request.url, 'http://localhost').pathname);
  if (path === '/chat' && request.method === 'POST') {
    let question = '';
    for await (const piece of request.setEncoding('utf8')) question += piece;
    response.writeHead(200, { 'content-type': 'text/plain; charset=utf-8' });
    for await (const piece of answer(question.slice(0, 300))) {
      if (response.destroyed) return; // the voice was stopped, so nobody wants the rest
      response.write(piece);
    }
    response.end();
    return;
  }
  const [folder, name] = path.startsWith('/vivut/') ? [vivut, path.slice(7)] : [here, path === '/' ? 'index.html' : path.slice(1)];
  const file = join(folder, normalize(name));
  if (!file.startsWith(folder) || !TYPES[extname(file)] || !existsSync(file)) {
    response.writeHead(404).end();
    return;
  }
  response.writeHead(200, { 'content-type': TYPES[extname(file)] });
  createReadStream(file).pipe(response);
});
server.listen(PORT, '127.0.0.1', () => {
  const url = `http://localhost:${server.address().port}`;
  console.log(`${url}  and  ${url}/chat.html`);
});
