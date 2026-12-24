/** Code in HTML with three kinds of marks: comments, strings and keywords. Enough for short examples. */
export const escape = (text) => text.replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[c]);

const STRING = `"(?:[^"\\\\\\n]|\\\\.)*"|'(?:[^'\\\\\\n]|\\\\.)*'`;
const WORDS = {
  python: ['#.*', `(?:\\b[fbr])?(?:"""[^]*?"""|${STRING})`, 'and|as|async|await|break|class|def|elif|else|except|finally|for|from|if|import|in|is|lambda|None|not|or|pass|raise|return|True|False|try|while|with|yield'],
  js: ['//.*|/\\*[^]*?\\*/', `\`(?:[^\`\\\\]|\\\\.)*\`|${STRING}`, 'as|async|await|break|catch|class|const|default|else|export|extends|false|finally|for|from|function|if|import|in|let|new|null|of|return|static|this|throw|true|try|typeof|undefined|while|yield'],
  sh: ['(?<=^|\\s)#.*', STRING, '(?<![/@-])(?:curl|docker|export|npm|npx|pip|vivut|python|systemctl|sudo|claude|codex|gemini)(?![/@-])'],
  powershell: ['(?<=^|\\s)#.*', STRING.replaceAll('\\n', ''), 'Invoke-RestMethod|Get-Content|pip|vivut'],
  html: ['<!--[^]*?-->', STRING, 'script|audio|button|type|module|src|import|from|const|await|new'],
  json: ['(?!)', STRING, 'true|false|null'],
  yaml: ['#.*', STRING, 'true|false'],
};
const NAMES = { py: 'python', javascript: 'js', ts: 'js', bash: 'sh', shell: 'sh' };

export function highlight(code, language = '') {
  const [comment, string, words] = WORDS[NAMES[language] ?? language] ?? [];
  if (!comment) return escape(code);
  const pattern = new RegExp(`(${string})|(${comment})|\\b(${words})\\b`, 'gm');
  let out = '', at = 0;
  for (const found of code.matchAll(pattern)) {
    const [all, s, c] = found;
    out += `${escape(code.slice(at, found.index))}<span class="${s ? 's' : c ? 'c' : 'k'}">${escape(all)}</span>`;
    at = found.index + all.length;
  }
  return out + escape(code.slice(at));
}

/**
 * Every line of such a code in a box of its own, for places where long lines are broken: they go on a little to
 * the right of where they began, so that the indentation can still be seen. The text stays the same.
 */
export function lines(html) {
  let open = ''; // a string or comment that goes on in the next line
  return html.split('\n').map((line) => {
    const start = open, indent = /^ */.exec(line)[0].length;
    for (const tag of line.match(/<\/?span[^>]*>/g) ?? []) open = tag === '</span>' ? '' : tag;
    return `<span class="line${indent ? ` in${indent}` : ''}">${start}${line}${open && '</span>'}`;
  }).join('\n</span>') + '</span>';
}
