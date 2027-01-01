/**
 * Writes src/pro/simd.js, what src/pro/kernels.js adds to the kernels of the light edition: node tools/build_pro_kernels.mjs
 *
 * The language and the pieces are those of build_kernels.mjs. ViVút Pro reads a sentence sound by sound, so most of its
 * products have a single row. Then several panels of weights go side by side: with one, every sum would wait for the one before.
 */
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { all, assemble, bytes, get, int, locals, op, params, plus, repeat, set, times } from './build_kernels.mjs';

const load = (at, offset = 0, kind = 'load') => `(v128.${kind} offset=${offset} ${get(at)})`;
const store = (at, value, offset = 0) => `(v128.store offset=${offset} ${get(at)} ${value})`;

function kernels(relaxed) {
  const madd = (a, b, c) => (relaxed ? op('relaxed_madd', b, c, a) : op('add', a, op('mul', b, c)));
  const dot = (a, b) => `(i32x4.dot_i16x8_s ${a} ${b})`, addWhole = (a, b) => `(i32x4.add ${a} ${b})`;
  const lane = (n) => `(f32x4.extract_lane ${n} ${get('s')})`;

  /**
   * Every row of x as whole numbers up to `most` from `begin` on; what 1 is worth in each of them stands at `room`. `keep` stores
   * eight of them, which it gets as 16-bit numbers.
   */
  const shorten = (keep) => `
    ${set('begin', `(i32.add ${get('room')} (i32.and (i32.add (i32.shl ${get('rows')} (i32.const 2)) (i32.const 15)) (i32.const -16)))`)}
    ${set('to', get('begin'))} ${set('step', get('room'))} ${set('r', get('rows'))}
    ${repeat('r', `
      ${set('s', all(1e-20))} ${set('at', get('x'))} ${set('i', get('inputs'))}
      ${repeat('i', `${set('s', op('pmax', get('s'), op('pmax', op('abs', load('at')), op('abs', load('at', 16)))))} ${plus('at', 32)} ${plus('i', -8)}`)}
      ${set('peak', `(f32.max (f32.max ${lane(0)} ${lane(1)}) (f32.max ${lane(2)} ${lane(3)}))`)}
      (f32.store ${get('step')} (f32.div ${get('peak')} (f32.convert_i32_s ${get('most')})))
      ${set('s', `(f32x4.splat (f32.div (f32.convert_i32_s ${get('most')}) ${get('peak')}))`)} ${set('at', get('x'))} ${set('i', get('inputs'))}
      ${repeat('i', `
        ${keep(`(i16x8.narrow_i32x4_s ${[0, 16].map((n) => `(i32x4.trunc_sat_f32x4_s ${op('nearest', op('mul', get('s'), load('at', n)))})`).join(' ')})`)}
        ${plus('at', 32)} ${plus('to', 16)} ${plus('i', -8)}`)}
      ${plus('step', 4)} ${plus('x', get('xStep'))} ${plus('r', -1)}`)}`;

  /** `rows` rows times `panels` panels of 8 outputs, two inputs at a time: the weights are [pair of inputs][output][2]. */
  const block = (rows, panels) => {
    const sums = times(rows, (r) => times(2 * panels, (k) => set(`a${r * 2 * panels + k}`, all(0))));
    const each = (f) => times(rows, (r) => times(2 * panels, (k) => f(r, k, `a${r * 2 * panels + k}`)));
    const pointers = times(panels - 1, (k) => set(`v${k + 1}`, `(i32.add ${get(`v${k}`)} ${get('panel')})`));
    const weights = (u, k) => load(`v${k >> 1}`, 16 * u + 8 * (k % 2), 'load8x8_s');
    const step = (u) => (rows === 1
      ? `${set('t', load('p0', 4 * u, 'load32_splat'))} ${times(2 * panels, (k) => set(`a${k}`, addWhole(get(`a${k}`), dot(weights(u, k), get('t')))))}`
      : `${times(2, (k) => set(`w${k}`, weights(u, k)))}
         ${times(rows, (r) => `${set('t', load(`p${r}`, 4 * u, 'load32_splat'))} ${times(2, (k) => set(`a${2 * r + k}`, addWhole(get(`a${2 * r + k}`), dot(get('t'), get(`w${k}`)))))}`)}`);
    return `
      ${set('p0', get('at'))} ${times(rows - 1, (r) => set(`p${r + 1}`, `(i32.add ${get(`p${r}`)} ${get('size')})`))}
      ${set('v0', get('w'))} ${pointers} ${sums} ${set('i', get('inputs'))}
      ${repeat('i', `${times(4, step)} ${times(panels, (k) => plus(`v${k}`, 64))} ${times(rows, (r) => plus(`p${r}`, 16))} ${plus('i', -8)}`)}
      ${times(rows, (r) => `${set('s', load('step', 0, 'load32_splat'))}
        ${times(2 * panels, (k) => store('out', madd(load('b', 16 * k), `(f32x4.convert_i32x4_s ${get(`a${r * 2 * panels + k}`)})`, op('mul', get('s'), load('scale', 16 * k))), 16 * k))}
        ${plus('step', 4)} ${plus('out', get('yStep'))}`)}
      ${plus('at', `(i32.mul ${get('size')} ${int(rows)})`)} ${plus('r', -rows)}`;
  };
  const over = (panels, body, more = []) => repeat('outputs', `
    ${set('r', get('rows'))} ${set('at', get('begin'))} ${set('step', get('room'))} ${set('out', get('y'))}
    ${body}
    ${['y', 'b', 'scale', ...more].map((name) => plus(name, 32 * panels)).join(' ')} ${times(panels, () => plus('w', get('panel')))} ${plus('outputs', -8 * panels)}`, 8 * panels - 7);

  /**
   * The same four inputs at a time, with the weights as [four inputs][output][4]. The instruction for that takes 7 bits of an
   * input, so each is in two halves: the low ones of eight inputs, and then their high ones.
   */
  const quads = (rows, panels) => {
    const many = 2 * panels, each = (f) => times(rows, (r) => times(many, (k) => f(r, k, r * many + k)));
    const weights = (u, k) => load(`v${k >> 1}`, 32 * u + 16 * (k % 2)), dot4 = (a, b, sum) => `(i32x4.relaxed_dot_i8x16_i7x16_add_s ${a} ${b} ${sum})`;
    const step = (u) => `
      ${rows > 1 ? times(many, (k) => set(`w${k}`, weights(u, k))) : ''}
      ${times(rows, (r) => `${set('t', load(`p${r}`, 4 * u, 'load32_splat'))} ${set('s', load(`p${r}`, 8 + 4 * u, 'load32_splat'))}
        ${times(many, (k) => { // of one row, a vector of weights is only needed here
          const n = r * many + k, w = rows > 1 ? get(`w${k}`) : get('w0');
          return `${rows > 1 ? '' : set('w0', weights(u, k))} ${set(`a${n}`, dot4(w, get('t'), get(`a${n}`)))} ${set(`h${n}`, dot4(w, get('s'), get(`h${n}`)))}`;
        })}`)}`;
    return `
      ${set('p0', get('at'))} ${times(rows - 1, (r) => set(`p${r + 1}`, `(i32.add ${get(`p${r}`)} ${get('size')})`))}
      ${set('v0', get('w'))} ${times(panels - 1, (k) => set(`v${k + 1}`, `(i32.add ${get(`v${k}`)} ${get('panel')})`))}
      ${each((r, k, n) => `${set(`a${n}`, all(0))} ${set(`h${n}`, all(0))}`)} ${set('i', get('inputs'))}
      ${repeat('i', `${times(2, step)} ${times(panels, (k) => plus(`v${k}`, 64))} ${times(rows, (r) => plus(`p${r}`, 16))} ${plus('i', -8)}`)}
      ${times(rows, (r) => `${set('s', load('step', 0, 'load32_splat'))}
        ${times(many, (k) => { // the high halves count 128 times, and every input had 8192 more than it has
          const n = r * many + k, sum = `(i32x4.sub (i32x4.add ${get(`a${n}`)} (i32x4.shl ${get(`h${n}`)} (i32.const 7))) ${load('sums', 16 * k)})`;
          return store('out', madd(load('b', 16 * k), `(f32x4.convert_i32x4_s ${sum})`, op('mul', get('s'), load('scale', 16 * k))), 16 * k);
        })}
        ${plus('step', 4)} ${plus('out', get('yStep'))}`)}
      ${plus('at', `(i32.mul ${get('size')} ${int(rows)})`)} ${plus('r', -rows)}`;
  };
  const halves = (x) => `${set('t', `(i16x8.add ${x} (i32x4.const ${Array(4).fill(0x20002000).join(' ')}))`)}
    ${store('to', `(i8x16.narrow_i16x8_u (v128.and ${get('t')} (i32x4.const ${Array(4).fill(0x007f007f).join(' ')})) (i16x8.shr_u ${get('t')} (i32.const 7)))`)}`;

  /** y = b + x w for one row of floats and `panels` panels, [input][8 outputs], `wStep` apart. */
  const line = (panels) => {
    const step = (n) => `${times(n, (u) => `${set('t', load('p', 4 * u, 'load32_splat'))}
      ${times(2 * panels, (k) => set(`a${k}`, madd(get(`a${k}`), get('t'), load(`v${k >> 1}`, 32 * u + 16 * (k % 2)))))}`)}
      ${times(panels, (k) => plus(`v${k}`, 32 * n))} ${plus('p', 4 * n)} ${plus('i', -n)}`;
    return repeat('outputs', `
      ${set('p', get('x'))} ${set('v0', get('w'))} ${times(panels - 1, (k) => set(`v${k + 1}`, `(i32.add ${get(`v${k}`)} ${get('wStep')})`))}
      ${times(2 * panels, (k) => set(`a${k}`, all(0)))} ${set('i', get('inputs'))}
      ${repeat('i', step(4), 4)} ${repeat('i', step(1))}
      ${times(2 * panels, (k) => store('y', op('add', get(`a${k}`), load('b', 16 * k)), 16 * k))}
      ${plus('y', 32 * panels)} ${plus('b', 32 * panels)} ${times(panels, () => plus('w', get('wStep')))} ${plus('outputs', -8 * panels)}`, 8 * panels - 7);
  };

  const sums = (n, name = 'a') => Array.from({ length: n }, (_, k) => `${name}${k}`).join(' ');
  return `
  (func (export "small") ${params('y yStep x xStep w scale b rows inputs outputs most room')}
    ${locals('i32', 'r i v0 v1 v2 v3 p0 p1 p2 p3 at to out begin step size panel')} ${locals('f32', 'peak')} ${locals('v128', `${sums(8)} w0 w1 t s`)}
    ${bytes('y', 'yStep', 'x', 'xStep', 'scale', 'b', 'room')} ${set('size', `(i32.shl ${get('inputs')} (i32.const 1))`)} ${set('panel', `(i32.shl ${get('inputs')} (i32.const 3))`)}
    ${shorten((x) => store('to', x))}
    (block $many (br_if $many (i32.gt_s ${get('rows')} (i32.const 1))) ${over(4, block(1, 4))})
    ${over(1, `${repeat('r', block(4, 1), 4)} ${repeat('r', block(1, 1))}`)})

  ${relaxed ? `(func (export "tiny") ${params('y yStep x xStep w scale sums b rows inputs outputs room')}
    ${locals('i32', 'r i v0 v1 p0 p1 at to out begin step size panel most')} ${locals('f32', 'peak')} ${locals('v128', `${sums(4)} ${sums(4, 'h')} w0 w1 t s`)}
    ${bytes('y', 'yStep', 'x', 'xStep', 'scale', 'sums', 'b', 'room')} ${set('size', `(i32.shl ${get('inputs')} (i32.const 1))`)} ${set('panel', `(i32.shl ${get('inputs')} (i32.const 3))`)}
    ${set('most', int(8191))} ${shorten(halves)}
    (block $many (br_if $many (i32.gt_s ${get('rows')} (i32.const 1))) ${over(2, quads(1, 2), ['sums'])})
    ${over(1, `${repeat('r', quads(2, 1), 2)} ${repeat('r', quads(1, 1))}`, ['sums'])})` : ''}

  (func (export "line") ${params('y x w wStep b inputs outputs')}
    ${locals('i32', 'i p v0 v1 v2 v3')} ${locals('v128', `${sums(8)} t`)}
    ${bytes('y', 'x', 'w', 'wStep', 'b')} ${line(4)} ${line(1)})`;
}

/** What src/pro/simd.js has to contain. */
export const assembled = Object.fromEntries([['simd', false], ['relaxed', true]].map(
  ([name, relaxed]) => [name, Buffer.from(assemble(kernels(relaxed))).toString('base64')]));

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  for (const [name, code] of Object.entries(assembled)) {
    const { exports } = new WebAssembly.Instance(new WebAssembly.Module(Buffer.from(code, 'base64')), { m: { m: new WebAssembly.Memory({ initial: 1 }) } });
    console.error(`${name}: ${Buffer.from(code, 'base64').length} bytes with ${Object.keys(exports).join(', ')}`);
  }
  const { simd, relaxed } = assembled;
  writeFileSync(new URL('../src/pro/simd.js', import.meta.url), `// Written by tools/build_pro_kernels.mjs: do not edit.\nexport const SIMD = '${simd}';\nexport const RELAXED = '${relaxed}';\n`);
}
