/**
 * Writes simd.js, the kernels of kernels.js in WebAssembly with 128-bit vectors:
 *
 *     node tools/build_kernels.mjs
 *
 * The kernels below are ordinary WebAssembly text, put together from pieces. `assemble` knows the part
 * of that language that they need, so nothing has to be installed. There are two builds: "relaxed"
 * multiplies and adds in one instruction, where the browser can do that (relaxed SIMD).
 */
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

// The assembler

const TYPES = { i32: 0x7f, f32: 0x7d, v128: 0x7b };
const PLAIN = {
  'i32.eqz': 0x45, 'i32.lt_s': 0x48, 'i32.gt_s': 0x4a, 'i32.le_s': 0x4c, 'i32.ge_s': 0x4e,
  'i32.add': 0x6a, 'i32.sub': 0x6b, 'i32.mul': 0x6c, 'i32.and': 0x71, 'i32.shl': 0x74,
  'f32.sqrt': 0x91, 'f32.add': 0x92, 'f32.sub': 0x93, 'f32.mul': 0x94, 'f32.div': 0x95, 'f32.convert_i32_s': 0xb2,
};
const VECTOR = {
  'i32x4.splat': 0x11, 'f32x4.splat': 0x13, 'i32x4.lt_s': 0x39, 'i32x4.ge_s': 0x3f, 'f32x4.gt': 0x44,
  'v128.and': 0x4e, 'v128.bitselect': 0x52, 'f32x4.nearest': 0x6a, 'i32x4.shl': 0xab, 'i32x4.add': 0xae,
  'f32x4.neg': 0xe1, 'f32x4.add': 0xe4, 'f32x4.sub': 0xe5, 'f32x4.mul': 0xe6, 'f32x4.div': 0xe7, 'f32x4.pmin': 0xea,
  'f32x4.pmax': 0xeb, 'i32x4.trunc_sat_f32x4_s': 0xf8, 'f32x4.relaxed_madd': 0x105,
};
const MEMORY = { 'v128.load': 0x00, 'v128.load32_splat': 0x09, 'v128.store': 0x0b };

function parse(text) {
  const tokens = text.replace(/;;.*/g, '').match(/[()]|"[^"]*"|[^\s()"]+/g), stack = [[]];
  for (const token of tokens) {
    if (token === '(') stack.push([]);
    else if (token === ')') stack.at(-2).push(stack.pop());
    else stack.at(-1).push(token);
  }
  return stack[0];
}

/** Whole numbers in 7-bit pieces, without and with a sign. */
function unsigned(n) {
  return n < 128 ? [n] : [(n & 127) | 128, ...unsigned(n >>> 7)];
}
function signed(n) {
  return n >= -64 && n < 64 ? [n & 127] : [(n & 127) | 128, ...signed(n >> 7)];
}
const float = (x) => [...new Uint8Array(new Float32Array([Number(x)]).buffer)];
const vector = (items) => [...unsigned(items.length), ...items.flat()];
const section = (id, items) => { const body = vector(items); return [id, ...unsigned(body.length), ...body]; };

function assembleFunction([, ...parts]) {
  const names = [], params = [], locals = [], code = [];
  let name = '';
  const labels = [];
  const emit = (part) => {
    const [op, ...args] = part;
    if (op === 'block' || op === 'loop') {
      labels.push(args[0]);
      code.push(op === 'loop' ? 0x03 : 0x02, 0x40);
      args.slice(1).forEach(emit);
      labels.pop();
      code.push(0x0b);
    } else if (op === 'br' || op === 'br_if') {
      if (args[1]) emit(args[1]);
      code.push(op === 'br' ? 0x0c : 0x0d, ...unsigned(labels.length - 1 - labels.lastIndexOf(args[0])));
    } else if (op.startsWith('local.')) {
      if (args[1]) emit(args[1]);
      const place = names.indexOf(args[0]);
      if (place < 0) throw new Error(`no local ${args[0]} in ${name}`);
      code.push({ get: 0x20, set: 0x21, tee: 0x22 }[op.slice(6)], ...unsigned(place));
    } else if (op === 'i32.const') code.push(0x41, ...signed(Number(args[0])));
    else if (op === 'f32.const') code.push(0x43, ...float(args[0]));
    else if (op === 'f32x4.const') code.push(0xfd, 0x0c, ...args.flatMap(float));
    else if (op === 'i32x4.const') code.push(0xfd, 0x0c, ...new Uint8Array(Int32Array.from(args, Number).buffer));
    else if (op === 'f32x4.extract_lane') {
      emit(args[1]);
      code.push(0xfd, 0x1f, Number(args[0]));
    } else if (op in MEMORY) {
      const offset = typeof args[0] === 'string' ? Number(args.shift().split('=')[1]) : 0;
      args.forEach(emit);
      code.push(0xfd, MEMORY[op], op === 'v128.load32_splat' ? 2 : 4, ...unsigned(offset));
    } else {
      args.forEach(emit);
      if (op in PLAIN) code.push(PLAIN[op]);
      else if (op in VECTOR) code.push(0xfd, ...unsigned(VECTOR[op]));
      else throw new Error(`unknown instruction ${op} in ${name}`);
    }
  };
  for (const part of parts) {
    if (part[0] === 'export') name = part[1].slice(1, -1);
    else if (part[0] === 'param' || part[0] === 'local') {
      const type = TYPES[part.at(-1)];
      for (const n of part.slice(1, -1)) {
        names.push(n);
        (part[0] === 'param' ? params : locals).push(type);
      }
    } else emit(part);
  }
  const body = [...vector(locals.map((type) => [1, type])), ...code, 0x0b];
  return { name, type: [0x60, ...vector(params), 0], body: [...unsigned(body.length), ...body] };
}

/** The bytes of a module with these functions, which work on the memory that it gets as "m" "m". */
export function assemble(text) {
  const functions = parse(text).map(assembleFunction);
  const word = (s) => vector([...new TextEncoder().encode(s)]);
  return Uint8Array.from([
    0x00, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
    ...section(1, functions.map((f) => f.type)),
    ...section(2, [[...word('m'), ...word('m'), 0x02, 0x00, 1]]),
    ...section(3, functions.map((_, i) => unsigned(i))),
    ...section(7, functions.map((f, i) => [...word(f.name), 0x00, ...unsigned(i)])),
    ...section(10, functions.map((f) => f.body)),
  ]);
}

// The kernels. Places and steps come in floats and are counted in bytes inside.

const get = (name) => `(local.get $${name})`;
const set = (name, value) => `(local.set $${name} ${value})`;
const int = (n) => `(i32.const ${n})`;
const plus = (name, by) => set(name, `(i32.add ${get(name)} ${typeof by === 'number' ? int(by) : by})`);
const all = (x) => `(f32x4.const ${x} ${x} ${x} ${x})`;
const op = (name, ...args) => `(f32x4.${name} ${args.join(' ')})`;
const bytes = (...names) => names.map((n) => set(n, `(i32.shl ${get(n)} (i32.const 2))`)).join('\n');
const times = (n, f) => Array.from({ length: n }, (_, i) => f(i)).join('\n');
const params = (names) => names.split(' ').map((n) => `(param $${n} i32)`).join(' ');
const locals = (type, names) => `(local ${names.split(' ').map((n) => `$${n}`).join(' ')} ${type})`;
let label = 0;

/** Repeats the body while `name` is above 0; the body has to count it down. */
function repeat(name, body, least = 1) {
  const id = label++;
  return `(block $end${id} (loop $again${id} (br_if $end${id} (i32.lt_s ${get(name)} ${int(least)})) ${body} (br $again${id})))`;
}

function kernels(relaxed) {
  /** a + b * c */
  const madd = (a, b, c) => (relaxed ? op('relaxed_madd', b, c, a) : op('add', a, op('mul', b, c)));
  const sum = (v) => `(f32.add (f32.add (f32x4.extract_lane 0 ${get(v)}) (f32x4.extract_lane 1 ${get(v)}))
    (f32.add (f32x4.extract_lane 2 ${get(v)}) (f32x4.extract_lane 3 ${get(v)})))`;

  /**
   * e^e into e, by powers of 2 and a polynomial (Cephes). Below -50 it is 0 and above 50 it stays the
   * same: that changes nothing here, and tiny numbers would make some processors slow.
   */
  const exp = `
    ${set('keep', op('gt', get('e'), all(-50)))}
    ${set('e', op('pmax', all(-50), op('pmin', all(50), get('e'))))}
    ${set('p', op('nearest', op('mul', get('e'), all(1.44269504088896341))))}
    ${set('e', op('sub', op('sub', get('e'), op('mul', get('p'), all(0.693359375))), op('mul', get('p'), all(-2.1219444e-4))))}
    ${set('q', madd(all(1.3981999507e-3), get('e'), all(1.98756915e-4)))}
    ${[8.3334519073e-3, 4.1665795894e-2, 1.6666665459e-1, 5.0000001201e-1, 1, 1].map((c) => set('q', madd(all(c), get('q'), get('e')))).join('\n')}
    ${set('e', `(v128.and ${get('keep')} ${op('mul', get('q'),
      `(i32x4.shl (i32x4.add (i32x4.trunc_sat_f32x4_s ${get('p')}) (i32x4.const 127 127 127 127)) (i32.const 23))`)})`)}`;

  /** The 8 outputs of a panel for `rows` rows. */
  const block = (rows) => {
    const step = (n) => times(n, (u) => `
      ${set('w0', `(v128.load offset=${32 * u} ${get('v')})`)} ${set('w1', `(v128.load offset=${32 * u + 16} ${get('v')})`)}
      ${times(rows, (r) => `${set('t', `(v128.load32_splat offset=${4 * u} ${get(`p${r}`)})`)}
        ${set(`a${r}`, madd(get(`a${r}`), get('t'), get('w0')))} ${set(`c${r}`, madd(get(`c${r}`), get('t'), get('w1')))}`)}`)
      + `${plus('v', 32 * n)} ${times(rows, (r) => plus(`p${r}`, 4 * n))} ${plus('i', -n)}`;
    return `
      ${set('p0', get('xAt'))}
      ${times(rows - 1, (r) => set(`p${r + 1}`, `(i32.add ${get(`p${r}`)} ${get('xStep')})`))}
      ${times(rows, (r) => `${set(`a${r}`, all(0))} ${set(`c${r}`, all(0))}`)}
      ${set('v', get('w'))} ${set('i', get('inputs'))}
      ${repeat('i', step(4), 4)} ${repeat('i', step(1))}
      ${times(rows, (r) => `
        (v128.store ${get('yAt')} ${op('add', get(`a${r}`), `(v128.load ${get('bAt')})`)})
        (v128.store offset=16 ${get('yAt')} ${op('add', get(`c${r}`), `(v128.load offset=16 ${get('bAt')})`)})
        ${plus('yAt', get('yStep'))} ${plus('bAt', get('bStep'))}`)}
      ${plus('xAt', `(i32.mul ${get('xStep')} ${int(rows)})`)} ${plus('r', -rows)}`;
  };

  return `
  (func (export "dense") ${params('y yStep x xStep w wStep b bStep rows inputs outputs')}
    ${locals('i32', 'r i v p0 p1 p2 p3 xAt yAt bAt')} ${locals('v128', 'a0 a1 a2 a3 c0 c1 c2 c3 w0 w1 t')}
    ${bytes('y', 'yStep', 'x', 'xStep', 'w', 'wStep', 'b', 'bStep')}
    ${repeat('outputs', `
      ${set('r', get('rows'))} ${set('xAt', get('x'))} ${set('yAt', get('y'))} ${set('bAt', get('b'))}
      ${repeat('r', block(4), 4)} ${repeat('r', block(1))}
      ${plus('y', 32)} ${plus('b', 32)} ${plus('w', get('wStep'))} ${plus('outputs', -8)}`)})

  (func (export "norm") ${params('y yStep x xStep more scale shift rows n')}
    ${locals('i32', 'i size')} ${locals('v128', 't s by')}
    ${set('size', `(i32.shl ${get('n')} (i32.const 2))`)} ${bytes('y', 'yStep', 'x', 'xStep', 'more', 'scale', 'shift')}
    ${(() => {
      const at = (name) => `(i32.add ${get(name)} ${get('i')})`, load = (name) => `(v128.load ${at(name)})`;
      const over = (body) => `${set('i', int(0))} (loop $l${label} ${body} ${plus('i', 16)} (br_if $l${label++} (i32.lt_s ${get('i')} ${get('size')})))`;
      const n = `(f32.convert_i32_s ${get('n')})`;
      return repeat('rows', `
        ${set('s', all(0))}
        ${over(`${set('t', op('add', load('x'), load('more')))} (v128.store ${at('y')} ${get('t')}) ${set('s', op('add', get('s'), get('t')))}`)}
        ${set('by', `(f32x4.splat (f32.div ${sum('s')} ${n}))`)} ${set('s', all(0))}
        ${over(`${set('t', op('sub', load('y'), get('by')))} (v128.store ${at('y')} ${get('t')}) ${set('s', madd(get('s'), get('t'), get('t')))}`)}
        ${set('by', `(f32x4.splat (f32.div (f32.const 1) (f32.sqrt (f32.add (f32.div ${sum('s')} ${n}) (f32.const 1e-5)))))`)}
        ${over(`(v128.store ${at('y')} ${madd(load('shift'), op('mul', load('y'), get('by')), load('scale'))})`)}
        ${plus('x', get('xStep'))} ${plus('y', get('yStep'))} ${plus('rows', -1)}`);
    })()})

  (func (export "add") ${params('y yStep x xStep rows n')} ${locals('i32', 'i a c')}
    ${bytes('y', 'yStep', 'x', 'xStep')}
    ${repeat('rows', `
      ${set('i', get('n'))} ${set('a', get('y'))} ${set('c', get('x'))}
      ${repeat('i', `(v128.store ${get('a')} ${op('add', `(v128.load ${get('a')})`, `(v128.load ${get('c')})`)}) ${plus('a', 16)} ${plus('c', 16)} ${plus('i', -4)}`)}
      ${plus('x', get('xStep'))} ${plus('y', get('yStep'))} ${plus('rows', -1)}`)})

  (func (export "silu") ${params('x xStep other rows n')} ${locals('i32', 'i a')} ${locals('v128', 'e p q keep t')}
    ${bytes('x', 'xStep', 'other')}
    ${repeat('rows', `
      ${set('i', get('n'))} ${set('a', get('x'))}
      ${repeat('i', `
        ${set('t', `(v128.load ${get('a')})`)} ${set('e', op('neg', get('t')))} ${exp}
        ${set('t', op('div', get('t'), op('add', all(1), get('e'))))}
        (block $alone (br_if $alone (i32.eqz ${get('other')})) ${set('t', op('mul', get('t'), `(v128.load (i32.add ${get('a')} ${get('other')}))`))})
        (v128.store ${get('a')} ${get('t')}) ${plus('a', 16)} ${plus('i', -4)}`)}
      ${plus('x', get('xStep'))} ${plus('rows', -1)}`)})

  (func (export "softmax") ${params('s first last n t few scale')} ${locals('i32', 'i at')}
    ${locals('v128', 'e p q keep most total by place from to')}
    ${bytes('s', 't')} ${(() => {
      // Both parts have room for a multiple of 4, but only some of it counts.
      const part = (start, n, first, last, body) => `
        ${set('at', get(start))} ${set('i', get(n))} ${set('place', '(i32x4.const 0 1 2 3)')}
        ${set('from', `(i32x4.splat ${first})`)} ${set('to', `(i32x4.splat ${last})`)}
        ${repeat('i', `${body} ${plus('at', 16)} ${plus('i', -4)} ${set('place', `(i32x4.add ${get('place')} (i32x4.const 4 4 4 4))`)}`)}`;
      const both = (body) => part('t', 'few', int(0), get('few'), body) + part('s', 'n', get('first'), get('last'), body);
      const counts = `(v128.and (i32x4.ge_s ${get('place')} ${get('from')}) (i32x4.lt_s ${get('place')} ${get('to')}))`;
      const load = `(v128.load ${get('at')})`, lowest = all(-1e30);
      return `
        ${set('most', lowest)} ${set('total', all(0))} ${set('by', `(f32x4.splat ${'(f32.div (f32.const 1) (f32.sqrt (f32.convert_i32_s (local.get $scale))))'})`)}
        ${both(set('most', op('pmax', get('most'), `(v128.bitselect ${load} ${lowest} ${counts})`)))}
        ${set('most', op('pmax', get('most'), `(f32x4.splat (f32x4.extract_lane 1 ${get('most')}))`))}
        ${set('most', op('pmax', op('pmax', get('most'), `(f32x4.splat (f32x4.extract_lane 2 ${get('most')}))`), `(f32x4.splat (f32x4.extract_lane 3 ${get('most')}))`))}
        ${set('most', `(f32x4.splat (f32x4.extract_lane 0 ${get('most')}))`)}
        ${both(`${set('e', op('mul', op('sub', `(v128.bitselect ${load} ${lowest} ${counts})`, get('most')), get('by')))} ${exp}
          (v128.store ${get('at')} ${get('e')}) ${set('total', op('add', get('total'), get('e')))}`)}
        ${set('by', `(f32x4.splat (f32.div (f32.const 1) ${sum('total')}))`)}
        ${both(`(v128.store ${get('at')} ${op('mul', load, get('by'))})`)}`;
    })()})

  (func (export "conv") ${params('y yStep x xStep far w wStep b rows n')} ${locals('i32', 'i at v')} ${locals('v128', 'a')}
    ${bytes('y', 'yStep', 'x', 'xStep', 'far', 'w', 'wStep', 'b')} ${set('n', `(i32.shl ${get('n')} (i32.const 2))`)}
    ${repeat('rows', `
      ${set('i', int(0))}
      (loop $across
        ${set('a', `(v128.load (i32.add ${get('b')} ${get('i')}))`)}
        ${set('at', `(i32.add ${get('x')} ${get('i')})`)} ${set('v', `(i32.add ${get('w')} ${get('i')})`)}
        ${times(7, () => `${set('a', madd(get('a'), `(v128.load ${get('at')})`, `(v128.load ${get('v')})`))} ${plus('at', get('far'))} ${plus('v', get('wStep'))}`)}
        (v128.store (i32.add ${get('y')} ${get('i')}) ${get('a')}) ${plus('i', 16)}
        (br_if $across (i32.lt_s ${get('i')} ${get('n')})))
      ${plus('x', get('xStep'))} ${plus('y', get('yStep'))} ${plus('rows', -1)}`)})`;
}

/** What simd.js has to contain. */
export const assembled = Object.fromEntries([['simd', false], ['relaxed', true]].map(
  ([name, relaxed]) => [name, Buffer.from(assemble(kernels(relaxed))).toString('base64')]));

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const { simd, relaxed } = assembled, lines = [`export const SIMD = '${simd}';`, `export const RELAXED = '${relaxed}';`];
  for (const [name, code] of Object.entries(assembled)) {
    const { exports } = new WebAssembly.Instance(new WebAssembly.Module(Buffer.from(code, 'base64')), {
      m: { m: new WebAssembly.Memory({ initial: 1 }) },
    });
    console.error(`${name}: ${Buffer.from(code, 'base64').length} bytes with ${Object.keys(exports).join(', ')}`);
  }
  writeFileSync(new URL('../src/kernels.wasm', import.meta.url), Buffer.from(simd, 'base64')); // for src/workerd.js
  writeFileSync(new URL('../src/simd.js', import.meta.url), `// Written by build_kernels.mjs: do not edit.\n${lines.join('\n')}\n`);
}
