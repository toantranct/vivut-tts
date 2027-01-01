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

const TYPES = { i32: 0x7f, f32: 0x7d, f64: 0x7c, v128: 0x7b };
const PLAIN = {
  return: 0x0f, 'i32.eqz': 0x45, 'i32.lt_s': 0x48, 'i32.gt_s': 0x4a, 'i32.le_s': 0x4c, 'i32.ge_s': 0x4e,
  'i32.add': 0x6a, 'i32.sub': 0x6b, 'i32.mul': 0x6c, 'i32.and': 0x71, 'i32.shl': 0x74,
  'f32.sqrt': 0x91, 'f32.max': 0x97, 'f32.add': 0x92, 'f32.sub': 0x93, 'f32.mul': 0x94, 'f32.div': 0x95, 'f32.convert_i32_s': 0xb2,
};
const VECTOR = {
  'i32x4.splat': 0x11, 'f32x4.splat': 0x13, 'i32x4.lt_s': 0x39, 'i32x4.ge_s': 0x3f, 'f32x4.gt': 0x44,
  'v128.and': 0x4e, 'v128.xor': 0x51, 'v128.bitselect': 0x52, 'f32x4.nearest': 0x6a, 'i32x4.shl': 0xab, 'i32x4.add': 0xae,
  'i32x4.eq': 0x37, 'i32x4.dot_i16x8_s': 0xba, 'i32x4.relaxed_dot_i8x16_i7x16_add_s': 0x113, 'i32x4.sub': 0xb1, 'i16x8.narrow_i32x4_s': 0x85, 'i16x8.add': 0x8e, 'i16x8.shr_u': 0x8d, 'i8x16.narrow_i16x8_u': 0x66, 'f32x4.convert_i32x4_s': 0xfa, 'f32x4.demote_f64x2_zero': 0x5e, 'f64x2.add': 0xf0, 'f64x2.sub': 0xf1, 'f64x2.mul': 0xf2, 'f64x2.div': 0xf3,
  'f64x2.relaxed_madd': 0x107, 'f64x2.relaxed_nmadd': 0x108, 'f32x4.abs': 0xe0,
  'f32x4.neg': 0xe1, 'f32x4.add': 0xe4, 'f32x4.sub': 0xe5, 'f32x4.mul': 0xe6, 'f32x4.div': 0xe7, 'f32x4.pmin': 0xea,
  'f32x4.pmax': 0xeb, 'i32x4.trunc_sat_f32x4_s': 0xf8, 'f32x4.relaxed_madd': 0x105, 'f32x4.relaxed_nmadd': 0x106,
};
const MEMORY = { 'v128.load': 0x00, 'v128.load8x8_s': 0x01, 'v128.load32_splat': 0x09, 'v128.load64_splat': 0x0a, 'v128.store': 0x0b, 'v128.store32_lane': 0x5a };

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

function assembleFunction([, name, ...parts], _, functions) {
  const names = [], params = [], locals = [], code = [], constants = new Map();
  const labels = [];
  /**
   * A vector that is always the same is made once, before all loops: the engines do not do that by themselves, and it
   * takes them several instructions every time, on ARM up to eight.
   */
  const constant = (bytes) => {
    const key = bytes.join();
    if (!constants.has(key)) constants.set(key, bytes);
    code.push(0x20, ...unsigned(names.length + [...constants.keys()].indexOf(key)));
  };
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
    } else if (op === 'global.get') code.push(0x23, 0); // there is one, a whole number that is 0 at first
    else if (op === 'global.set') {
      emit(args[0]);
      code.push(0x24, 0);
    } else if (op === 'call') {
      args.slice(1).forEach(emit);
      code.push(0x10, ...unsigned(functions.findIndex((f) => f[1][1] === args[0][1])));
    } else if (op === 'i32.const') code.push(0x41, ...signed(Number(args[0])));
    else if (op === 'f32.const') code.push(0x43, ...float(args[0]));
    else if (op === 'f32x4.const' || op === 'i32x4.const') {
      const bytes = op === 'f32x4.const' ? args.flatMap(float) : [...new Uint8Array(Int32Array.from(args, Number).buffer)];
      if (bytes.some((b) => b)) constant(bytes);
      else code.push(0xfd, 0x0c, ...bytes);
    }
    else if (op === 'f32x4.extract_lane') {
      emit(args[1]);
      code.push(0xfd, 0x1f, Number(args[0]));
    } else if (op === 'f32.load' || op === 'f32.store') {
      args.forEach(emit);
      code.push(op === 'f32.load' ? 0x2a : 0x38, 2, 0);
    } else if (op === 'shuffle') { // of the numbers 0 to 3 and 4 to 7 of two vectors
      args.slice(4).forEach(emit);
      code.push(0xfd, 0x0d, ...args.slice(0, 4).flatMap((n) => [0, 1, 2, 3].map((i) => 4 * n + i)));
    } else if (op in MEMORY) {
      const offset = args[0].startsWith?.('offset') ? Number(args.shift().split('=')[1]) : 0, lane = op.endsWith('lane') ? [Number(args.shift())] : [];
      args.forEach(emit);
      code.push(0xfd, ...unsigned(MEMORY[op]), op.includes('32') ? 2 : /64|8x8/.test(op) ? 3 : 4, ...unsigned(offset), ...lane);
    } else {
      args.forEach(emit);
      if (op in PLAIN) code.push(PLAIN[op]);
      else if (op in VECTOR) code.push(0xfd, ...unsigned(VECTOR[op]));
      else throw new Error(`unknown instruction ${op} in ${name}`);
    }
  };
  const isName = ([op]) => op === 'param' || op === 'local';
  for (const [kind, ...own] of parts.filter(isName)) {
    names.push(...own.slice(0, -1));
    (kind === 'param' ? params : locals).push(...own.slice(0, -1).map(() => TYPES[own.at(-1)]));
  }
  parts.filter((part) => !isName(part)).forEach(emit);
  const made = [...constants.values()].flatMap((bytes, i) => [0xfd, 0x0c, ...bytes, 0x21, ...unsigned(names.length + i)]);
  const body = [...vector([...locals, ...Array(constants.size).fill(TYPES.v128)].map((type) => [1, type])), ...made, ...code, 0x0b];
  return { name: name[1].slice(1, -1), exported: name[0] === 'export', type: [0x60, ...vector(params), 0], body: [...unsigned(body.length), ...body] };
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
    ...section(6, [[TYPES.i32, 1, 0x41, 0, 0x0b]]),
    ...section(7, functions.flatMap((f, i) => (f.exported ? [[...word(f.name), 0x00, ...unsigned(i)]] : []))),
    ...section(10, functions.map((f) => f.body)),
  ]);
}

// The kernels. Places and steps come in floats and are counted in bytes inside.

export const get = (name) => `(local.get $${name})`;
export const set = (name, value) => `(local.set $${name} ${value})`;
export const int = (n) => `(i32.const ${n})`;
export const plus = (name, by) => set(name, `(i32.add ${get(name)} ${typeof by === 'number' ? int(by) : by})`);
export const all = (x) => `(f32x4.const ${x} ${x} ${x} ${x})`;
export const op = (name, ...args) => `(f32x4.${name} ${args.join(' ')})`;
export const bytes = (...names) => names.map((n) => set(n, `(i32.shl ${get(n)} (i32.const 2))`)).join('\n');
export const times = (n, f) => Array.from({ length: n }, (_, i) => f(i)).join('\n');
export const params = (names) => names.split(' ').map((n) => `(param $${n} i32)`).join(' ');
export const locals = (type, names) => `(local ${names.split(' ').map((n) => `$${n}`).join(' ')} ${type})`;
let label = 0;

/** Repeats the body while `name` is above 0; the body has to count it down. */
export function repeat(name, body, least = 1) {
  const id = label++;
  return `(block $end${id} (loop $again${id} (br_if $end${id} (i32.lt_s ${get(name)} ${int(least)})) ${body} (br $again${id})))`;
}

function kernels(relaxed) {
  /** a + b * c and a - b * c */
  const madd = (a, b, c) => (relaxed ? op('relaxed_madd', b, c, a) : op('add', a, op('mul', b, c)));
  const nmadd = (a, b, c) => (relaxed ? op('relaxed_nmadd', b, c, a) : op('sub', a, op('mul', b, c)));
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

  /** y = c[0] x^n + c[1] x^(n - 1) + ... */
  const polynomial = (y, x, [first, ...rest]) => [set(y, all(first)), ...rest.map((c) => set(y, madd(all(c), get(y), get(x))))].join('\n');

  /** The 8 outputs of a panel for `rows` rows, or with `many` 16 those of two panels. */
  const block = (rows, many) => {
    const sums = many === 16 ? 'acde' : 'ac', part = (k) => ({ from: k < 2 ? 'v' : 'v2', offset: 16 * (k % 2) });
    const each = (f) => times(sums.length, (k) => f(sums[k], k)), pointers = many === 16 ? ['v', 'v2'] : ['v'];
    const step = (n) => times(n, (u) => `
      ${each((_, k) => set(`w${k}`, `(v128.load offset=${32 * u + part(k).offset} ${get(part(k).from)})`))}
      ${times(rows, (r) => `${set('t', `(v128.load32_splat offset=${4 * u} ${get(`p${r}`)})`)}
        ${each((sum, k) => set(`${sum}${r}`, madd(get(`${sum}${r}`), get('t'), get(`w${k}`))))}`)}`)
      + `${pointers.map((name) => plus(name, 32 * n)).join(' ')} ${times(rows, (r) => plus(`p${r}`, 4 * n))} ${plus('i', -n)}`;
    return `
      ${set('p0', get('xAt'))}
      ${times(rows - 1, (r) => set(`p${r + 1}`, `(i32.add ${get(`p${r}`)} ${get('xStep')})`))}
      ${times(rows, (r) => each((sum) => set(`${sum}${r}`, all(0))))}
      ${set('v', get('w'))} ${many === 16 ? set('v2', `(i32.add ${get('w')} ${get('wStep')})`) : ''} ${set('i', get('inputs'))}
      ${repeat('i', step(4), 4)} ${repeat('i', step(1))}
      ${times(rows, (r) => `
        ${each((sum, k) => `(v128.store offset=${16 * k} ${get('yAt')} ${op('add', get(`${sum}${r}`), `(v128.load offset=${16 * k} ${get('bAt')})`)})`)}
        ${plus('yAt', get('yStep'))} ${plus('bAt', get('bStep'))}`)}
      ${plus('xAt', `(i32.mul ${get('xStep')} ${int(rows)})`)} ${plus('r', -rows)}`;
  };

  const DENSE = 'y yStep x xStep w wStep b bStep rows inputs outputs';
  /** All of them; with `many` 16 the last 8 or fewer are for the other shape. */
  const panels = (many) => {
    const wide = many === 16, numbers = [0, 1, 2, 3], sums = (wide ? [...'acde'] : [...'ac']).flatMap((n) => numbers.map((r) => n + r));
    const over = (n) => repeat('outputs', `
      ${set('r', get('rows'))} ${set('xAt', get('x'))} ${set('yAt', get('y'))} ${set('bAt', get('b'))}
      ${repeat('r', block(4, n), 4)} ${repeat('r', block(1, n))}
      ${plus('y', 4 * n)} ${plus('b', 4 * n)} ${plus('w', n === 16 ? `(i32.shl ${get('wStep')} (i32.const 1))` : get('wStep'))} ${plus('outputs', -n)}`, n === 16 ? 9 : 1);
    return `${locals('i32', `r i v ${wide ? 'v2 ' : ''}p0 p1 p2 p3 xAt yAt bAt`)} ${locals('v128', `${sums.join(' ')} w0 w1 ${wide ? 'w2 w3 ' : ''}t`)}
      ${bytes('y', 'yStep', 'x', 'xStep', 'w', 'wStep', 'b', 'bStep')} ${wide ? over(16) : ''} ${over(8)}`;
  };

  return `
  ;; x64 has 16 registers for vectors, ARM 32: there twice as many outputs at a time are faster. 1 chooses that.
  (func (export "choose") (param $many i32) (global.set ${get('many')}))

  (func (export "dense") ${params(DENSE)}
    (block $few (br_if $few (i32.eqz (global.get))) (call (name "wide") ${DENSE.split(' ').map(get).join(' ')}) (return))
    ${panels(8)})

  (func (name "wide") ${params(DENSE)} ${panels(16)})

  (func (export "whole") ${params('y yStep x xStep w scale b rows inputs outputs most room')}
    ${locals('i32', 'r i v p0 p1 p2 p3 at to out begin step size')} ${locals('f32', 'peak')} ${locals('v128', 'a0 a1 a2 a3 c0 c1 c2 c3 w0 w1 t s')}
    ${bytes('y', 'yStep', 'x', 'xStep', 'scale', 'b', 'room')} ${set('w', `(i32.shl ${get('w')} (i32.const 1))`)} ${set('size', `(i32.shl ${get('inputs')} (i32.const 1))`)}
    ${(() => {
      const load = (at, offset) => `(v128.load offset=${offset} ${get(at)})`, lane = (n) => `(f32x4.extract_lane ${n} ${get('s')})`;
      // Every row of inputs as whole numbers up to `most`. What 1 is worth in each of them stands before all rows.
      const shorten = `
        ${set('begin', `(i32.add ${get('room')} (i32.and (i32.add (i32.shl ${get('rows')} (i32.const 2)) (i32.const 15)) (i32.const -16)))`)}
        ${set('to', get('begin'))} ${set('step', get('room'))} ${set('r', get('rows'))}
        ${repeat('r', `
          ${set('s', all(1e-20))} ${set('at', get('x'))} ${set('i', get('inputs'))}
          ${repeat('i', `${set('s', op('pmax', get('s'), op('pmax', op('abs', load('at', 0)), op('abs', load('at', 16)))))} ${plus('at', 32)} ${plus('i', -8)}`)}
          ${set('peak', `(f32.max (f32.max ${lane(0)} ${lane(1)}) (f32.max ${lane(2)} ${lane(3)}))`)}
          (f32.store ${get('step')} (f32.div ${get('peak')} (f32.convert_i32_s ${get('most')})))
          ${set('s', `(f32x4.splat (f32.div (f32.convert_i32_s ${get('most')}) ${get('peak')}))`)} ${set('at', get('x'))} ${set('i', get('inputs'))}
          ${repeat('i', `
            (v128.store ${get('to')} (i16x8.narrow_i32x4_s ${[0, 16].map((n) => `(i32x4.trunc_sat_f32x4_s ${op('nearest', op('mul', get('s'), load('at', n)))})`).join(' ')}))
            ${plus('at', 32)} ${plus('to', 16)} ${plus('i', -8)}`)}
          ${plus('step', 4)} ${plus('x', get('xStep'))} ${plus('r', -1)}`)}`;
      // The 8 outputs of a panel for some rows, two inputs at a time: the weights are [pair][output][2].
      const some = (rows) => `
        ${set('p0', get('at'))} ${times(rows - 1, (r) => set(`p${r + 1}`, `(i32.add ${get(`p${r}`)} ${get('size')})`))}
        ${times(rows, (r) => `${set(`a${r}`, all(0))} ${set(`c${r}`, all(0))}`)} ${set('v', get('w'))} ${set('i', get('inputs'))}
        ${repeat('i', `
          ${times(4, (u) => `
            ${set('w0', load('v', 32 * u))} ${set('w1', load('v', 32 * u + 16))}
            ${times(rows, (r) => `${set('t', `(v128.load32_splat offset=${4 * u} ${get(`p${r}`)})`)}
              ${['a', 'c'].map((n, k) => set(`${n}${r}`, `(i32x4.add ${get(`${n}${r}`)} (i32x4.dot_i16x8_s ${get('t')} ${get(`w${k}`)}))`)).join(' ')}`)}`)}
          ${plus('v', 128)} ${times(rows, (r) => plus(`p${r}`, 16))} ${plus('i', -8)}`)}
        ${times(rows, (r) => `
          ${set('s', `(v128.load32_splat ${get('step')})`)}
          ${['a', 'c'].map((n, k) => `(v128.store offset=${16 * k} ${get('out')} ${madd(load('b', 16 * k), `(f32x4.convert_i32x4_s ${get(`${n}${r}`)})`, op('mul', get('s'), load('scale', 16 * k)))})`).join(' ')}
          ${plus('step', 4)} ${plus('out', get('yStep'))}`)}
        ${plus('at', `(i32.mul ${get('size')} ${int(rows)})`)} ${plus('r', -rows)}`;
      return `${shorten}
        ${repeat('outputs', `
          ${set('r', get('rows'))} ${set('at', get('begin'))} ${set('step', get('room'))} ${set('out', get('y'))}
          ${repeat('r', some(4), 4)} ${repeat('r', some(1))}
          ${plus('y', 32)} ${plus('b', 32)} ${plus('scale', 32)} ${plus('w', `(i32.shl ${get('inputs')} (i32.const 4))`)} ${plus('outputs', -8)}`)}`;
    })()})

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

  (func (export "softmax") ${params('s first last n t few scale')} ${locals('i32', 'i at')} ${locals('v128', 'e p q keep most total by')}
    ${bytes('s', 't')} ${(() => {
      // Both parts have room for a multiple of 4. What does not count becomes so low that its weight is 0.
      const lowest = all(-1e30), load = `(v128.load ${get('at')})`;
      const drop = (start, from, to) => `${set('i', `(i32.sub ${to} ${from})`)} ${set('at', `(i32.add ${get(start)} (i32.shl ${from} (i32.const 2)))`)}
        ${repeat('i', `(f32.store ${get('at')} (f32.const -1e30)) ${plus('at', 4)} ${plus('i', -1)}`)}`;
      const part = (start, n, body) => `${set('at', get(start))} ${set('i', get(n))} ${repeat('i', `${body} ${plus('at', 16)} ${plus('i', -4)}`)}`;
      const both = (body) => part('t', 'few', body) + part('s', 'n', body);
      return `
        ${drop('t', get('few'), `(i32.and (i32.add ${get('few')} (i32.const 3)) (i32.const -4))`)}
        ${drop('s', int(0), get('first'))} ${drop('s', get('last'), get('n'))}
        ${set('most', lowest)} ${set('total', all(0))} ${set('by', `(f32x4.splat ${'(f32.div (f32.const 1) (f32.sqrt (f32.convert_i32_s (local.get $scale))))'})`)}
        ${both(set('most', op('pmax', get('most'), load)))}
        ${set('most', op('pmax', get('most'), `(f32x4.splat (f32x4.extract_lane 1 ${get('most')}))`))}
        ${set('most', op('pmax', op('pmax', get('most'), `(f32x4.splat (f32x4.extract_lane 2 ${get('most')}))`), `(f32x4.splat (f32x4.extract_lane 3 ${get('most')}))`))}
        ${set('most', `(f32x4.splat (f32x4.extract_lane 0 ${get('most')}))`)}
        ${both(`${set('e', op('mul', op('sub', load, get('most')), get('by')))} ${exp}
          (v128.store ${get('at')} ${get('e')}) ${set('total', op('add', get('total'), get('e')))}`)}
        ${set('by', `(f32x4.splat (f32.div (f32.const 1) ${sum('total')}))`)}
        ${both(`(v128.store ${get('at')} ${op('mul', load, get('by'))})`)}`;
    })()})

  ;; 0 / 0, at a place where the 0 is: the compiler does not see it
  (func (export "nothing") ${params('at')} ${bytes('at')} (f32.store ${get('at')} (f32.div (f32.load ${get('at')}) (f32.load ${get('at')}))))

  (func (export "without") ${params('z zStep y yStep own ownStep rows n')} ${locals('i32', 'i')} ${locals('v128', 't both by')} ${locals('f32', 'length')}
    ${bytes('z', 'zStep', 'y', 'yStep', 'own', 'ownStep', 'n')} ${(() => {
      const at = (name) => `(i32.add ${get(name)} ${get('i')})`, load = (name) => `(v128.load ${at(name)})`;
      const over = (body) => `${set('i', int(0))} (loop $l${label} ${body} ${plus('i', 16)} (br_if $l${label++} (i32.lt_s ${get('i')} ${get('n')})))`;
      return repeat('rows', `
        ${set('both', all(0))} ${set('by', all(0))}
        ${over(`${set('t', load('own'))} ${set('both', madd(get('both'), load('y'), get('t')))} ${set('by', madd(get('by'), get('t'), get('t')))}`)}
        ${set('length', `(f32.add (f32.sqrt ${sum('by')}) (f32.const 1e-6))`)}
        ${set('by', `(f32x4.splat (f32.div ${sum('both')} (f32.mul ${get('length')} ${get('length')})))`)}
        ${over(`(v128.store ${at('z')} ${nmadd(load('y'), get('by'), load('own'))})`)}
        ${plus('z', get('zStep'))} ${plus('y', get('yStep'))} ${plus('own', get('ownStep'))} ${plus('rows', -1)}`);
    })()})

  (func (export "remember") ${params('g dim query own keys values room turn heads half')} ${locals('i32', 'i at to key value')} ${locals('v128', 'c s a b re im')}
    ${bytes('g', 'dim', 'query', 'own', 'keys', 'values', 'turn', 'half')} ${(() => {
      const far = (name) => `(i32.add ${get(name)} ${get('half')})`, load = (at) => `(v128.load ${at})`;
      const turned = (from) => `${set('a', load(get(from)))} ${set('b', load(far(from)))}
        ${set('re', nmadd(op('mul', get('a'), get('c')), get('b'), get('s')))} ${set('im', madd(op('mul', get('a'), get('s')), get('b'), get('c')))}`;
      const spread = (to, v) => times(4, (n) => `(v128.store32_lane offset=${32 * n} ${n} ${to} ${get(v)})`); // a number of every eighth place
      return repeat('heads', `
        ${set('key', `(i32.add ${get('g')} ${get('dim')})`)} ${set('value', `(i32.add ${get('key')} ${get('dim')})`)}
        ${set('at', get('turn'))} ${set('to', get('keys'))} ${set('i', get('half'))}
        ${repeat('i', `
          ${set('c', load(get('at')))} ${set('s', load(far('at')))}
          ${turned('g')} (v128.store ${get('query')} ${get('re')}) (v128.store ${far('query')} ${get('im')})
          ${turned('key')} ${spread(get('to'), 're')} ${spread(`(i32.add ${get('to')} (i32.shl ${get('half')} (i32.const 3)))`, 'im')}
          ${times(2, (n) => `${set('a', `(v128.load offset=${16 * n} ${get('value')})`)} (v128.store offset=${16 * n} ${get('own')} ${get('a')}) (v128.store offset=${16 * n} ${get('values')} ${get('a')})`)}
          ${['g', 'key', 'query', 'at'].map((name) => plus(name, 16)).join(' ')} ${plus('value', 32)} ${plus('own', 32)} ${plus('to', 128)}
          ${plus('values', `(i32.shl ${get('room')} (i32.const 5))`)} ${plus('i', -16)}`)}
        ${plus('g', get('half'))} ${plus('query', get('half'))}
        ${plus('keys', `(i32.shl (i32.mul ${get('room')} ${get('half')}) (i32.const 1))`)} ${plus('heads', -1)}`);
    })()})

  (func (export "copy") ${params('to from n')} ${locals('v128', 'a b')}
    ${bytes('to', 'from')} ${repeat('n', `${times(2, (i) => set('ab'[i], `(v128.load offset=${16 * i} ${get('from')})`))}
      ${times(2, (i) => `(v128.store offset=${16 * i} ${get('to')} ${get('ab'[i])})`)} ${plus('from', 32)} ${plus('to', 32)} ${plus('n', -8)}`)})

  (func (export "gelu") ${params('x xStep rows n')} ${locals('i32', 'i a')} ${locals('v128', 'e p q keep size z t')}
    ${bytes('x', 'xStep')}
    ${repeat('rows', `
      ${set('i', get('n'))} ${set('a', get('x'))}
      ${repeat('i', `
        ${set('size', op('abs', `(v128.load ${get('a')})`))} ${set('z', op('mul', get('size'), all(Math.SQRT1_2)))}
        ${set('t', op('div', all(1), madd(all(1), get('z'), all(0.5))))}
        ${polynomial('e', 't', [0.17087277, -0.82215223, 1.48851587, -1.13520398, 0.27886807, -0.18628806, 0.09678418, 0.37409196, 1.00002368, -1.26551223])}
        ${set('e', nmadd(get('e'), get('z'), get('z')))} ${exp}
        (v128.store ${get('a')} ${nmadd(op('pmax', all(0), `(v128.load ${get('a')})`), op('mul', get('size'), all(0.5)), op('mul', get('t'), get('e')))})
        ${plus('a', 16)} ${plus('i', -4)}`)}
      ${plus('x', get('xStep'))} ${plus('rows', -1)}`)})

  ${transform(relaxed)}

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

/**
 * The kernels that turn spectra into sound: straight code, in which every value gets a local of its own. Places in the
 * tables of the Fourier transform are those of FFT in kernels.js.
 */
function transform(relaxed) {
  const madd = (a, b, c, t = 'f32x4') => (relaxed ? `(${t}.relaxed_madd ${b} ${c} ${a})` : `(${t}.add ${a} (${t}.mul ${b} ${c}))`);
  const nmadd = (a, b, c, t = 'f32x4') => (relaxed ? `(${t}.relaxed_nmadd ${b} ${c} ${a})` : `(${t}.sub ${a} (${t}.mul ${b} ${c}))`);
  const [add, sub, mul] = ['add', 'sub', 'mul'].map((name) => (a, b) => op(name, a, b));
  const far = (n) => (n ? `offset=${4 * n} ` : '');
  let lines = [], own = [];
  const say = (...text) => lines.push(...text);
  const keep = (x) => {
    const name = `v${own.length}`;
    own.push(name);
    say(set(name, x));
    return get(name);
  };
  const load = (at, floats = 0) => keep(`(v128.load ${far(floats)}${at})`);
  const store = (at, x, floats = 0) => say(`(v128.store ${far(floats)}${at} ${x})`);
  const shuffle = (a, b, ...lanes) => keep(`(shuffle ${lanes.join(' ')} ${a} ${b})`);
  /** The four numbers up to the one at `floats` - i, the last one first. */
  const back = (name, floats) => { const x = load(`(i32.sub (i32.add ${get(name)} ${int(4 * (floats - 3))}) ${get('i')})`); return shuffle(x, x, 3, 2, 1, 0); };
  const place = (name, by = get('i')) => `(i32.add ${get(name)} ${by})`;
  /** The body for i = from, from + 16, ... in bytes; `floats` are in all. */
  const over = (floats, body, from = 0) => {
    const id = label++;
    say(set('i', int(4 * from)), `(loop $l${id}`);
    body();
    say(plus('i', 16), `(br_if $l${id} (i32.lt_s ${get('i')} ${int(4 * floats)})))`);
  };
  const func = (name, head, body) => {
    [lines, own] = [[], []];
    body();
    return `(func ${name} ${head} ${locals('i32', 'i j')} ${own.length ? locals('v128', own.join(' ')) : ''} ${lines.join('\n')})`;
  };
  const exported = (name) => `(export "${name}")`;
  /** (a + ib) (c + id) */
  const complex = ([a, b], [c, d], t) => [keep(nmadd(`(${t ?? 'f32x4'}.mul ${a} ${c})`, b, d, t)), keep(madd(`(${t ?? 'f32x4'}.mul ${a} ${d})`, b, c, t))];
  const [COS, SIN, RE, IM, RE2, IM2] = [1152, 1416, 1680, 1944, 2208, 2472];

  /** e^x, and [sine, cosine] of x, up to some thousands. */
  const exp = (x) => {
    const n = keep(op('nearest', mul(x, all(1.44269504088896341))));
    const r = keep(nmadd(keep(nmadd(x, n, all(0.693359375))), n, all(-2.1219444e-4)));
    let p = all(1.98756915e-4);
    for (const c of [1.3981999507e-3, 8.3334519073e-3, 4.1665795894e-2, 1.6666665459e-1, 5.0000001201e-1, 1, 1]) p = keep(madd(all(c), p, r));
    return keep(mul(p, `(i32x4.shl (i32x4.add (i32x4.trunc_sat_f32x4_s ${n}) (i32x4.const 127 127 127 127)) (i32.const 23))`));
  };
  const turn = (x) => {
    const n = keep(op('nearest', mul(x, all(2 / Math.PI))));
    let r = x;
    for (const c of [1.5703125, 4.837512969970703e-4, 7.54978995489188e-8]) r = keep(nmadd(r, n, all(c)));
    const r2 = keep(mul(r, r)), q = keep(`(i32x4.trunc_sat_f32x4_s ${n})`), one = '(i32x4.const 1 1 1 1)', two = '(i32x4.const 2 2 2 2)';
    const s = keep(madd(r, mul(r, r2), madd(all(-1.6666654611e-1), r2, madd(all(8.3321608736e-3), r2, all(-1.9515295891e-4)))));
    const c = keep(madd(nmadd(all(1), r2, all(0.5)), mul(r2, r2), madd(all(4.166664568298827e-2), r2, madd(all(-1.388731625493765e-3), r2, all(2.443315711809948e-5)))));
    const odd = keep(`(i32x4.eq (v128.and ${q} ${one}) ${one})`);
    const sign = (q) => `(i32x4.shl (v128.and ${q} ${two}) (i32.const 30))`;
    return [keep(`(v128.xor (v128.bitselect ${c} ${s} ${odd}) ${sign(q)})`), keep(`(v128.xor (v128.bitselect ${s} ${c} ${odd}) ${sign(`(i32x4.add ${q} ${one})`)})`)];
  };

  return [
    /** 256 complex numbers in the tables (radix 4, sorts itself). */
    func('(name "transform")', params('t'), () => {
      for (let stage = 0; stage < 4; stage++) {
        const [re, im, re2, im2] = stage % 2 ? [RE2, IM2, RE, IM] : [RE, IM, RE2, IM2];
        over(64, () => {
          const at = keep4(place('t')), x = [0, 1, 2, 3].map((k) => [load(at, re + 64 * k), load(at, im + 64 * k)]);
          const plusPair = ([a, b], [c, d]) => [keep(add(a, c)), keep(add(b, d))], minus = ([a, b], [c, d]) => [keep(sub(a, c)), keep(sub(b, d))];
          const p = plusPair(x[0], x[2]), m = minus(x[0], x[2]), q = plusPair(x[1], x[3]), n = minus(x[1], x[3]);
          let y = [plusPair(p, q), [keep(add(m[0], n[1])), keep(sub(m[1], n[0]))], minus(p, q), [keep(sub(m[0], n[1])), keep(add(m[1], n[0]))]];
          if (stage < 3) y = y.map((v, j) => (j ? complex(v, [load(at, 384 * stage + 128 * j - 128), load(at, 384 * stage + 128 * j - 64)]) : v));
          for (const [part, to] of [[0, re2], [1, im2]]) {
            let out = y.map((v) => v[part]), base = `(i32.add ${get('t')} (i32.shl ${get('i')} (i32.const 2)))`, step = 4;
            if (stage === 0) { // the 4 results of a butterfly come to lie side by side
              const [a, b, c, d] = [shuffle(out[0], out[1], 0, 4, 1, 5), shuffle(out[0], out[1], 2, 6, 3, 7), shuffle(out[2], out[3], 0, 4, 1, 5), shuffle(out[2], out[3], 2, 6, 3, 7)];
              out = [shuffle(a, c, 0, 1, 4, 5), shuffle(a, c, 2, 3, 6, 7), shuffle(b, d, 0, 1, 4, 5), shuffle(b, d, 2, 3, 6, 7)];
            } else if (stage === 2) {
              base = `(i32.add ${get('t')} (i32.add (i32.shl (i32.and ${get('i')} (i32.const -64)) (i32.const 2)) (i32.and ${get('i')} (i32.const 63))))`;
              step = 16;
            } else if (stage === 3) [base, step] = [at, 64];
            say(set('j', base));
            out.forEach((v, j) => store(get('j'), v, to + step * j));
          }
        });
      }
    }),

    func(exported('spectrum'), params('t x re im'), () => {
      say(bytes('t', 'x', 're', 'im'));
      over(256, () => {
        const at = place('x', `(i32.shl ${get('i')} (i32.const 1))`), a = load(at), b = load(at, 4);
        store(place('t'), shuffle(a, b, 0, 2, 4, 6), RE);
        store(place('t'), shuffle(a, b, 1, 3, 5, 7), IM);
      });
      say(`(call (name "transform") ${get('t')})`);
      for (const part of [RE, IM]) say(`(f32.store (i32.add ${get('t')} ${int(4 * (part + 256))}) (f32.load (i32.add ${get('t')} ${int(4 * part)})))`);
      over(256, () => {
        const at = place('t'), [ar, ai] = [load(at, RE), load(at, IM)], [br, bi] = [back('t', RE + 256), back('t', IM + 256)]; // bin 0 seen from the other end
        const [c, s] = [load(at, COS), load(at, SIN)], or = keep(add(ai, bi)), oi = keep(sub(br, ar));
        store(place('re'), mul(all(0.5), nmadd(madd(add(ar, br), or, c), oi, s)));
        store(place('im'), mul(all(0.5), madd(madd(sub(ai, bi), or, s), oi, c)));
      });
      const at = (part) => `(f32.load (i32.add ${get('t')} ${int(4 * part)}))`;
      say(`(f32.store (i32.add ${get('re')} ${int(1024)}) (f32.sub ${at(RE)} ${at(IM)}))`, `(f32.store (i32.add ${get('im')} ${int(1024)}) (f32.const 0))`);
    }),

    func(exported('signal'), params('t re im x'), () => {
      say(bytes('t', 're', 'im', 'x'), `(f32.store ${get('im')} (f32.const 0))`, `(f32.store (i32.add ${get('im')} ${int(1024)}) (f32.const 0))`);
      over(256, () => {
        const at = place('t'), [ar, ai] = [load(place('re')), load(place('im'))];
        const [br, bi] = ['re', 'im'].map((name) => back(name, 256));
        const [c, s] = [load(at, COS), load(at, SIN)], dr = keep(sub(ar, br)), di = keep(add(ai, bi));
        store(at, nmadd(madd(add(ar, br), dr, s), di, c), IM); // the transform runs backwards when real and imaginary parts change places
        store(at, madd(madd(sub(ai, bi), dr, c), di, s), RE);
      });
      say(`(call (name "transform") ${get('t')})`);
      over(256, () => {
        const at = place('t'), by = all(1 / 512), even = keep(mul(by, load(at, IM))), odd = keep(mul(by, load(at, RE)));
        const to = place('x', `(i32.shl ${get('i')} (i32.const 1))`);
        store(to, shuffle(even, odd, 0, 4, 1, 5));
        store(to, shuffle(even, odd, 2, 6, 3, 7), 4);
      });
    }),

    func(exported('shape'), `${params('re im raw env noisy noise creak')} ${['open', 'creaky', 'voiced', 'phase'].map((n) => `(param $${n} f32)`).join(' ')}`, () => {
      say(bytes('re', 'im', 'raw', 'env', 'noisy', 'noise', 'creak'));
      const [open, creaky, voiced, phase] = ['open', 'creaky', 'voiced', 'phase'].map((n) => keep(`(f32x4.splat ${get(n)})`));
      const within = (x, low, high) => keep(op('pmin', all(high), op('pmax', all(low), x)));
      over(257, () => {
        const raw = place('raw'), size = keep(mul(exp(within(mul(all(4), load(place('env'))), -12, 6)), open));
        const [s, c] = turn(keep(mul(load(place('env'), 257), phase)));
        const gain = complex([keep(add(all(1), load(raw))), load(raw, 257)], [c, s]).map((x) => keep(mul(x, size)));
        const share = keep(nmadd(all(1), voiced, sub(all(1), within(load(place('noisy')), 0.03, 1))));
        const noise = keep(mul(mul(size, share), exp(within(load(raw, 514), -4, 3))));
        const source = [['re', 0], ['im', 264]].map(([name, far]) => keep(madd(load(place(name)), creaky, load(place('creak'), far))));
        const [x, y] = complex(source, gain);
        store(place('re'), madd(x, noise, load(place('noise'))));
        store(place('im'), madd(y, noise, load(place('noise'), 264)));
      });
    }),

    func(exported('lap'), params('frame window tail out'), () => {
      say(bytes('frame', 'window', 'tail', 'out'));
      const within = (x) => op('pmin', all(0.99), op('pmax', all(-0.99), x));
      over(212, () => store(place('out'), within(madd(load(place('tail')), load(place('frame')), load(place('window'))))));
      over(300, () => store(place('out'), within(load(place('frame')))), 212);
      over(212, () => store(place('tail'), mul(load(place('frame'), 300), load(place('window'), 300))));
    }),

    func(exported('chirp'), params('out window p n'), () => {
      say(bytes('out', 'window'), set('p', `(i32.shl ${get('p')} (i32.const 3))`)); // these numbers have 64 bits
      const t = 'f64x2', names = [], value = (n) => { const name = `x${n}`; names.push(name); say(set(name, `(v128.load offset=${8 * n} ${get('p')})`)); return name; };
      const one = (n) => keep(`(v128.load64_splat offset=${8 * n} ${get('p')})`);
      // The angle, its step, many times the angle, and its step: each [real, imaginary] of the samples 0 1 and 2 3.
      const [x, u, y, w] = [0, 8, 16, 24].map((n) => [0, 2].map((k) => [value(n + k), value(n + k + 4)]));
      const [pr, pi, qr, qi, r, r2, high, higher, gain, twice, below] = Array.from({ length: 11 }, (_, n) => one(32 + n));
      const id = label++;
      say(`(loop $l${id}`);
      const read = (v) => v.map(get), parts = [0, 1].map((k) => {
        const [xr, xi] = read(x[k]), [yr, yi] = read(y[k]);
        const both = keep(nmadd(`(f64x2.mul ${xr} ${yr})`, xi, yi, t));
        const sum = keep(madd(nmadd(`(f64x2.sub (f64x2.mul ${r} ${xr}) ${r2})`, high, both, t), higher, yr, t));
        return keep(`(f32x4.demote_f64x2_zero (f64x2.mul ${gain} (f64x2.div ${sum} ${nmadd(below, twice, xr, t)})))`);
      });
      store(get('out'), mul(shuffle(...parts, 0, 1, 4, 5), load(get('window'))));
      for (const k of [0, 1]) {
        const next = [[x, u], [u, [[], []]], [y, w], [w, [[], []]]].map(([a, b], i) => complex(read(a[k]), i % 2 ? (i === 1 ? [pr, pi] : [qr, qi]) : read(b[k]), t));
        [x, u, y, w].forEach((v, i) => v[k].forEach((name, j) => say(set(name, next[i][j]))));
      }
      say(plus('out', 16), plus('window', 16), plus('n', -4), `(br_if $l${id} (i32.gt_s ${get('n')} (i32.const 0))))`);
      own.push(...names);
    }),
  ].join('\n\n');

  function keep4(x) {
    say(set('j', x));
    return get('j');
  }
}

/** The kernels in the order of the module: the engines do not know their names. */
export const names = parse(kernels(true)).map(([, name]) => name[1].slice(1, -1));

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
