/**
 * Which kernel is the fastest here? node bench/shapes.mjs [milliseconds for each]
 *
 * Billions of products per second, as 32-bit floats (with and without an instruction that multiplies and adds) and as
 * 16-bit whole numbers, for several shapes: rows x outputs at a time. x64 has 16 registers for vectors, ARM has 32.
 * "lanes" loads four inputs together and takes them one by one, which ARM can do while it multiplies. "spread" writes every
 * input four times beforehand, for so many rows at a time: then no instruction does that between the products, and the sums
 * are the same. The layers are the largest ones of the model.
 */
import { cpus } from 'node:os';
import { assemble } from '../tools/build_kernels.mjs';

const get = (n) => `(local.get $${n})`, set = (n, v) => `(local.set $${n} ${v})`, int = (n) => `(i32.const ${n})`;
const plus = (n, by) => set(n, `(i32.add ${get(n)} ${typeof by === 'number' ? int(by) : by})`);
const times = (n, f) => Array.from({ length: n }, (_, i) => f(i)).join('\n'), zero = '(f32x4.const 0 0 0 0)';
let label = 0;
const repeat = (name, body, least = 1) => {
  const id = label++;
  return `(block $e${id} (loop $a${id} (br_if $e${id} (i32.lt_s ${get(name)} ${int(least)})) ${body} (br $a${id})))`;
};

/** rows x (4 vecs) outputs; `short` with 16-bit numbers in pairs */
function dense(name, rows, vecs, { relaxed = false, short = false, lanes = false, unroll = 4 } = {}) {
  const wide = 16 * vecs;
  const madd = (a, t, w) => (short ? `(i32x4.add ${a} (i32x4.dot_i16x8_s ${t} ${w}))`
    : relaxed ? `(f32x4.relaxed_madd ${t} ${w} ${a})` : `(f32x4.add ${a} (f32x4.mul ${t} ${w}))`);
  const step = (n) => (lanes && n === 4 ? times(rows, (r) => set(`x${r}`, `(v128.load ${get(`p${r}`)})`)) : '') + times(n, (u) => `${times(vecs, (v) => set(`w${v}`, `(v128.load offset=${wide * u + 16 * v} ${get('v')})`))}
    ${times(rows, (r) => `${set('t', lanes && n === 4 ? `(shuffle ${u} ${u} ${u} ${u} ${get(`x${r}`)} ${get(`x${r}`)})` : `(v128.load32_splat offset=${4 * u} ${get(`p${r}`)})`)} ${times(vecs, (v) => set(`a${r}_${v}`, madd(get(`a${r}_${v}`), get('t'), get(`w${v}`))))}`)}`)
    + `${plus('v', wide * n)} ${times(rows, (r) => plus(`p${r}`, 4 * n))} ${plus('i', -n)}`;
  const sums = Array.from({ length: rows }, (_, r) => Array.from({ length: vecs }, (_, v) => `a${r}_${v}`)).flat();
  const names = [...sums, ...Array.from({ length: vecs }, (_, v) => `w${v}`), ...(lanes ? Array.from({ length: rows }, (_, r) => `x${r}`) : []), 't'];
  const out = (x) => (short ? `(f32x4.mul (f32x4.convert_i32x4_s ${x}) (f32x4.const 0.001 0.001 0.001 0.001))` : x);
  return `(func (export "${name}") (param $y i32) (param $yStep i32) (param $x i32) (param $xStep i32) (param $w i32) (param $inputs i32) (param $blocks i32) (param $panels i32)
    (local $i $v $r $xAt $yAt ${times(rows, (r) => `$p${r}`)} i32) (local ${names.map((n) => `$${n}`).join(' ')} v128)
    ${repeat('panels', `${set('r', get('blocks'))} ${set('xAt', get('x'))} ${set('yAt', get('y'))}
      ${repeat('r', `${set('p0', get('xAt'))} ${times(rows - 1, (r) => set(`p${r + 1}`, `(i32.add ${get(`p${r}`)} ${get('xStep')})`))}
        ${sums.map((n) => set(n, zero)).join(' ')} ${set('v', get('w'))} ${set('i', get('inputs'))}
        ${repeat('i', step(unroll), unroll)} ${repeat('i', step(1))}
        ${times(rows, (r) => `${times(vecs, (v) => `(v128.store offset=${16 * v} ${get('yAt')} ${out(get(`a${r}_${v}`))})`)} ${plus('yAt', get('yStep'))}`)}
        ${plus('xAt', `(i32.mul ${get('xStep')} ${int(rows)})`)} ${plus('r', -1)}`)}
      ${plus('y', wide)} ${plus('w', `(i32.mul ${get('inputs')} ${int(wide)})`)} ${plus('panels', -1)}`)})`;
}

const ROOM = 1 << 19; // bytes, for the inputs that are spread

/** The same with inputs that are spread beforehand, for `group` rows at a time. */
function spread(name, rows, vecs, group, { relaxed = false, short = false } = {}) {
  const wide = 16 * vecs, sums = Array.from({ length: rows }, (_, r) => Array.from({ length: vecs }, (_, v) => `a${r}_${v}`)).flat();
  const madd = (a, t, w) => (short ? `(i32x4.add ${a} (i32x4.dot_i16x8_s ${t} ${w}))`
    : relaxed ? `(f32x4.relaxed_madd ${t} ${w} ${a})` : `(f32x4.add ${a} (f32x4.mul ${t} ${w}))`);
  const step = (n) => times(n, (u) => `${times(vecs, (v) => set(`w${v}`, `(v128.load offset=${wide * u + 16 * v} ${get('v')})`))}
    ${times(rows, (r) => `${set('t', `(v128.load offset=${16 * u} ${get(`p${r}`)})`)} ${times(vecs, (v) => set(`a${r}_${v}`, madd(get(`a${r}_${v}`), get('t'), get(`w${v}`))))}`)}`)
    + `${plus('v', wide * n)} ${times(rows, (r) => plus(`p${r}`, 16 * n))} ${plus('i', -n)}`;
  const out = (x) => (short ? `(f32x4.mul (f32x4.convert_i32x4_s ${x}) (f32x4.const 0.001 0.001 0.001 0.001))` : x);
  const names = [...sums, ...Array.from({ length: vecs }, (_, v) => `w${v}`), 't'];
  const spreading = repeat('r', `${set('xAt', get('x'))} ${set('i', get('inputs'))}
    ${repeat('i', `(v128.store ${get('s')} (v128.load32_splat ${get('xAt')})) ${plus('s', 16)} ${plus('xAt', 4)} ${plus('i', -1)}`)}
    ${plus('x', get('xStep'))} ${plus('r', -1)}`);
  const block = `${times(rows, (r) => set(`p${r}`, `(i32.add ${get('s')} (i32.mul ${get('inputs')} ${int(16 * r)}))`))}
    ${sums.map((n) => set(n, zero)).join(' ')} ${set('v', get('wAt'))} ${set('i', get('inputs'))}
    ${repeat('i', step(4), 4)} ${repeat('i', step(1))}
    ${times(rows, (r) => `${times(vecs, (v) => `(v128.store offset=${16 * v} ${get('yAt')} ${out(get(`a${r}_${v}`))})`)} ${plus('yAt', get('yStep'))}`)}
    ${plus('s', `(i32.mul ${get('inputs')} ${int(16 * rows)})`)} ${plus('r', -1)}`;
  const panel = `${set('s', int(ROOM))} ${set('yAt', get('o'))} ${set('r', int(group / rows))} ${repeat('r', block)}
    ${plus('o', wide)} ${plus('wAt', `(i32.mul ${get('inputs')} ${int(wide)})`)} ${plus('q', -1)}`;
  return `(func (export "${name}") (param $y i32) (param $yStep i32) (param $x i32) (param $xStep i32) (param $w i32) (param $inputs i32) (param $blocks i32) (param $panels i32)
    (local $i $v $r $g $q $s $xAt $yAt $wAt $o ${times(rows, (r) => `$p${r}`)} i32) (local ${names.map((n) => `$${n}`).join(' ')} v128)
    ${set('g', `(i32.mul ${get('blocks')} ${int(rows)})`)}
    ${repeat('g', `${set('s', int(ROOM))} ${set('r', int(group))} ${spreading}
      ${set('wAt', get('w'))} ${set('o', get('y'))} ${set('q', get('panels'))} ${repeat('q', panel)}
      ${plus('y', `(i32.mul ${get('yStep')} ${int(group)})`)} ${plus('g', -group)}`, group)})`;
}

const shapes = [];
for (const relaxed of [true, false]) {
  for (const [r, v] of [[4, 2], [5, 2], [6, 2], [8, 2], [3, 3], [4, 3], [4, 4], [6, 3], [2, 4], [3, 4]]) shapes.push([`f32${relaxed ? ' fused' : ''} ${r}x${4 * v}`, r, v, { relaxed }]);
}
for (const relaxed of [true, false]) {
  for (const [r, v] of [[4, 2], [4, 4], [6, 3], [3, 4], [2, 6]]) shapes.push([`f32${relaxed ? ' fused' : ''} lanes ${r}x${4 * v}`, r, v, { relaxed, lanes: true }]);
}
for (const [r, v] of [[4, 2], [3, 2], [5, 2], [6, 2], [8, 2], [3, 3], [4, 3], [2, 4], [4, 4]]) shapes.push([`i16 ${r}x${4 * v}`, r, v, { short: true }]);
for (const [kind, o] of [['f32 fused', { relaxed: true }], ['f32', {}], ['i16', { short: true }]]) {
  for (const [r, v, group] of [[4, 4, 4], [4, 4, 8], [4, 4, 24], [6, 4, 12], [4, 6, 8], [8, 3, 8]]) shapes.push([`${kind} spread ${r}x${4 * v}, ${group} rows`, r, v, { ...o, group }]);
}

const ms = Number(process.argv[2] ?? 60), memory = new WebAssembly.Memory({ initial: 64 });
const F = new Float32Array(memory.buffer), S = new Int16Array(memory.buffer);
const runs = [];
for (const [name, r, v, o] of shapes) {
  try {
    const { exports } = new WebAssembly.Instance(new WebAssembly.Module(assemble(o.group ? spread('f', r, v, o.group, o) : dense('f', r, v, o))), { m: { m: memory } });
    runs.push({ name, r, v, o, f: exports.f, best: [] });
  } catch (error) {
    console.log(name, 'cannot be compiled here:', error.message.slice(0, 80));
  }
}
const layers = [[160, 640], [160, 480], [320, 160], [120, 240]], W = 1 << 21, X = 1 << 12, Y = 1 << 17; // bytes
for (const [inputs, outputs] of layers) {
  const all = runs.map(() => []);
  for (let round = 0; round < 7; round++) {
    for (const short of [false, true]) {
      if (short) for (let i = 0; i < S.length; i++) S[i] = ((i * 7919) % 6000) - 3000;
      else for (let i = 0; i < F.length; i++) F[i] = ((i * 7919) % 1000) / 1000 - 0.5;
      runs.forEach(({ r, v, o, f }, k) => {
        if (Boolean(o.short) !== short) return;
        const blocks = Math.round(24 / r), panels = Math.ceil(outputs / (4 * v)), n = short ? inputs / 2 : inputs, size = short ? 2 * inputs : 4 * inputs;
        const go = () => f(Y, 4 * outputs, X, size, W, n, blocks, panels);
        for (let i = 0; i < 40; i++) go();
        let count = 0;
        const t = performance.now();
        while (performance.now() - t < ms / 7) for (let i = 0; i < 10; i++, count++) go();
        all[k].push((count * blocks * r * inputs * panels * 4 * v) / (performance.now() - t) / 1e6);
      });
    }
  }
  runs.forEach((one, k) => one.best.push(all[k].sort((a, b) => b - a)));
}
console.log(`${cpus()[0].model.trim()}, ${process.arch}, ${process.version}: billion products per second, best (middle) of 7, layers ${layers.map((l) => l.join('x')).join(', ')}`);
for (const { name, best } of runs) console.log(name.padEnd(30),best.map((b) => `${b[0].toFixed(1).padStart(6)} (${b[3].toFixed(1).padStart(5)})`).join('  '));
