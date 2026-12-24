/**
 * The loops that take the time of the engine. Places and steps are counted in 32-bit floats of one
 * memory; a row is a frame or a token, and a step leads from one row to the next.
 */
import { RELAXED, SIMD } from './simd.js';

/** e^x, but 0 below -50 and no more than e^50: tiny numbers would make some processors slow. */
const exp = (x) => (x > -50 ? Math.exp(x < 50 ? x : 50) : 0);

/** In JavaScript, for browsers without WebAssembly SIMD, and to check simd.js against. */
function plainKernels(F) {
  return {
    /**
     * y = b + x * w. The weights are panels of 8 outputs, [panel][input][8], `wStep` apart. All 8
     * outputs of the last panel are written, so rows of y have room for a multiple of 8.
     */
    dense(y, yStep, x, xStep, w, wStep, b, bStep, rows, inputs, outputs) {
      for (let p = 0; p < outputs; p += 8, w += wStep) {
        for (let r = 0; r < rows; r++) {
          const from = b + r * bStep + p, to = y + r * yStep + p;
          let a = F[from], c = F[from + 1], d = F[from + 2], e = F[from + 3];
          let f = F[from + 4], g = F[from + 5], h = F[from + 6], k = F[from + 7];
          for (let i = x + r * xStep, end = i + inputs, v = w; i < end; i++, v += 8) {
            const t = F[i];
            a += t * F[v]; c += t * F[v + 1]; d += t * F[v + 2]; e += t * F[v + 3];
            f += t * F[v + 4]; g += t * F[v + 5]; h += t * F[v + 6]; k += t * F[v + 7];
          }
          F[to] = a; F[to + 1] = c; F[to + 2] = d; F[to + 3] = e;
          F[to + 4] = f; F[to + 5] = g; F[to + 6] = h; F[to + 7] = k;
        }
      }
    },

    /** y = (x + more, moved and scaled to mean 0 and variance 1) * scale + shift. */
    norm(y, yStep, x, xStep, more, scale, shift, rows, n) {
      for (let r = 0; r < rows; r++, y += yStep, x += xStep) {
        let mean = 0, power = 0;
        for (let i = 0; i < n; i++) mean += F[y + i] = F[x + i] + F[more + i];
        mean /= n;
        for (let i = 0; i < n; i++) power += (F[y + i] - mean) ** 2;
        const by = 1 / Math.sqrt(power / n + 1e-5);
        for (let i = 0; i < n; i++) F[y + i] = (F[y + i] - mean) * by * F[scale + i] + F[shift + i];
      }
    },

    /** y += x. */
    add(y, yStep, x, xStep, rows, n) {
      for (let r = 0; r < rows; r++, y += yStep, x += xStep) {
        for (let i = 0; i < n; i++) F[y + i] += F[x + i];
      }
    },

    /** x = silu(x), times the values that are `other` further on if that is not 0. */
    silu(x, xStep, other, rows, n) {
      for (let r = 0; r < rows; r++, x += xStep) {
        for (let i = x; i < x + n; i++) {
          const t = F[i] / (1 + exp(-F[i]));
          F[i] = other ? t * F[i + other] : t;
        }
      }
    },

    /**
     * Products of vectors with `size` numbers -> attention weights that add up to 1. There are `few`
     * of them at t and `n` at s; of the latter only those from `first` to `last` count. All others up
     * to a multiple of 4 become 0.
     */
    softmax(s, first, last, n, t, few, size) {
      const by = 1 / Math.sqrt(size), parts = [[t, t + few], [s + first, s + last]];
      let most = -Infinity, sum = 0;
      for (const [from, to] of parts) for (let i = from; i < to; i++) if (F[i] > most) most = F[i];
      for (const [from, to] of parts) for (let i = from; i < to; i++) sum += F[i] = exp((F[i] - most) * by);
      for (const [from, to] of parts) for (let i = from; i < to; i++) F[i] /= sum;
      F.fill(0, t + few, t + ((few + 3) & -4));
      F.fill(0, s, s + first);
      F.fill(0, s + last, s + n);
    },

    /** Every channel by itself: y = b + the sum of 7 rows of x, `far` apart, times 7 rows of w. */
    conv(y, yStep, x, xStep, far, w, wStep, b, rows, n) {
      for (let r = 0; r < rows; r++, y += yStep, x += xStep) {
        for (let i = 0; i < n; i++) {
          let sum = F[b + i];
          for (let k = 0, at = x + i, v = w + i; k < 7; k++, at += far, v += wStep) sum += F[at] * F[v];
          F[y + i] = sum;
        }
      }
    },
  };
}

/**
 * Memory for `size` floats, and kernels for it: "relaxed" and "simd" are WebAssembly, "plain" is the
 * code above. Without a wish the first of them that works is taken. `compiled` are those of simd.js as
 * a WebAssembly.Module, for places that do not compile any.
 */
export async function makeKernels(size, wish, compiled) {
  for (const [kind, code] of compiled ? [['simd', '']] : [['relaxed', RELAXED], ['simd', SIMD]]) {
    if (wish && wish !== kind) continue;
    try {
      const memory = new WebAssembly.Memory({ initial: Math.ceil((4 * size) / 65536) }), imports = { m: { m: memory } };
      const { exports } = compiled ? await WebAssembly.instantiate(compiled, imports)
        : (await WebAssembly.instantiate(Uint8Array.from(atob(code), (c) => c.charCodeAt(0)), imports)).instance;
      const F = new Float32Array(memory.buffer), plain = plainKernels(F);
      // Four numbers at a time. A model whose sizes do not allow that is rather slow than wrong.
      const fours = (name) => (...args) => (args.at(-1) % 4 ? plain : exports)[name](...args);
      const { dense, softmax } = exports;
      return { kind, F, kernels: { dense, softmax, norm: fours('norm'), add: fours('add'), silu: fours('silu'), conv: fours('conv') } };
    } catch (error) {
      if (wish) throw error;
    }
  }
  const F = new Float32Array(size);
  return { kind: 'plain', F, kernels: plainKernels(F) };
}
