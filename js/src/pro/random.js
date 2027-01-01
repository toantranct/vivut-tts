/**
 * The random numbers of numpy.random.default_rng([seed, ...]).random(dtype=float32), so that a seed gives the same reading
 * here and in the Python package: the generator PCG64 (https://www.pcg-random.org) and the way in which NumPy seeds it.
 */

const words = (n) => (n < 2 ** 32 ? [n] : [n % 2 ** 32, ...words(Math.floor(n / 2 ** 32))]); // 32 bits each, the low ones first

/** 256 well mixed bits from some whole numbers, as numpy.random.SeedSequence makes them. */
function seeds(numbers) {
  const entropy = numbers.flatMap(words), pool = [];
  let by = 0x43b0d7e5;
  const hash = (x) => {
    x ^= by;
    by = Math.imul(by, 0x931e8875);
    x = Math.imul(x, by);
    return x ^ (x >>> 16);
  };
  const mix = (x, y) => {
    const z = Math.imul(0xca01f9dd, x) - Math.imul(0x4973f715, y);
    return z ^ (z >>> 16);
  };
  for (let i = 0; i < 4; i++) pool.push(hash(entropy[i] ?? 0));
  for (let from = 0; from < 4; from++) for (let to = 0; to < 4; to++) if (from !== to) pool[to] = mix(pool[to], hash(pool[from]));
  for (const x of entropy.slice(4)) for (let to = 0; to < 4; to++) pool[to] = mix(pool[to], hash(x));
  by = 0x8b51f9dd;
  return Uint32Array.from({ length: 8 }, (_, i) => {
    let x = pool[i % 4] ^ by;
    by = Math.imul(by, 0x58f38ded);
    x = Math.imul(x, by);
    return x ^ (x >>> 16);
  });
}

/** The upper 32 bits of a product. */
function high(a, b) {
  const al = a & 0xffff, ah = a >>> 16, bl = b & 0xffff, bh = b >>> 16, low = al * bl, one = ah * bl + (low >>> 16), two = al * bh + (one & 0xffff);
  return ah * bh + Math.floor(one / 65536) + (two >>> 16);
}
const low = (a, b) => Math.imul(a, b) >>> 0;
const [M0, M1, M2, M3] = [0x9fccf645, 0x4385df64, 0x1fc65da4, 0x2360ed05], TWO32 = 2 ** 32;

export class Luck {
  /** `numbers` are whole and not negative. */
  constructor(...numbers) {
    const s = seeds(numbers), add = Uint32Array.of(s[6], s[7], s[4], s[5]); // each pair of 64-bit numbers begins with the upper one
    this.add = Uint32Array.of((add[0] << 1) | 1, (add[1] << 1) | (add[0] >>> 31), (add[2] << 1) | (add[1] >>> 31), (add[3] << 1) | (add[2] >>> 31));
    this.state = new Uint32Array(4); // of 32 bits each, the low ones first
    this.step();
    let carry = 0;
    [s[2], s[3], s[0], s[1]].forEach((x, i) => {
      const sum = this.state[i] + x + carry;
      this.state[i] = sum;
      carry = sum >= TWO32 ? 1 : 0;
    });
    this.step();
    this.kept = -1; // half of a number that has not been used yet
  }

  /** The state times a constant, plus another one. */
  step() {
    const { state: s, add } = this, [a, b, c, d] = s;
    let sum = low(a, M0) + add[0];
    s[0] = sum;
    sum = Math.floor(sum / TWO32) + high(a, M0) + low(a, M1) + low(b, M0) + add[1];
    s[1] = sum;
    sum = Math.floor(sum / TWO32) + high(a, M1) + high(b, M0) + low(a, M2) + low(b, M1) + low(c, M0) + add[2];
    s[2] = sum;
    s[3] = Math.floor(sum / TWO32) + high(a, M2) + high(b, M1) + high(c, M0) + low(a, M3) + low(b, M2) + low(c, M1) + low(d, M0) + add[3];
  }

  /** The next `n` numbers from 0 to 1, added to a list. */
  next(n, list = []) {
    const { state: s } = this;
    for (; n > 0; n--) {
      let bits = this.kept;
      this.kept = -1;
      if (bits < 0) {
        this.step();
        const x = s[0] ^ s[2], y = s[1] ^ s[3], by = s[3] >>> 26, [from, to] = by & 32 ? [y, x] : [x, y], few = by & 31; // 64 bits turned to the right
        bits = (few ? (from >>> few) | (to << (32 - few)) : from) >>> 0;
        this.kept = (few ? (to >>> few) | (from << (32 - few)) : to) >>> 0;
      }
      list.push((bits >>> 8) / 2 ** 24);
    }
    return list;
  }
}
