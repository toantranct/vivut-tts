/** Fails if a second of speech takes twice the work that it took when this was written. */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { findKernels } from '../src/kernels.js';
import { say, theCore } from './helpers.js';

test('a second of speech is not much more work than its matrix products', async () => {
  // The time is compared with that of 133 million products of 32-bit numbers, which is what the network
  // needs for a second, so the test means the same on every machine, also on a busy one.
  const core = await theCore(), { F, kernels } = await (await findKernels(core.engine.kind)).make(400000), rows = 32, inputs = 160, outputs = 640;
  F.fill(0.01);
  const products = () => {
    const start = performance.now(), times = Math.round(133e6 / (rows * inputs * outputs));
    for (let i = 0; i < times; i++) kernels.dense(0, outputs, 30000, inputs, 40000, 8 * inputs, 200000, 0, rows, inputs, outputs);
    return performance.now() - start;
  };
  const speech = async () => {
    const start = performance.now(), audio = await say(core, 'Đơn hàng số 1234 trị giá 2.500.000 đồng sẽ được giao vào ngày mai, bạn nhớ nghe máy nhé.');
    return (performance.now() - start) / (audio.length / 24000);
  };
  const ratios = [];
  for (let i = 0; i < 12; i++) ratios.push((await speech()) / products());
  const ratio = ratios.sort((a, b) => a - b)[4];
  assert.ok(ratio < 2.6, `${ratio.toFixed(2)} times; it was 1.3 in 16-bit numbers and 1.6 in 32-bit ones`);
  console.log(`# ${ratio.toFixed(2)} times`);
});
