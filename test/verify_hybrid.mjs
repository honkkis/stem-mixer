import { test } from 'node:test';
import assert from 'node:assert/strict';
import { STEMS } from '../dsp.js';
import { separateSCNet } from '../scnet-roformer.js';
import { combineStems } from '../hybrid.js';

test('SCNet DSP and routing with deterministic mock complex masks', async () => {
  const N = 8193;
  const left = Float32Array.from({ length: N }, (_, i) =>
    Math.sin(2 * Math.PI * i / (N - 1)) ** 2 * Math.sin(i * 0.04));
  const right = Float32Array.from(left, (v, i) => 0.7 * v + 0.1 * Math.sin(i * 0.03) * Math.sin(Math.PI * i / (N - 1)) ** 2);
  class Tensor {
    constructor(type, data, shape) { this.data = data; this.shape = shape; }
    dispose() {}
  }
  const gains = [0.2, 0.3, 0.4];
  const session = {
    async run({ spectrum }) {
      assert.deepEqual(spectrum.shape, [1, 4, 2048, 348]);
      const len = spectrum.data.length, plane = len / 4;
      const masks = new Float32Array(3 * len);
      gains.forEach((g, stem) => {
        masks.fill(g, stem * len, stem * len + plane);
        masks.fill(g, stem * len + 2 * plane, stem * len + 3 * plane);
      });
      return { masks: { getData: async () => masks, dispose() {} } };
    },
  };
  const result = await separateSCNet({ session, Tensor }, left, right);
  for (const [stem, name] of ['vocals','bass','drums'].entries()) {
    for (const [side, mix] of [left, right].entries()) {
      const actual = result.channels[2 * STEMS.indexOf(name) + side];
      let peak = 0;
      for (let i = 0; i < N; i++) peak = Math.max(peak, Math.abs(actual[i] - gains[stem] * mix[i]));
      assert.ok(peak < 1e-5, name + ' error: ' + peak);
    }
  }
});

test('Hybrid selects five independent estimates and preserves the stereo mixture', () => {
  const left = Float32Array.of(1, -0.5), right = Float32Array.of(-0.2, 0.8);
  const sc = Array.from({ length: 12 }, (_, i) => Float32Array.of(i * 0.03, -i * 0.04));
  const mega = Array.from({ length: 12 }, (_, i) => Float32Array.of(-i * 0.02, i * 0.01));
  const result = combineStems(left, right, sc, mega);
  for (const [i, name] of STEMS.entries()) {
    if (name === 'other') continue;
    const source = ['guitar','piano'].includes(name) ? mega : sc;
    assert.equal(result[2*i], source[2*i]);
    assert.equal(result[2*i+1], source[2*i+1]);
  }
  for (const [side, mix] of [left, right].entries()) {
    for (let i = 0; i < mix.length; i++) {
      const sum = result.filter((_, k) => k % 2 === side).reduce((a, ch) => a + ch[i], 0);
      assert.ok(Math.abs(sum - mix[i]) < 1e-6);
    }
  }
});
