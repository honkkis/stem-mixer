import { RATE, STEMS } from './dsp.js';
import { openSession } from './inference.js';
import { separateSCNet } from './scnet-roformer.js';
import { separateMega53 } from './mega53.js';

export function combineStems(left, right, sc, mega) {
  const channels = STEMS.flatMap((name, index) => {
    if (name === 'other') return [new Float32Array(left.length), new Float32Array(left.length)];
    const source = name === 'guitar' || name === 'piano' ? mega : sc;
    return source.slice(2 * index, 2 * index + 2);
  });
  const other = STEMS.indexOf('other') * 2;
  for (let side = 0; side < 2; side++) {
    const mix = side ? right : left;
    for (let i = 0; i < mix.length; i++) {
      let remaining = mix[i];
      for (let k = side; k < channels.length; k += 2) {
        if (k !== other + side) remaining -= channels[k][i];
      }
      if (!Number.isFinite(remaining)) throw new Error('Hybrid separator produced a non-finite residual.');
      channels[other + side][i] = remaining;
    }
  }
  return channels;
}

export async function separateHybrid({ mode, modelLoading }, left, right, progress = () => {}) {
  const started = performance.now();
  // Sequential sessions: never hold both models' GPU weights/activations at once.
  async function component(id, label, run, start) {
    try {
      const loading = modelLoading && {
        ...modelLoading,
        report(detail) {
          if (detail.phase === 'initialize') progress(start, `Initializing ${label}`, detail.gpuPhase);
          else modelLoading.report(detail);
        },
      };
      progress(start, `Loading ${label}`, 'idle');
      const active = await openSession(mode, id, loading);
      try {
        progress(start, label, 'inference');
        return await run(active, left, right, fraction => progress(start + 0.5 * fraction, label, 'inference'));
      } finally {
        await active.session.release();
      }
    } catch (error) {
      const detail = typeof error === 'number' ? `ONNX Runtime code ${error}` : error?.message ?? String(error);
      throw new Error(`${label} failed on ${mode}. ${detail}`, { cause: error });
    }
  }
  const sc = await component('scnet-roformer', 'SCNet-RoFormer', separateSCNet, 0);
  const mega = await component('mega53-gp', 'Mega 53 guitar and piano', separateMega53, 0.5);
  const channels = combineStems(left, right, sc.channels, mega.channels);
  progress(1, 'Combining stems');
  return { channels, inferenceMs: sc.inferenceMs + mega.inferenceMs,
    elapsedMs: performance.now() - started, audioSeconds: left.length / RATE };
}
