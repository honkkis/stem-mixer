import { RATE } from './dsp.js';
import { mixNormalizationGain } from './mix-normalization.js?v=02';
import { openSession, separate } from './inference.js?v=02';

let active;
let activeKey;
let pendingFile;
let working = false;

const modelLoading = {
  report: detail => postMessage({ type: 'model-download', ...detail }),
  importFile(source, message) {
    return new Promise(resolve => {
      pendingFile = resolve;
      postMessage({ type: 'checkpoint-file', source, message });
    });
  },
};

async function sessionFor(mode, model) {
  const key = `${model}:${mode}`;
  if (activeKey !== key) {
    await active?.session?.release();
    active = undefined;
    activeKey = undefined;
    active = await openSession(mode, model, modelLoading);
    activeKey = key;
  }
  return active;
}

function stats(results, key) {
  const times = results.map(result => result[key]).sort((a, b) => a - b);
  return { samplesMs: times, medianMs: times[Math.floor(times.length / 2)] };
}

async function run(active, left, right, progress = () => {}) {
  if (active.modelId === 'hybrid') {
    const { separateHybrid } = await import('./hybrid.js');
    return separateHybrid(active, left, right, progress);
  }
  if (active.modelId === 'mega53') {
    const { separateMega53 } = await import('./mega53.js');
    return separateMega53(active, left, right, progress);
  }
  return separate(active, left, right, progress);
}

async function benchmark(mode, model, left, right) {
  const active = await sessionFor(mode, model);
  const { adapterInfo, setupMs, wasmThreads } = active;
  const { elapsedMs: warmupMs } = await run(active, left, right);
  const trials = [];
  for (let i = 0; i < 3; i++) {
    const { inferenceMs, elapsedMs } = await run(active, left, right);
    trials.push({ inferenceMs, elapsedMs });
  }
  const endToEnd = stats(trials, 'elapsedMs');
  postMessage({ type: 'benchmark-mode', report: {
    mode, model, setupMs, adapterInfo, wasmThreads, warmupMs,
    inference: stats(trials, 'inferenceMs'), endToEnd,
    realtimeFactor: endToEnd.medianMs / 1000 / (left.length / RATE),
  } });
}

self.onmessage = async ({ data: { mode, model = 'htdemucs', left, right, action, file } }) => {
  if (action === 'checkpoint-file') {
    const resolve = pendingFile;
    pendingFile = undefined;
    resolve?.(file);
    return;
  }
  if (working) return;
  working = true;
  try {
    if (action === 'benchmark') {
      await benchmark(mode, model, left, right);
      return;
    }
    postMessage({ type: 'status', message: 'Loading model…' });
    const active = await sessionFor(mode, model);
    if (model !== 'hybrid') postMessage({ type: 'progress', fraction: 0 });
    const { channels, ...timing } = await run(active, left, right, (fraction, label, gpuPhase) => {
      postMessage({ type: 'progress', fraction, label, gpuPhase });
    });
    postMessage({ type: 'status', message: 'Normalizing full mix…' });
    const mixGain = mixNormalizationGain(channels);
    postMessage({ type: 'result', channels, timing, mixGain }, channels.map(channel => channel.buffer));
  } catch (error) {
    const message = typeof error === 'number'
      ? `${mode} failed in ONNX Runtime (code ${error}).` : String(error);
    postMessage({ type: 'error', message });
  } finally {
    working = false;
  }
};
