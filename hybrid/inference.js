import { RATE, SEGMENT, STEMS, BINS, FRAMES, spectrum, accumulate, prepareMix,
  windowMix, weightsForSegment } from './dsp.js';

import { browserWeights } from './model-source.js';

const SPEC_IN = 'spectrum';
const TIME_OUT = 'time';
const SPEC_OUT = 'stft';
const WASM_THREADS = globalThis.crossOriginIsolated ? Math.min(navigator.hardwareConcurrency || 1, 4) : 1;
const dist = new URL('./node_modules/onnxruntime-web/dist/', import.meta.url).href;
const modes = new Set(['webgpu-fp32', 'webgpu-fp16', 'wasm', 'native']);

export async function openSession(mode, modelId = 'htdemucs', modelLoading) {
  if (!['htdemucs', 'mega53', 'mega53-gp', 'scnet-roformer', 'hybrid'].includes(modelId)) throw new Error('Unknown separation model.');
  const mega = modelId === 'mega53' || modelId === 'mega53-gp';
  if (modelId !== 'htdemucs' && !['webgpu-fp32', 'wasm'].includes(mode)) throw new Error('This model requires an FP32 browser backend.');
  if (!modes.has(mode)) throw new Error('Unknown inference mode.');
  if (browserWeights && (mode === 'native' || mode === 'webgpu-fp16')) {
    throw new Error('This static build supports WebGPU FP32 and WASM FP32.');
  }
  if (mode === 'native') return openNativeSession();
  const gpu = mode !== 'wasm';
  let adapterInfo = null;
  let adapter;
  if (gpu) {
    modelLoading?.report({ message: 'Checking WebGPU adapter…', gpuPhase: 'startup' });
    adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('WebGPU adapter unavailable in this browser.');
    if (mode === 'webgpu-fp16' && !adapter.features.has('shader-f16')) {
      throw new Error('The WebGPU adapter does not expose shader-f16.');
    }
    const { vendor, architecture, device, description, isFallbackAdapter } = adapter.info;
    adapterInfo = { vendor, architecture, device, description, isFallbackAdapter };
  }
  // Hybrid opens and releases one component at a time in the worker.
  if (modelId === 'hybrid') {
    if (gpu) modelLoading?.report({ message: 'WebGPU adapter ready.', gpuPhase: 'idle' });
    return { modelId, mode, modelLoading, adapterInfo, setupMs: 0, wasmThreads: WASM_THREADS };
  }
  const ort = gpu
    ? await import('./node_modules/onnxruntime-web/dist/ort.webgpu.min.mjs')
    : await import('./node_modules/onnxruntime-web/dist/ort.wasm.min.mjs');
  ort.env.wasm.wasmPaths = dist;
  ort.env.wasm.numThreads = WASM_THREADS;
  if (adapter && !ort.env.webgpu.device) ort.env.webgpu.adapter = adapter;
  if (gpu) modelLoading?.report({ message: 'Loading model files…', gpuPhase: 'idle' });
  const precision = mode === 'webgpu-fp16' ? 'fp16' : 'fp32';
  const model = new URL(`./models/htdemucs-${precision}.onnx`, import.meta.url);
  const started = performance.now();
  let graph, externalData;
  if (mega) {
    const { loadMega53 } = await import('./mega53.js');
    ({ graph, externalData } = await loadMega53(modelId, modelLoading));
  } else if (modelId === 'scnet-roformer') {
    const { loadSCNet } = await import('./scnet-roformer.js');
    ({ graph, externalData } = await loadSCNet(modelLoading));
  } else if (browserWeights) {
    const { loadBrowserModel } = await import('./browser-model.js');
    ({ graph, externalData } = await loadBrowserModel(modelLoading));
  } else {
    const response = await fetch(model);
    if (!response.ok) throw new Error('Model file unavailable. Run scripts/prepare.py first.');
    graph = await response.arrayBuffer();
  }
  modelLoading?.report({ message: 'Initializing inference…', phase: 'initialize', gpuPhase: gpu ? 'startup' : undefined });
  const session = await ort.InferenceSession.create(graph, {
    ...(externalData && { externalData }),
    executionProviders: [gpu ? 'webgpu' : 'wasm'],
    graphOptimizationLevel: 'all',
    enableMemPattern: !gpu,
  });
  return { modelId, session, Tensor: ort.Tensor, setupMs: performance.now() - started, adapterInfo, wasmThreads: WASM_THREADS };
}

async function openNativeSession() {
  const started = performance.now();
  if (!(await fetch('/native/status')).ok) {
    throw new Error('Native CPU needs the optional Python ONNX Runtime dependencies.');
  }
  const timeFloats = STEMS.length * 2 * SEGMENT;
  const specFloats = STEMS.length * 4 * BINS * FRAMES;
  return {
    setupMs: performance.now() - started,
    async infer(mix, spec) {
      const response = await fetch('/native/infer', {
        method: 'POST',
        headers: { 'Content-Type': 'application/octet-stream' },
        body: new Blob([mix, spec]),
      });
      if (!response.ok) throw new Error(`Native inference failed (HTTP ${response.status}).`);
      const data = new Float32Array(await response.arrayBuffer());
      if (data.length !== timeFloats + specFloats) throw new Error('Invalid native output size.');
      return [data.subarray(0, timeFloats), data.subarray(timeFloats)];
    },
  };
}

export async function separate({ session, Tensor, infer }, left, right, progress = () => {}) {
  const started = performance.now();
  const { mean, scale } = prepareMix(left, right);
  const total = left.length;
  const channels = Array.from({ length: STEMS.length * 2 }, () => new Float32Array(total));
  const sumWeights = new Float32Array(total);
  const weights = weightsForSegment();
  const stride = Math.floor(0.75 * SEGMENT);
  let inferenceMs = 0;
  for (let offset = 0; offset < total; offset += stride) {
    const length = Math.min(total - offset, SEGMENT);
    const { mix, leftPad } = windowMix(left, right, offset, length, mean, scale);
    const specInput = spectrum(mix);
    const begin = performance.now();
    if (infer) {
      const [time, spec] = await infer(mix, specInput);
      inferenceMs += performance.now() - begin;
      accumulate(channels, time, spec, offset, length, leftPad, weights);
    } else {
      const mixTensor = new Tensor('float32', mix, [1, 2, SEGMENT]);
      const specTensor = new Tensor('float32', specInput, [1, 4, BINS, FRAMES]);
      let result;
      try {
        result = await session.run({ mix: mixTensor, [SPEC_IN]: specTensor });
        const [time, spec] = await Promise.all([result[TIME_OUT].getData(), result[SPEC_OUT].getData()]);
        inferenceMs += performance.now() - begin;
        accumulate(channels, time, spec, offset, length, leftPad, weights);
      } finally {
        mixTensor.dispose();
        specTensor.dispose();
        if (result) Object.values(result).forEach(tensor => tensor.dispose());
      }
    }
    for (let i = 0; i < length; i++) sumWeights[offset + i] += weights[i];
    progress(Math.min(total, offset + stride) / total);
  }
  for (const channel of channels) {
    for (let i = 0; i < total; i++) {
      channel[i] = channel[i] / sumWeights[i] * scale + mean;
      if (!Number.isFinite(channel[i])) throw new Error('Inference produced a non-finite stem.');
    }
  }
  return { channels, inferenceMs, elapsedMs: performance.now() - started, audioSeconds: total / RATE };
}
