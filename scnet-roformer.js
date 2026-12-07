import FFT from './node_modules/fft.js/lib/fft.js';
import { RATE, STEMS } from './dsp.js';
import { digest, half, loadBrowserModel } from './browser-model.js';

const assets = new URL('./models/scnet-roformer/', import.meta.url);
const SIZE = 4096, HOP = 1024, BINS = 2048, SAMPLES = 352800, FRAMES = 348;
const PAD = SIZE - HOP, PLANE = BINS * FRAMES;
const names = ['vocals', 'bass', 'drums'];
const fft = new FFT(SIZE);
const window = Float64Array.from({ length: SIZE }, (_, i) =>
  0.5 * (1 - Math.cos(2 * Math.PI * (i + 1) / (SIZE + 1))));

async function fetchAsset(name) {
  const response = await fetch(new URL(name, assets), { signal: AbortSignal.timeout(30_000) });
  if (!response.ok) throw new Error('SCNet-RoFormer assets missing. Run scripts/prepare_scnet_roformer.py.');
  return response;
}

export async function loadSCNet(options) {
  const manifest = await fetchAsset('weights.json').then(response => response.json());
  if (manifest.format === 'pytorch-zip-v1') return loadBrowserModel(options, { id: 'scnet-roformer', manifest });
  const graph = await fetchAsset('graph.onnx').then(response => response.arrayBuffer());
  const externalData = [];
  for (const { file, bytes, sha256 } of manifest.files) {
    const data = await fetchAsset(file).then(r => r.arrayBuffer());
    if (data.byteLength !== bytes || await digest(data) !== sha256) throw new Error('SCNet weight checksum mismatch: ' + file);
    const input = new Uint16Array(data), output = new Float32Array(input.length);
    for (let i = 0; i < input.length; i++) output[i] = half[input[i]];
    externalData.push({ path: file, data: new Uint8Array(output.buffer) });
  }
  return { graph, externalData };
}

// Match the upstream zero padding and non-periodic shifted Hann window.
export function analysis(left, right, offset, length) {
  const spec = new Float32Array(4 * PLANE);
  const frame = new Float64Array(SIZE), complex = new Float64Array(2 * SIZE);
  for (const [side, audio] of [left, right].entries()) {
    for (let t = 0; t < FRAMES; t++) {
      const start = t * HOP - PAD;
      for (let i = 0; i < SIZE; i++) {
        const pos = start + i;
        frame[i] = (pos >= 0 && pos < length ? audio[offset + pos] : 0) * window[i];
      }
      fft.realTransform(complex, frame);
      for (let k = 0; k < BINS; k++) {
        const index = k * FRAMES + t + side * 2 * PLANE;
        spec[index] = complex[2 * k];
        spec[index + PLANE] = complex[2 * k + 1];
      }
    }
  }
  return spec;
}

export function synthesis(spec, masks, stem, side, length) {
  const audio = new Float64Array(length), weight = new Float64Array(length);
  const complex = new Float64Array(2 * SIZE), frame = new Float64Array(2 * SIZE);
  const base = side * 2 * PLANE, maskBase = stem * 4 * PLANE;
  for (let t = 0; t < FRAMES; t++) {
    const start = t * HOP - PAD;
    if (start >= length) break;
    for (let k = 0; k < BINS; k++) {
      const index = base + k * FRAMES + t;
      const real = spec[index], imag = spec[index + PLANE];
      const mr = masks[maskBase + index], mi = masks[maskBase + index + PLANE];
      complex[2*k] = real * mr - imag * mi;
      complex[2*k+1] = real * mi + imag * mr;
    }
    complex[1] = complex[SIZE] = complex[SIZE+1] = 0; // real DC, omitted Nyquist
    fft.completeSpectrum(complex);
    fft.inverseTransform(frame, complex);
    for (let i = Math.max(0, -start); i < Math.min(SIZE, length-start); i++) {
      audio[start+i] += frame[2*i] * window[i];
      weight[start+i] += window[i] ** 2;
    }
  }
  for (let i = 0; i < length; i++) audio[i] /= weight[i];
  return audio;
}

export async function separateSCNet({ session, Tensor }, left, right, progress = () => {}) {
  const started = performance.now(), total = left.length, stride = SAMPLES / 2;
  const channels = Array.from({length: STEMS.length * 2}, () => new Float32Array(total));
  const sums = new Float32Array(total);
  let inferenceMs = 0;
  for (let offset = 0; offset < total; offset += stride) {
    const length = Math.min(SAMPLES, total - offset);
    const input = analysis(left, right, offset, length);
    const tensor = new Tensor('float32', input, [1, 4, BINS, FRAMES]);
    let result;
    try {
      const begin = performance.now();
      result = await session.run({ spectrum: tensor });
      const masks = await result.masks.getData();
      inferenceMs += performance.now() - begin;
      if (masks.length !== names.length * input.length) throw new Error('Invalid SCNet mask size');
      const weights = Float32Array.from({length}, (_, i) =>
        offset > 0 && i < stride ? i / stride :
        offset + length < total && i >= stride ? (SAMPLES - i) / stride : 1);
      for (let i = 0; i < length; i++) sums[offset+i] += weights[i];
      for (const [stem, name] of names.entries()) {
        for (let side = 0; side < 2; side++) {
          const samples = synthesis(input, masks, stem, side, length);
          const target = channels[2 * STEMS.indexOf(name) + side];
          for (let i = 0; i < length; i++) target[offset+i] += samples[i] * weights[i];
        }
      }
    } finally {
      tensor.dispose();
      if (result) Object.values(result).forEach(t => t.dispose());
    }
    progress(Math.min(total, offset + stride) / total);
    if (offset + length === total) break;
  }
  for (const name of names) for (let side = 0; side < 2; side++) {
    const channel = channels[2 * STEMS.indexOf(name) + side];
    for (let i = 0; i < total; i++) {
      channel[i] /= sums[i];
      if (!Number.isFinite(channel[i])) throw new Error('SCNet produced a non-finite stem.');
    }
  }
  progress(1);
  return { channels, inferenceMs, elapsedMs: performance.now() - started, audioSeconds: total / RATE };
}
