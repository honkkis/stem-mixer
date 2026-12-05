import FFT from './node_modules/fft.js/lib/fft.js';
import { RATE, STEMS } from './dsp.js';
import { digest, half, loadBrowserModel } from './browser-model.js';

const assetsFor = id => new URL(`./models/${id}/`, import.meta.url);
const SIZE = 2048;
const HOP = 512;
const BINS = SIZE / 2 + 1;
const SAMPLES = 131072;
const FRAMES = SAMPLES / HOP + 1;
const FEATURES = 4 * BINS;
const OUTPUTS = ['drums', 'bass', 'vocals', 'guitar', 'piano'].map(name => STEMS.indexOf(name) * 2);
const OTHER = STEMS.indexOf('other') * 2;
const fft = new FFT(SIZE);
const window = Float64Array.from({ length: SIZE }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / SIZE));

async function fetchAsset(name, id) {
  const response = await fetch(new URL(name, assetsFor(id)));
  if (!response.ok) throw new Error('Mega 53 model assets are missing. Run scripts/prepare_mega53.py.');
  return response;
}

export async function loadMega53(id = 'mega53', options) {
  const manifest = await fetchAsset('weights.json', id).then(response => response.json());
  if (manifest.format === 'pytorch-zip-v1') return loadBrowserModel(options, { id, manifest });
  const graph = await fetchAsset('graph.onnx', id).then(response => response.arrayBuffer());
  const externalData = [];
  for (const { file, bytes, sha256 } of manifest.files) {
    const data = await fetchAsset(file, id).then(response => response.arrayBuffer());
    if (data.byteLength !== bytes || await digest(data) !== sha256) {
      throw new Error(`Mega 53 weight checksum mismatch: ${file}.`);
    }
    const input = new Uint16Array(data);
    const output = new Float32Array(input.length);
    for (let i = 0; i < input.length; i++) output[i] = half[input[i]];
    externalData.push({ path: file, data: new Uint8Array(output.buffer) });
  }
  return { graph, externalData };
}

function reflect(index) {
  if (index < 0) return -index;
  if (index >= SAMPLES) return 2 * SAMPLES - 2 - index;
  return index;
}

function analysis(left, right, offset) {
  const input = new Float32Array(FRAMES * FEATURES);
  const frame = new Float64Array(SIZE);
  const complex = new Float64Array(2 * SIZE);
  for (const [channel, audio] of [left, right].entries()) {
    for (let t = 0; t < FRAMES; t++) {
      const start = t * HOP - SIZE / 2;
      for (let i = 0; i < SIZE; i++) {
        frame[i] = (audio[offset + reflect(start + i)] ?? 0) * window[i];
      }
      fft.realTransform(complex, frame);
      for (let k = 0; k < BINS; k++) {
        const bin = t * FEATURES + 4 * k + 2 * channel;
        input[bin] = complex[2 * k];
        input[bin + 1] = complex[2 * k + 1];
      }
    }
  }
  return input;
}

function synthesis(input, mask, channel, length) {
  const audio = new Float64Array(length);
  const weight = new Float64Array(length);
  const complex = new Float64Array(2 * SIZE);
  const frame = new Float64Array(2 * SIZE);
  for (let t = 0; t < FRAMES; t++) {
    const start = t * HOP - SIZE / 2;
    if (start >= length) break;
    for (let k = 1; k < BINS; k++) {
      const bin = t * FEATURES + 4 * k + 2 * channel;
      const real = input[bin], imag = input[bin + 1];
      complex[2 * k] = real * mask[bin] - imag * mask[bin + 1];
      complex[2 * k + 1] = real * mask[bin + 1] + imag * mask[bin];
    }
    complex[SIZE + 1] = 0;
    fft.completeSpectrum(complex);
    fft.inverseTransform(frame, complex);
    for (let i = Math.max(0, -start); i < Math.min(SIZE, length - start); i++) {
      audio[start + i] += frame[2 * i] * window[i];
      weight[start + i] += window[i] ** 2;
    }
  }
  for (let i = 0; i < length; i++) audio[i] /= weight[i];
  return audio;
}

export async function separateMega53({ session, Tensor, modelId }, left, right, progress) {
  const outputs = modelId === 'mega53-gp' ? ['guitar', 'piano'].map(name => STEMS.indexOf(name) * 2) : OUTPUTS;
  const started = performance.now();
  const total = left.length;
  const channels = Array.from({ length: 2 * STEMS.length }, () => new Float32Array(total));
  const sums = new Float32Array(total);
  const stride = SAMPLES / 2;
  let inferenceMs = 0;
  for (let offset = 0; offset < total; offset += stride) {
    const length = Math.min(SAMPLES, total - offset);
    const input = analysis(left, right, offset);
    const spectrum = new Tensor('float32', input, [1, FRAMES, FEATURES]);
    let masks;
    try {
      const begin = performance.now();
      ({ masks } = await session.run({ spectrum }));
      const data = await masks.getData();
      inferenceMs += performance.now() - begin;
      const weights = Float32Array.from({ length }, (_, i) => {
        if (offset > 0 && i < stride) return i / stride;
        if (offset + length < total && i >= stride) return (SAMPLES - i) / stride;
        return 1;
      });
      for (let i = 0; i < length; i++) sums[offset + i] += weights[i];
      for (let stem = 0; stem < outputs.length; stem++) {
        const mask = data.subarray(stem * input.length, (stem + 1) * input.length);
        for (let side = 0; side < 2; side++) {
          const samples = synthesis(input, mask, side, length);
          const target = channels[outputs[stem] + side];
          for (let i = 0; i < length; i++) target[offset + i] += samples[i] * weights[i];
        }
      }
    } finally {
      spectrum.dispose();
      masks?.dispose();
    }
    progress(Math.min(total, offset + stride) / total);
    if (offset + length === total) break;
  }
  for (let side = 0; side < 2; side++) {
    const original = side === 0 ? left : right;
    for (let i = 0; i < total; i++) {
      let remaining = original[i];
      for (const output of outputs) {
        const samples = channels[output + side];
        samples[i] /= sums[i];
        if (!Number.isFinite(samples[i])) throw new Error('Mega 53 produced a non-finite stem.');
        remaining -= samples[i];
      }
      channels[OTHER + side][i] = remaining;
    }
  }
  return { channels, inferenceMs, elapsedMs: performance.now() - started, audioSeconds: total / RATE };
}
