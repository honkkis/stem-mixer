import FFT from './node_modules/fft.js/lib/fft.js'; // Server exposes an ESM wrapper for fft.js.

export const RATE = 44100;
export const SEGMENT = 343980;
export const STEMS = ['drums', 'bass', 'other', 'vocals', 'guitar', 'piano'];
export const HOP = 1024;
export const BINS = 2048;
export const FRAMES = Math.ceil(SEGMENT / HOP);

const SIZE = 2 * BINS;
const PAD = 3 * HOP / 2;
const FFT_SCALE = Math.sqrt(SIZE);
const PLANE = BINS * FRAMES;
const fft = new FFT(SIZE);
const window = Float64Array.from({ length: SIZE }, (_, n) => 0.5 - 0.5 * Math.cos(2 * Math.PI * n / SIZE));

// These are the kept frames of Demucs' centered STFT, after its outer reflect pad.
export function spectrum(mix) {
  const frame = new Float64Array(SIZE);
  const complex = new Float64Array(2 * SIZE);
  const output = new Float32Array(4 * PLANE);
  for (let channel = 0; channel < 2; channel++) {
    const offset = channel * SEGMENT;
    for (let t = 0; t < FRAMES; t++) {
      const start = t * HOP - PAD;
      for (let n = 0; n < SIZE; n++) {
        const sample = start + n;
        const reflected = sample < 0 ? -sample : Math.min(sample, 2 * SEGMENT - 2 - sample);
        frame[n] = mix[offset + reflected] * window[n];
      }
      fft.realTransform(complex, frame);
      for (let k = 0; k < BINS; k++) {
        const index = channel * 2 * PLANE + k * FRAMES + t;
        output[index] = complex[2 * k] / FFT_SCALE;
        output[index + PLANE] = complex[2 * k + 1] / FFT_SCALE;
      }
    }
  }
  return output;
}

const squaredWindow = Float64Array.from(window, value => value * value);
const envelope = Float64Array.from({ length: SEGMENT }, (_, index) => {
  const position = index + PAD;
  let sum = 0;
  // Include the zero-valued frames that Demucs restores before iSTFT.
  for (let frame = Math.floor((position + SIZE / 2) / HOP) - 3;
    frame <= Math.floor((position + SIZE / 2) / HOP); frame++) {
    sum += squaredWindow[position + SIZE / 2 - frame * HOP];
  }
  return FFT_SCALE / sum;
});

export function accumulate(stems, time, spec, offset, length, leftPad, weights) {
  const complex = new Float64Array(2 * SIZE);
  const frame = new Float64Array(2 * SIZE);
  const signal = new Float64Array(SEGMENT);
  const firstFrame = Math.max(0, Math.floor((leftPad + PAD - SIZE) / HOP) + 1);
  const endFrame = Math.min(FRAMES, Math.ceil((leftPad + length + PAD) / HOP));
  for (let channel = 0; channel < STEMS.length * 2; channel++) {
    signal.fill(0);
    const base = channel * 2 * PLANE;
    for (let t = firstFrame; t < endFrame; t++) {
      for (let k = 0; k < BINS; k++) {
        const index = base + k * FRAMES + t;
        complex[2 * k] = spec[index];
        complex[2 * k + 1] = spec[index + PLANE];
      }
      fft.completeSpectrum(complex);
      fft.inverseTransform(frame, complex);
      const start = t * HOP - PAD;
      const first = Math.max(0, leftPad - start);
      const last = Math.min(SIZE, leftPad + length - start);
      for (let n = first; n < last; n++) {
        signal[start + n] += frame[2 * n] * window[n];
      }
    }
    for (let n = 0; n < length; n++) {
      const i = leftPad + n;
      const sample = time[channel * SEGMENT + i] + signal[i] * envelope[i];
      stems[channel][offset + n] += sample * weights[n];
    }
  }
}

export function prepareMix(left, right) {
  if (left.length === 0 || left.length !== right.length) throw new Error('Invalid stereo audio.');
  let sum = 0;
  let squared = 0;
  for (let i = 0; i < left.length; i++) {
    const mono = (left[i] + right[i]) / 2;
    sum += mono;
    squared += mono * mono;
  }
  const mean = sum / left.length;
  const std = Math.sqrt(Math.max(0, (squared - sum * mean) / Math.max(1, left.length - 1)));
  const scale = std > 1e-8 ? std : 1;
  return { mean, scale };
}

export function windowMix(left, right, offset, length, mean, scale) {
  const leftPad = Math.floor((SEGMENT - length) / 2);
  const start = offset - leftPad;
  const mix = new Float32Array(2 * SEGMENT);
  const min = Math.max(0, -start);
  const max = Math.min(SEGMENT, left.length - start);
  for (let n = min; n < max; n++) {
    mix[n] = (left[start + n] - mean) / scale;
    mix[n + SEGMENT] = (right[start + n] - mean) / scale;
  }
  return { mix, leftPad };
}

export function weightsForSegment() {
  return Float32Array.from({ length: SEGMENT }, (_, i) => Math.min(i + 1, SEGMENT - i) / (SEGMENT / 2));
}
