import { digest, loadCheckpoint } from './checkpoint-cache.js';
import { readPyTorchCheckpoint } from './checkpoint-pytorch.js';

export { digest };

export const half = Float32Array.from({ length: 65536 }, (_, word) => {
  const sign = word & 0x8000 ? -1 : 1;
  const exp = (word >>> 10) & 31;
  const fraction = word & 1023;
  if (exp === 31) return fraction ? NaN : sign * Infinity;
  return exp ? sign * (1024 + fraction) * 2 ** (exp - 25) : sign * fraction * 2 ** -24;
});

const MAX_ELEMENTS = 128 * 1024 ** 2;
const littleEndian = new Uint8Array(Uint16Array.of(1).buffer)[0] === 1;
const integer = (value, max) => Number.isSafeInteger(value) && value >= 0 && value <= max;

function elements(shape) {
  if (!Array.isArray(shape) || shape.length > 8 || shape.some(size => !integer(size, MAX_ELEMENTS) || !size)) {
    throw new Error('Invalid checkpoint tensor shape.');
  }
  const length = shape.reduce((size, dim) => size * dim, 1);
  if (!integer(length, MAX_ELEMENTS)) throw new Error('Checkpoint tensor is too large.');
  return length;
}

function readSafetensors(checkpoint) {
  if (checkpoint.byteLength < 8) throw new Error('Invalid SafeTensors file.');
  const view = new DataView(checkpoint);
  const headerSize = Number(view.getBigUint64(0, true));
  const payload = 8 + headerSize;
  if (headerSize > 1024 * 1024 || payload > checkpoint.byteLength) throw new Error('Invalid SafeTensors header.');
  const header = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(new Uint8Array(checkpoint, 8, headerSize)));
  return { get(name) {
    const entry = Object.hasOwn(header, name) ? header[name] : null;
    if (entry?.dtype !== 'F16' || !Array.isArray(entry.data_offsets) || entry.data_offsets.length !== 2) {
      throw new Error(`Unexpected SafeTensors tensor ${name}.`);
    }
    const [start, end] = entry.data_offsets;
    const length = elements(entry.shape);
    const max = checkpoint.byteLength - payload;
    if (!integer(start, max) || !integer(end, max) || start % 2 || end - start !== length * 2) {
      throw new Error(`Invalid SafeTensors range for ${name}.`);
    }
    return { shape: entry.shape, length, word: index => view.getUint16(payload + start + index * 2, true) };
  } };
}

function copyTensor(input, output, offset, recipe) {
  const { shape, axes, scales, repeat = 1, start = 0 } = recipe;
  const length = elements(shape);
  if (!input || !integer(start, input.length) || length > input.length - start ||
      !integer(repeat, MAX_ELEMENTS) || !repeat || length * repeat > output.length - offset ||
      (axes && (!Array.isArray(axes) || axes.length !== shape.length || new Set(axes).size !== axes.length ||
        axes.some(axis => !integer(axis, shape.length - 1)))) ||
      (scales && (!Array.isArray(scales) || scales.length > 4 || !scales.every(Number.isFinite)))) {
    throw new Error(`Invalid checkpoint mapping for ${recipe.name}.`);
  }
  if (!axes && !scales && repeat === 1) {
    for (let index = 0; index < length; index++) output[offset + index] = half[input.word(start + index)];
    return length;
  }
  const order = axes ?? shape.map((_, i) => i);
  const strides = Array(shape.length);
  let stride = 1;
  for (let axis = shape.length - 1; axis >= 0; axis--) {
    strides[axis] = stride;
    stride *= shape[axis];
  }
  for (let index = 0; index < length; index++) {
    let remaining = index, source = start;
    for (let dim = order.length - 1; dim >= 0; dim--) {
      const axis = order[dim];
      source += (remaining % shape[axis]) * strides[axis];
      remaining = Math.floor(remaining / shape[axis]);
    }
    let value = half[input.word(source)];
    if (scales) {
      for (const scale of scales) value = Math.fround(value * Math.fround(scale));
    }
    const first = offset + index * repeat;
    output.fill(value, first, first + repeat);
  }
  return length * repeat;
}

export async function reconstructModel(manifest, options = {}) {
  if (!littleEndian || !integer(manifest.externalBytes, MAX_ELEMENTS * 4) || !manifest.externalBytes ||
      manifest.externalBytes % 4 || manifest.external !== 'checkpoint.bin' ||
      !Array.isArray(manifest.tensors) || manifest.tensors.length > 8192) {
    throw new Error('Invalid external model manifest.');
  }
  if (!manifest.format && manifest.url) {
    manifest = { ...manifest, format: 'safetensors-v1', checkpoint: {
      url: manifest.url, bytes: manifest.bytes, sha256: manifest.sha256,
      label: 'HTDemucs 6s', filename: '5c90dfd2.safetensors',
    } };
  }
  const pytorch = manifest.format === 'pytorch-zip-v1';
  if (!pytorch && manifest.format !== 'safetensors-v1') throw new Error('Unsupported checkpoint format.');
  const sources = pytorch ? Object.entries(manifest.checkpoints ?? {}) : [['htdemucs', manifest.checkpoint]];
  if (!sources.length || sources.length > 5) throw new Error('Invalid checkpoint source list.');
  const plans = new Map(sources.map(([id]) => [id, []]));
  let offset = 0;
  for (const recipe of manifest.tensors) {
    const id = pytorch ? recipe.source : 'htdemucs';
    const list = plans.get(id);
    if (!list) throw new Error('Unknown source in checkpoint mapping.');
    list.push({ recipe, offset });
    const repeat = recipe.repeat ?? 1;
    if (!integer(repeat, MAX_ELEMENTS) || !repeat) throw new Error('Invalid checkpoint repetition.');
    offset += elements(recipe.shape) * repeat;
    if (offset > manifest.externalBytes / 4) throw new Error('Checkpoint mapping exceeds the model buffer.');
  }
  if (offset !== manifest.externalBytes / 4) throw new Error('Incomplete checkpoint mapping.');
  const output = new Float32Array(offset);
  for (const [id, source] of sources) {
    const buffer = await loadCheckpoint(source, options);
    options.report?.({ message: `Reconstructing from ${source.label}…` });
    const state = pytorch ? readPyTorchCheckpoint(buffer) : readSafetensors(buffer);
    for (const { recipe, offset: first } of plans.get(id)) {
      const view = state.get(recipe.name);
      if (pytorch && (!view || view.shape.length !== recipe.shape.length ||
          view.shape.some((dim, i) => dim !== recipe.shape[i]))) {
        throw new Error(`Unexpected PyTorch tensor shape for ${recipe.name}.`);
      }
      copyTensor(view, output, first, recipe);
    }
  }
  if (await digest(output) !== manifest.externalSha256) throw new Error('Assembled FP32 model checksum mismatch.');
  return [{ path: manifest.external, data: new Uint8Array(output.buffer) }];
}

export async function loadBrowserModel(options = {}, { id = 'browser', manifest } = {}) {
  const assets = new URL(`./models/${id}/`, import.meta.url);
  async function get(name) {
    const timeout = AbortSignal.timeout(30_000);
    const signal = options.signal ? AbortSignal.any([options.signal, timeout]) : timeout;
    const response = await fetch(new URL(name, assets), { credentials: 'same-origin', signal });
    if (!response.ok) throw new Error(`Model assets unavailable (HTTP ${response.status}).`);
    return response;
  }
  manifest ??= await get('weights.json').then(response => response.json());
  if (manifest.format && !/^[a-f0-9]{64}$/.test(manifest.graphSha256)) {
    throw new Error('Invalid model graph checksum.');
  }
  const compressed = await get('graph.onnx.gz').then(response => response.arrayBuffer());
  if (manifest.graphSha256 && await digest(compressed) !== manifest.graphSha256) {
    throw new Error('Model graph checksum mismatch.');
  }
  const graph = await new Response(
    new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip')),
  ).arrayBuffer();
  const externalData = await reconstructModel(manifest, options);
  return { graph, externalData };
}
