const assets = new URL('./models/browser/', import.meta.url);

async function get(url) {
  const response = await fetch(url, { credentials: 'omit' });
  if (!response.ok) throw new Error(`Model download failed (HTTP ${response.status}).`);
  return response;
}

export async function digest(bytes) {
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return Array.from(hash, byte => byte.toString(16).padStart(2, '0')).join('');
}

export const half = Float32Array.from({ length: 65536 }, (_, word) => {
  const sign = word & 0x8000 ? -1 : 1;
  const exp = (word >>> 10) & 31;
  const fraction = word & 1023;
  if (exp === 31) return fraction ? NaN : sign * Infinity;
  return exp ? sign * (1024 + fraction) * 2 ** (exp - 25) : sign * fraction * 2 ** -24;
});

function copyTensor(input, output, offset, tensor) {
  const { shape, axes, scales, repeat = 1 } = tensor;
  if (!axes) {
    for (let index = 0; index < input.length; index++) output[offset + index] = half[input[index]];
    return;
  }
  const strides = Array(shape.length);
  let stride = 1;
  for (let axis = shape.length - 1; axis >= 0; axis--) {
    strides[axis] = stride;
    stride *= shape[axis];
  }
  for (let index = 0; index < input.length; index++) {
    let remaining = index;
    let source = 0;
    for (let dim = axes.length - 1; dim >= 0; dim--) {
      const axis = axes[dim];
      source += (remaining % shape[axis]) * strides[axis];
      remaining = Math.floor(remaining / shape[axis]);
    }
    let value = half[input[source]];
    if (scales) {
      for (const scale of scales) value = Math.fround(value * Math.fround(scale));
    }
    const start = offset + index * repeat;
    output.fill(value, start, start + repeat);
  }
}

export async function loadBrowserModel() {
  const [manifest, graph] = await Promise.all([
    get(new URL('weights.json', assets)).then(response => response.json()),
    get(new URL('graph.onnx.gz', assets)).then(response => {
      const graph = response.body.pipeThrough(new DecompressionStream('gzip'));
      return new Response(graph).arrayBuffer();
    }),
  ]);
  let checkpoint;
  try {
    checkpoint = await get(manifest.url).then(response => response.arrayBuffer());
  } catch (error) {
    throw new Error('Could not download the pretrained weights from Hugging Face.', { cause: error });
  }
  if (checkpoint.byteLength !== manifest.bytes || await digest(checkpoint) !== manifest.sha256) {
    throw new Error('Pretrained weight checksum mismatch.');
  }
  const headerSize = Number(new DataView(checkpoint).getBigUint64(0, true));
  const payload = 8 + headerSize;
  if (payload > checkpoint.byteLength || payload % 2) throw new Error('Invalid safetensors header.');
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(checkpoint, 8, headerSize)));
  const output = new Float32Array(manifest.externalBytes / 4);
  let offset = 0;
  for (const tensor of manifest.tensors) {
    const entry = header[tensor.name];
    const length = tensor.shape.reduce((size, dimension) => size * dimension, 1);
    if (entry?.dtype !== 'F16') throw new Error(`Unexpected checkpoint tensor ${tensor.name}.`);
    const [start, end] = entry.data_offsets;
    const sourceBytes = entry.shape.reduce((size, dimension) => size * dimension, 2);
    const slice = tensor.start * 2;
    const expanded = length * (tensor.repeat ?? 1);
    if (start < 0 || start % 2 || end - start !== sourceBytes || slice < 0 ||
        slice + length * 2 > sourceBytes || payload + end > checkpoint.byteLength ||
        offset + expanded > output.length) {
      throw new Error(`Invalid checkpoint range for ${tensor.name}.`);
    }
    copyTensor(new Uint16Array(checkpoint, payload + start + slice, length), output, offset, tensor);
    offset += expanded;
  }
  if (offset !== output.length || await digest(output) !== manifest.externalSha256) {
    throw new Error('Assembled FP32 model checksum mismatch.');
  }
  return { graph, externalData: [{ path: manifest.external, data: new Uint8Array(output.buffer) }] };
}
