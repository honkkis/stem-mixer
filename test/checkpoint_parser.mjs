import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Buffer } from 'node:buffer';
import { half } from '../browser-model.js';
import { readPyTorchCheckpoint } from '../checkpoint-pytorch.js';

function zip(entries) {
  const members = [], directory = [];
  let offset = 0;
  for (const [path, data] of Object.entries(entries)) {
    const name = Buffer.from('archive/' + path);
    const local = Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt32LE(data.length, 18);
    local.writeUInt32LE(data.length, 22);
    local.writeUInt16LE(name.length, 26);
    members.push(local, name, data);
    const central = Buffer.alloc(46);
    central.writeUInt32LE(0x02014b50, 0);
    central.writeUInt32LE(data.length, 20);
    central.writeUInt32LE(data.length, 24);
    central.writeUInt16LE(name.length, 28);
    central.writeUInt32LE(offset, 42);
    directory.push(central, name);
    offset += local.length + name.length + data.length;
  }
  const end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0);
  end.writeUInt16LE(directory.length / 2, 8);
  end.writeUInt16LE(directory.length / 2, 10);
  end.writeUInt32LE(directory.reduce((sum, bytes) => sum + bytes.length, 0), 12);
  end.writeUInt32LE(offset, 16);
  return Buffer.concat([...members, ...directory, end]);
}

const text = value => String.fromCharCode(0x58, value.length, 0, 0, 0) + value;
const byte = value => 'K' + String.fromCharCode(value);
function fixture({ global = 'torch._utils\n_rebuild_tensor_v2', type = 'HalfStorage',
  tensorOffset = 0, stride = [1, 2], opcode = '' } = {}) {
  const pickle = '\x80\x02}(' + text('weight') + 'c' + global + '\n((' +
    text('storage') + 'ctorch\n' + type + '\n' + text('0') + text('cpu') +
    byte(4) + 'tQ' + byte(tensorOffset) + byte(2) + byte(2) + '\x86' +
    byte(stride[0]) + byte(stride[1]) + '\x86\x89ccollections\nOrderedDict\n)RtRu' + opcode + '.';
  return zip({
    'data.pkl': Buffer.from(pickle, 'latin1'),
    byteorder: Buffer.from('little'),
    'data/0': Buffer.from([0, 0x3c, 0, 0x40, 0, 0x42, 0, 0x80]),
  });
}
const parse = bytes => readPyTorchCheckpoint(Uint8Array.from(bytes).buffer);

test('restricted pickle decodes an FP16 tensor with explicit noncontiguous strides', () => {
  const view = parse(fixture()).get('weight');
  assert.deepEqual(view.shape, [2, 2]);
  assert.deepEqual(Array.from({ length: view.length }, (_, i) => half[view.word(i)]), [1, 3, 2, -0]);
});

test('rejects unknown constructors, storage types, and opcodes', () => {
  assert.throws(() => parse(fixture({ global: 'fixture\nunknown' })), /global/);
  assert.throws(() => parse(fixture({ type: 'FloatStorage' })), /global/);
  assert.throws(() => parse(fixture({ opcode: 'b' })), /opcode/);
});

test('rejects out-of-range views and malformed ZIP directory bounds', () => {
  assert.throws(() => parse(fixture({ tensorOffset: 3 })), /storage range/);
  assert.throws(() => parse(fixture({ stride: [1, 200] })), /stride/);
  const bytes = fixture();
  assert.throws(() => parse(bytes.subarray(0, -1)), /directory/);
  bytes.writeUInt32LE(0xffffffff, bytes.length - 6);
  assert.throws(() => parse(bytes), /bounds/);
});

test('FP16 decodes normal, subnormal and special values', () => {
  assert.equal(half[1], 2 ** -24);
  assert.equal(half[0x03ff], 1023 * 2 ** -24);
  assert.equal(half[0x0400], 2 ** -14);
  assert.equal(half[0x7bff], 65504);
  assert.equal(half[0x7c00], Infinity);
  assert.equal(half[0xfc00], -Infinity);
  assert.ok(Number.isNaN(half[0x7e00]));
});
