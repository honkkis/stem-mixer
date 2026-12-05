// The pinned checkpoints are ZIP archives with stored members and protocol-2 pickle.
// This reader only constructs tensor views and dictionaries. It never imports globals.
const MAX_BYTES = 128 * 1024 ** 2;
const MAX_ITEMS = 65536;
const decoder = new TextDecoder('utf-8', { fatal: true });
const mark = Symbol('mark');
const storageType = Symbol('HalfStorage');
const rebuild = Symbol('_rebuild_tensor_v2');
const orderedDict = Symbol('OrderedDict');
const globals = new Map([
  ['torch\nHalfStorage', storageType],
  ['torch._utils\n_rebuild_tensor_v2', rebuild],
  ['collections\nOrderedDict', orderedDict],
]);

function check(condition, message) {
  if (!condition) throw new Error(`Invalid PyTorch checkpoint: ${message}.`);
}

function integer(value, max) {
  return Number.isSafeInteger(value) && value >= 0 && value <= max;
}

function readZip(buffer) {
  check(buffer.byteLength >= 22 && buffer.byteLength <= MAX_BYTES, 'archive size');
  const view = new DataView(buffer);
  const bytes = new Uint8Array(buffer);
  const u16 = at => view.getUint16(at, true);
  const u32 = at => view.getUint32(at, true);
  // Pinned archives have no comments or multidisk entries. Their small archives
  // also carry a ZIP64 trailer, but all central directory offsets fit in ZIP32.
  const end = bytes.length - 22;
  check(u32(end) === 0x06054b50 && !u16(end + 4) && !u16(end + 6) &&
    !u16(end + 20) && u16(end + 8) === u16(end + 10), 'ZIP directory');
  const count = u16(end + 10);
  let at = u32(end + 16);
  const directory = at;
  const limit = at + u32(end + 12);
  check(count > 0 && count <= 4096 && limit <= end, 'ZIP directory bounds');
  const members = new Map();
  const ranges = [];
  let root;
  for (let i = 0; i < count; i++) {
    check(at + 46 <= limit && u32(at) === 0x02014b50, 'ZIP member header');
    const flags = u16(at + 8), size = u32(at + 24);
    const nameLength = u16(at + 28);
    const nameEnd = at + 46 + nameLength;
    const next = nameEnd + u16(at + 30) + u16(at + 32);
    check(next <= limit && nameLength <= 256 && !(flags & ~0x808) && !u16(at + 10) &&
      !u16(at + 34) && size === u32(at + 20), 'unsupported ZIP member');
    const name = decoder.decode(bytes.subarray(at + 46, nameEnd));
    const slash = name.indexOf('/');
    const path = name.slice(slash + 1);
    root ??= name.slice(0, slash);
    check(/^[A-Za-z0-9_.-]+$/.test(root) && root !== '.' && root !== '..' &&
      slash === root.length && name.startsWith(root + '/') &&
      /^(data\.pkl|byteorder|version|\.format_version|\.storage_alignment|\.data\/serialization_id|data\/[0-9]+)$/.test(path) &&
      !members.has(path), 'unexpected ZIP path');
    const local = u32(at + 42);
    check(local + 30 <= directory && u32(local) === 0x04034b50 &&
      u16(local + 6) === flags && !u16(local + 8) &&
      u16(local + 26) === nameLength, 'ZIP local header');
    const start = local + 30 + nameLength + u16(local + 28);
    check(start + size <= directory &&
      decoder.decode(bytes.subarray(local + 30, local + 30 + nameLength)) === name, 'ZIP member bounds');
    let after = start + size;
    if (flags & 8) {
      check(after + 16 <= directory && u32(after) === 0x08074b50 &&
        u32(after + 4) === u32(at + 16) && u32(after + 8) === size && u32(after + 12) === size,
      'ZIP data descriptor');
      after += 16;
    } else {
      check(u32(local + 14) === u32(at + 16) && u32(local + 18) === size &&
        u32(local + 22) === size, 'ZIP local size');
    }
    ranges.push([local, after]);
    members.set(path, new DataView(buffer, start, size));
    at = next;
  }
  check(at === limit, 'ZIP directory length');
  ranges.sort(([a], [b]) => a - b);
  check(ranges.every(([start], i) => !i || start >= ranges[i - 1][1]), 'overlapping ZIP members');
  const byteorder = members.get('byteorder');
  check(byteorder?.byteLength === 6 && decoder.decode(byteorder) === 'little', 'storage byte order');
  return members;
}

const tensorViews = new WeakSet();
const storages = new WeakSet();

function tensorView(args) {
  check(Array.isArray(args) && args.length === 6, 'tensor arguments');
  const [storage, offset, shape, strides, grad, hooks] = args;
  check(storages.has(storage) && integer(offset, storage.byteLength / 2) &&
    Array.isArray(shape) && Array.isArray(strides) && shape.length === strides.length && shape.length <= 8 &&
    grad === false && hooks instanceof Map && hooks.size === 0, 'tensor metadata');
  const elements = storage.byteLength / 2;
  let length = 1;
  let last = offset;
  let contiguous = true;
  for (let i = shape.length - 1; i >= 0; i--) {
    check(integer(shape[i], elements) && shape[i] > 0 && integer(strides[i], elements), 'tensor shape or stride');
    contiguous &&= shape[i] === 1 || strides[i] === length;
    length *= shape[i];
    last += (shape[i] - 1) * strides[i];
    check(length <= elements && last < elements, 'tensor storage range');
  }
  check(last < elements, 'tensor storage offset');
  const tensor = { shape, length, word(index) {
    if (contiguous) return storage.getUint16(2 * (offset + index), true);
    let at = offset;
    for (let dim = shape.length - 1; dim >= 0; dim--) {
      at += (index % shape[dim]) * strides[dim];
      index = Math.floor(index / shape[dim]);
    }
    return storage.getUint16(2 * at, true);
  } };
  tensorViews.add(tensor);
  return tensor;
}

function readPickle(view, members) {
  check(view?.byteLength > 2 && view.byteLength <= 512 * 1024, 'pickle size');
  const stack = [], memo = new Map();
  let at = 0;
  let operations = 0;
  function take(length) {
    check(integer(length, view.byteLength - at), 'truncated pickle');
    const start = at;
    at += length;
    return start;
  }
  const u8 = () => view.getUint8(take(1));
  const u32 = () => view.getUint32(take(4), true);
  function string(length) {
    check(length <= 1024, 'pickle string size');
    return decoder.decode(new Uint8Array(view.buffer, view.byteOffset + take(length), length));
  }
  function line() {
    const start = at;
    while (at - start < 128 && u8() !== 10) {}
    const length = at - start - 1;
    check(view.getUint8(at - 1) === 10, 'pickle global name');
    return decoder.decode(new Uint8Array(view.buffer, view.byteOffset + start, length));
  }
  function peek() {
    check(stack.length > 0 && stack.at(-1) !== mark, 'pickle stack');
    return stack.at(-1);
  }
  function pop() {
    const value = peek();
    stack.pop();
    return value;
  }
  function marked() {
    const index = stack.lastIndexOf(mark);
    check(index >= 0, 'missing pickle marker');
    const items = stack.splice(index);
    return items.slice(1);
  }
  check(u8() === 0x80 && u8() === 2, 'pickle protocol');
  while (at < view.byteLength) {
    check(++operations <= 100000 && stack.length < MAX_ITEMS, 'pickle complexity');
    switch (u8()) {
      case 0x2e: { // STOP
        const state = pop();
        check(at === view.byteLength && !stack.length && state instanceof Map && state.size > 0 &&
          [...state.values()].every(tensor => tensorViews.has(tensor)), 'expected tensor state dictionary');
        return state;
      }
      case 0x28: stack.push(mark); break;
      case 0x7d: stack.push(new Map()); break;
      case 0x29: stack.push([]); break;
      case 0x89: stack.push(false); break;
      case 0x4a: stack.push(view.getInt32(take(4), true)); break;
      case 0x4b: stack.push(u8()); break;
      case 0x4d: stack.push(view.getUint16(take(2), true)); break;
      case 0x58: stack.push(string(u32())); break;
      case 0x74: stack.push(marked()); break;
      case 0x85: stack.push([pop()]); break;
      case 0x86: { const b = pop(); stack.push([pop(), b]); break; }
      case 0x87: { const c = pop(), b = pop(); stack.push([pop(), b, c]); break; }
      case 0x63: {
        const name = `${line()}\n${line()}`;
        check(globals.has(name), 'unknown pickle global');
        stack.push(globals.get(name));
        break;
      }
      case 0x71:
      case 0x72: {
        const id = view.getUint8(at - 1) === 0x71 ? u8() : u32();
        check(id < MAX_ITEMS && !memo.has(id), 'pickle memo write');
        memo.set(id, peek());
        break;
      }
      case 0x68: {
        const id = u8();
        check(memo.has(id), 'pickle memo read');
        stack.push(memo.get(id));
        break;
      }
      case 0x51: { // BINPERSID
        const id = pop();
        check(Array.isArray(id) && id.length === 5 && id[0] === 'storage' &&
          id[1] === storageType && typeof id[2] === 'string' && /^[0-9]+$/.test(id[2]) &&
          id[3] === 'cpu' && integer(id[4], MAX_BYTES / 2), 'storage metadata');
        const storage = members.get(`data/${id[2]}`);
        check(storage?.byteLength === id[4] * 2, 'storage size');
        storages.add(storage);
        stack.push(storage);
        break;
      }
      case 0x52: { // REDUCE, with two hard-coded data constructors
        const args = pop(), constructor = pop();
        if (constructor === orderedDict && Array.isArray(args) && !args.length) {
          stack.push(new Map());
        } else {
          check(constructor === rebuild, 'unsupported pickle constructor');
          stack.push(tensorView(args));
        }
        break;
      }
      case 0x75: { // SETITEMS
        const pairs = marked(), target = peek();
        check(target instanceof Map && pairs.length % 2 === 0 && pairs.length <= 8192, 'pickle dictionary');
        for (let i = 0; i < pairs.length; i += 2) {
          const key = pairs[i], value = pairs[i + 1];
          check(typeof key === 'string' && !target.has(key) && tensorViews.has(value), 'pickle dictionary item');
          target.set(key, value);
        }
        break;
      }
      default: throw new Error('Invalid PyTorch checkpoint: unsupported pickle opcode.');
    }
  }
  throw new Error('Invalid PyTorch checkpoint: missing pickle STOP.');
}

export function readPyTorchCheckpoint(buffer) {
  const members = readZip(buffer);
  return readPickle(members.get('data.pkl'), members);
}
