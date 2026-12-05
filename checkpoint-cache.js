const DATABASE = 'stem-separation-checkpoints';
const STORE = 'checkpoints';
const MAX_BYTES = 128 * 1024 ** 2;

export async function digest(bytes) {
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return Array.from(hash, byte => byte.toString(16).padStart(2, '0')).join('');
}

function lock(name, mode, action, signal) {
  return globalThis.navigator?.locks?.request(name, { mode, signal }, action) ?? action();
}

function openCache() {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DATABASE, 1);
    request.onupgradeneeded = () => request.result.createObjectStore(STORE);
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function transact(mode, operation) {
  const db = await openCache();
  try {
    return await new Promise((resolve, reject) => {
      const transaction = db.transaction(STORE, mode);
      const request = operation(transaction.objectStore(STORE));
      transaction.oncomplete = () => resolve(request.result);
      transaction.onabort = () => reject(transaction.error);
    });
  } finally {
    db.close();
  }
}

export function clearCheckpointCache() {
  return lock(DATABASE, 'exclusive', () => transact('readwrite', store => store.clear()));
}

function validCheckpoint(source) {
  return Number.isSafeInteger(source?.bytes) && source.bytes > 0 && source.bytes <= MAX_BYTES &&
    typeof source.url === 'string' && /^https:\/\//.test(source.url) &&
    typeof source.filename === 'string' && /^[a-zA-Z0-9._-]+$/.test(source.filename) &&
    typeof source.label === 'string' &&
    (source.downloadUrl === undefined || source.downloadUrl === `https://gh-proxy.org/${source.url}`) && /^[a-f0-9]{64}$/.test(source.sha256);
}

async function verify(bytes, source) {
  if (bytes.byteLength !== source.bytes || await digest(bytes) !== source.sha256) {
    throw new Error(`${source.label} checkpoint size or SHA-256 checksum mismatch.`);
  }
  return bytes;
}

async function download(source, report, signal, request) {
  report({ message: `Downloading ${source.label}… 0%`, fraction: 0 });
  const response = await request(source.downloadUrl ?? source.url, { credentials: 'omit', cache: 'no-store', signal });
  if (!response.ok || !response.body) {
    await response.body?.cancel();
    throw new Error(`${source.label} download failed (HTTP ${response.status}).`);
  }
  const bytes = new Uint8Array(source.bytes);
  const reader = response.body.getReader();
  let length = 0, percent = 0;
  try {
    while (true) {
      signal?.throwIfAborted();
      const { value, done } = await reader.read();
      if (done) break;
      if (length + value.byteLength > bytes.length) throw new Error(`${source.label} exceeded its pinned download size.`);
      bytes.set(value, length);
      length += value.byteLength;
      const next = Math.floor(100 * length / bytes.length);
      if (next !== percent) {
        percent = next;
        report({ message: `Downloading ${source.label}… ${percent}%`, fraction: length / bytes.length });
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
  if (length !== bytes.length) throw new Error(`${source.label} download ended early.`);
  return bytes.buffer;
}

export async function loadCheckpoint(source, { report = () => {}, importFile, signal, request = fetch } = {}) {
  if (!validCheckpoint(source)) throw new Error('Invalid remote checkpoint manifest.');
  return lock(DATABASE, 'shared', () => lock(`${DATABASE}:${source.sha256}`, 'exclusive', async () => {
    signal?.throwIfAborted();
    const cached = await transact('readonly', store => store.get(source.sha256)).catch(() => undefined);
    if (cached !== undefined) {
      report({ message: `Verifying cached ${source.label}…` });
      try {
        if (!(cached instanceof Blob) || cached.size !== source.bytes) throw new Error('Invalid cache size.');
        const bytes = await verify(await cached.arrayBuffer(), source);
        signal?.throwIfAborted();
        return bytes;
      } catch {
        signal?.throwIfAborted();
        await transact('readwrite', store => store.delete(source.sha256)).catch(() => {});
        report({ message: `Discarded an invalid ${source.label} cache entry.` });
      }
    }

    let bytes, error;
    if (source.localOnly) {
      error = `Download the ${source.label} checkpoint from the upstream release first.`;
    } else {
      try {
        bytes = await verify(await download(source, report, signal, request), source);
      } catch (failure) {
        signal?.throwIfAborted();
        error = `Could not use the ${source.label} download. ${failure.message}`;
      }
    }
    while (!bytes) {
      if (!importFile) throw new Error(`${error} Import ${source.filename} to continue.`);
      const file = await importFile(source, error);
      signal?.throwIfAborted();
      if (!file) throw new Error(`${error} No checkpoint was selected.`);
      try {
        report({ message: `Verifying local ${source.label}…` });
        if (file.size !== source.bytes) throw new Error(`${source.label} checkpoint size mismatch.`);
        bytes = await verify(await file.arrayBuffer(), source);
      } catch (failure) {
        error = failure.message;
      }
    }
    signal?.throwIfAborted();
    await transact('readwrite', store => store.put(new Blob([bytes]), source.sha256)).catch(() => {
      report({ message: `${source.label} is verified but browser storage could not cache it.` });
    });
    return bytes;
  }, signal), signal);
}
