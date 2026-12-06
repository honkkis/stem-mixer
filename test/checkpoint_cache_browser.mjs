import { clearCheckpointCache, digest, loadCheckpoint } from '../checkpoint-cache.js';

function assert(condition, message) {
  if (!condition) throw new Error(message);
}

export async function verifyCache() {
  const expected = Uint8Array.of(17, 91, 233, 3);
  const source = { url: 'https://example.test/checkpoint', filename: 'checkpoint.safetensors',
    label: 'Fixture', bytes: expected.length, sha256: await digest(expected) };
  const progress = [];
  let downloads = 0;
  let loads = 0;
  const options = {
    request: async () => {
      downloads++;
      return new Response(new ReadableStream({
        start(controller) {
          controller.enqueue(expected.subarray(0, 2));
          controller.enqueue(expected.subarray(2));
          controller.close();
        },
      }));
    },
    report: detail => progress.push(detail),
  };
  const load = async config => {
    const bytes = await loadCheckpoint(source, config);
    assert(await digest(bytes) === source.sha256, 'unexpected checkpoint bytes');
    loads++;
  };
  const replaceCachedValue = async bytes => {
    const db = await new Promise((resolve, reject) => {
      const open = indexedDB.open('stem-separation-checkpoints', 1);
      open.onsuccess = () => resolve(open.result);
      open.onerror = () => reject(open.error);
    });
    try {
      await new Promise((resolve, reject) => {
        const tx = db.transaction('checkpoints', 'readwrite');
        tx.objectStore('checkpoints').put(new Blob([bytes]), source.sha256);
        tx.oncomplete = resolve;
        tx.onabort = () => reject(tx.error);
      });
    } finally {
      db.close();
    }
  };

  await clearCheckpointCache();
  await Promise.all([load(options), load(options)]);
  assert(downloads === 1 && loads === 2, 'concurrent cold and warm cache');
  assert(progress.some(event => event.fraction === 0.5) && progress.some(event => event.fraction === 1),
    'download progress must follow bytes received');

  await replaceCachedValue(Uint8Array.of(1));
  await load(options);
  await replaceCachedValue(Uint8Array.of(0, 0, 0, 0));
  await load(options);
  assert(downloads === 3, 'cache size and digest checks');

  await clearCheckpointCache();
  const controller = new AbortController();
  try {
    await loadCheckpoint(source, {
      signal: controller.signal,
      request: options.request,
      report: detail => {
        if (detail.fraction === 0.5) controller.abort();
      },
    });
    throw new Error('partial download returned');
  } catch (error) {
    assert(error.name === 'AbortError', 'expected aborted download');
  }
  await load(options);
  assert(downloads === 5, 'partial download must not populate the cache');

  await clearCheckpointCache();
  let attempts = 0;
  await load({
    request: async () => new Response(null, { status: 503 }),
    importFile: async (_, reason) => {
      attempts++;
      if (attempts === 1) {
        assert(reason.includes('503'), 'network error was not reported');
        return new File(['aaaa'], source.filename);
      }
      assert(attempts === 2 && reason.includes('SHA-256'), 'incorrect imported file must be rejected');
      return new File([expected], source.filename);
    },
  });
  await load({ request: async () => { throw new Error('verified import should be cached'); } });
  assert(attempts === 2, 'local checkpoint fallback');
  await clearCheckpointCache();
  return { downloads, loads, attempts };
}
