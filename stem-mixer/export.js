// Uncompressed ZIP with UTF-8 filenames and CRC-32, entirely in the browser.
// Keep the original WAV blobs as ZIP parts instead of copying the entire archive into RAM.
const LIMIT = 0xffffffff;
const crcTable = Uint32Array.from({ length: 256 }, (_, i) => {
  let crc = i;
  for (let bit = 0; bit < 8; bit++) crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0);
  return crc >>> 0;
});

async function crc32(blob) {
  let crc = 0xffffffff;
  for (let offset = 0; offset < blob.size; offset += 1024 * 1024) {
    const bytes = new Uint8Array(await blob.slice(offset, offset + 1024 * 1024).arrayBuffer());
    for (const byte of bytes) crc = (crc >>> 8) ^ crcTable[(crc ^ byte) & 255];
  }
  return (crc ^ 0xffffffff) >>> 0;
}

export async function makeZip(entries, onProgress = () => {}) {
  if (!entries.length || entries.length >= 65535) throw new Error('Invalid ZIP entry count.');
  const encoder = new TextEncoder();
  const files = entries.map(({ name, blob }) => ({ name: encoder.encode(name), blob }));
  const directorySize = files.reduce((total, f) => total + 46 + f.name.length, 0);
  const localSize = files.reduce((total, f) => total + 30 + f.name.length + f.blob.size, 0);
  if (localSize + directorySize + 22 >= LIMIT ||
      files.some(f => f.name.length > 65535 || f.blob.size >= LIMIT)) {
    throw new Error('The ZIP exceeds the 4 GB limit. Export stems individually.');
  }
  const parts = [];
  const directory = [];
  let offset = 0;
  for (const [i, { name, blob }] of files.entries()) {
    onProgress(i + 1, files.length);
    const crc = await crc32(blob);
    const local = new DataView(new ArrayBuffer(30));
    local.setUint32(0, 0x04034b50, true);
    local.setUint16(4, 20, true);
    local.setUint16(6, 0x800, true); // UTF-8; method 0 = stored
    local.setUint16(12, 0x21, true); // 1980-01-01
    local.setUint32(14, crc, true);
    local.setUint32(18, blob.size, true);
    local.setUint32(22, blob.size, true);
    local.setUint16(26, name.length, true);
    const central = new DataView(new ArrayBuffer(46));
    central.setUint32(0, 0x02014b50, true);
    central.setUint16(4, 20, true);
    central.setUint16(6, 20, true);
    central.setUint16(8, 0x800, true);
    central.setUint16(14, 0x21, true);
    central.setUint32(16, crc, true);
    central.setUint32(20, blob.size, true);
    central.setUint32(24, blob.size, true);
    central.setUint16(28, name.length, true);
    central.setUint32(42, offset, true);
    parts.push(local.buffer, name, blob);
    directory.push(central.buffer, name);
    offset += 30 + name.length + blob.size;
  }
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true);
  end.setUint16(8, files.length, true);
  end.setUint16(10, files.length, true);
  end.setUint32(12, directorySize, true);
  end.setUint32(16, offset, true);
  return new Blob([...parts, ...directory, end.buffer], { type: 'application/zip' });
}

// Keep song and stem first so exports from different models sort together.
export function exportFilename(project, stem = null) {
  const clean = value => String(value).normalize('NFC')
    .replace(/[<>:"/\\|?*\x00-\x1f\x7f]/g, '_').trim().replace(/[. ]+$/g, '');
  const modelNames = {
    htdemucs: 'HTDemucs 6s',
    mega53: 'Mega 53',
    hybrid: 'SCNet-RoFormer + Mega 53',
  };
  const song = clean(String(project.name || '').replace(/\.mp3$/i, '')) || 'Untitled';
  const model = clean(Object.hasOwn(modelNames, project.model) ? modelNames[project.model] :
    (project.model || modelNames.htdemucs));
  const track = stem ? clean(stem[0].toUpperCase() + stem.slice(1)) : 'All stems';
  const suffix = ' - ' + track + ' [' + model + ']' + (stem ? '.wav' : '.zip');
  // Limit UTF-8 bytes, not UTF-16 code units, to avoid invalid or oversized filenames.
  const encoder = new TextEncoder();
  const limit = Math.max(0, 240 - encoder.encode(suffix).length);
  let title = '', bytes = 0;
  for (const char of song) {
    const size = encoder.encode(char).length;
    if (bytes + size > limit) break;
    title += char;
    bytes += size;
  }
  return (title.trimEnd() || 'Untitled') + suffix;
}

// A download-only service worker supplies Content-Disposition and a readable URL.
// CacheStorage is local to this origin; audio is never uploaded.
const DOWNLOAD_CACHE = 'stem-mixer-downloads-v1';
let downloadRegistration;

async function downloadWorker() {
  if (!navigator.serviceWorker || !globalThis.caches) throw new Error('Local download worker unavailable.');
  if (!downloadRegistration) {
    downloadRegistration = (async () => {
      const scope = new URL('../__download/', import.meta.url);
      const registration = await navigator.serviceWorker.register(
        new URL('../download-sw.js', import.meta.url), { scope: scope.href });
      const deadline = Date.now() + 5000;
      while (!registration.active || registration.active.state !== 'activated') {
        if (Date.now() >= deadline) throw new Error('Download worker did not activate.');
        await new Promise(resolve => setTimeout(resolve, 100));
      }
      return scope;
    })().catch(error => { downloadRegistration = undefined; throw error; });
  }
  return downloadRegistration;
}

export function attachmentHeader(filename) {
  const ascii = filename.replace(/[^\x20-\x7e]|["\\]/g, '_');
  const encoded = encodeURIComponent(filename).replace(/['()*]/g, char =>
    '%' + char.charCodeAt(0).toString(16).toUpperCase());
  return 'attachment; filename="' + ascii + '"; filename*=UTF-8' + "''" + encoded;
}

export async function prepareNamedDownload(blob, filename) {
  const scope = await downloadWorker();
  const url = new URL(crypto.randomUUID() + '/' + encodeURIComponent(filename), scope).href;
  const cache = await caches.open(DOWNLOAD_CACHE);
  const now = Date.now();
  // Remove abandoned files on the next export, without scanning or loading their bodies.
  for (const request of await cache.keys()) {
    const saved = await cache.match(request);
    if (saved && Number(saved.headers.get('X-Download-Expires')) < now) await cache.delete(request);
  }
  await cache.put(url, new Response(blob, {headers: {
    'Content-Type': 'application/octet-stream',
    'Content-Disposition': attachmentHeader(filename),
    'Content-Length': String(blob.size),
    'Cache-Control': 'no-store',
    'X-Download-Expires': String(now + 60 * 60_000),
  }}));
  return url;
}

export async function releaseNamedDownload(url) {
  if (globalThis.caches) await (await caches.open(DOWNLOAD_CACHE)).delete(url);
}
