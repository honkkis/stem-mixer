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

export function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  // Allow the browser time to consume the URL, including on mobile.
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}
