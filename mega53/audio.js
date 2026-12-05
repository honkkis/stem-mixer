import { RATE } from './dsp.js';

export async function decode(audioFile) {
  const context = new OfflineAudioContext(2, 1, RATE);
  const decoded = await context.decodeAudioData(await audioFile.arrayBuffer());
  if (decoded.numberOfChannels > 2) throw new Error('Choose a mono or stereo file.');
  return [decoded.getChannelData(0).slice(), decoded.getChannelData(decoded.numberOfChannels - 1).slice()];
}

export function wave(left, right) {
  const audioBytes = left.length * 8;
  const stream = new ArrayBuffer(44 + audioBytes);
  const view = new DataView(stream);
  const token = (offset, value) => {
    for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i));
  };
  token(0, 'RIFF');
  view.setUint32(4, audioBytes + 36, true);
  token(8, 'WAVEfmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 3, true);
  view.setUint16(22, 2, true);
  view.setUint32(24, RATE, true);
  view.setUint32(28, RATE * 8, true);
  view.setUint16(32, 8, true);
  view.setUint16(34, 32, true);
  token(36, 'data');
  view.setUint32(40, audioBytes, true);
  for (let i = 0; i < left.length; i++) {
    view.setFloat32(44 + 8 * i, left[i], true);
    view.setFloat32(48 + 8 * i, right[i], true);
  }
  return new Blob([stream], { type: 'audio/wav' });
}
