// Peak-normalize the full stereo sum, not individual stems. Store one shared
// playback gain; keep the original separated WAV samples unchanged.
export const MIX_TARGET_PEAK = 10 ** (-1 / 20);

export function mixNormalizationGain(channels) {
  const frames = channels[0]?.length;
  if (!frames || channels.length % 2 || channels.some(channel => channel.length !== frames)) {
    throw new Error('Invalid stereo stems for mix normalization.');
  }
  let peak = 0;
  for (let frame = 0; frame < frames; frame++) {
    let left = 0, right = 0;
    for (let i = 0; i < channels.length; i += 2) {
      left += channels[i][frame];
      right += channels[i + 1][frame];
    }
    peak = Math.max(peak, Math.abs(left), Math.abs(right));
  }
  if (!Number.isFinite(peak)) throw new Error('Non-finite summed stem samples.');
  // Avoid amplifying silence or numerical residue below -120 dBFS.
  return peak <= 1e-6 ? 1 : MIX_TARGET_PEAK / peak;
}
