export const COLORS = ['#ff8195', '#f9bc68', '#e6ed6c', '#76e7aa', '#7fc6ff', '#c5aaff'];

export class Waveforms {
  constructor(canvas) {
    this.canvas = canvas;
    this.mutes = [];
    this.visible = [];
    this.peaks = [];
    this.resize = new ResizeObserver(() => this.draw());
    this.resize.observe(canvas);
  }

  load(buffers, mutes, visible = []) {
    this.peaks = buffers.map(buffer => {
      const count = Math.min(2400, buffer.length);
      const low = new Float32Array(count);
      const high = new Float32Array(count);
      const channels = Array.from({ length: buffer.numberOfChannels }, (_, i) => buffer.getChannelData(i));
      for (let i = 0; i < count; i++) {
        const start = Math.floor(i * buffer.length / count);
        const end = Math.floor((i + 1) * buffer.length / count);
        for (const channel of channels) {
          for (let frame = start; frame < end; frame++) {
            low[i] = Math.min(low[i], channel[frame]);
            high[i] = Math.max(high[i], channel[frame]);
          }
        }
      }
      return { low, high };
    });
    this.scale = 1;
    for (const { low, high } of this.peaks) {
      for (let i = 0; i < low.length; i++) this.scale = Math.max(this.scale, -low[i], high[i]);
    }
    this.mutes = mutes;
    this.visible = visible;
    this.draw();
  }

  draw() {
    const { canvas } = this;
    const width = Math.round(canvas.clientWidth * devicePixelRatio);
    const height = Math.round(canvas.clientHeight * devicePixelRatio);
    if (!width || !height) return;
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    ctx.lineWidth = devicePixelRatio;
    const amplitude = height * 0.47 / this.scale;
    for (let i = 0; i < this.peaks.length; i++) {
      if (this.visible[i] === false) continue;
      const { low, high } = this.peaks[i];
      ctx.strokeStyle = COLORS[i];
      ctx.globalAlpha = this.mutes[i] ? 0.16 : 0.64;
      ctx.beginPath();
      for (let x = 0; x < width; x++) {
        const first = Math.floor(x * low.length / width);
        const end = Math.max(first + 1, Math.floor((x + 1) * low.length / width));
        let min = 0;
        let max = 0;
        for (let bin = first; bin < end; bin++) {
          min = Math.min(min, low[bin]);
          max = Math.max(max, high[bin]);
        }
        ctx.moveTo(x + 0.5, height / 2 - max * amplitude);
        ctx.lineTo(x + 0.5, height / 2 - min * amplitude);
      }
      ctx.stroke();
    }
  }
}
