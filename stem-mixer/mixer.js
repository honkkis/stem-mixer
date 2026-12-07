export class Mixer {
  constructor(context, onEnd) {
    this.context = context;
    this.onEnd = onEnd;
    this.sources = [];
    this.offset = 0;
    this.master = context.createGain();
    this.master.connect(context.destination);
    this.gains = [];
  }

  load(buffers, settings) {
    this.clear();
    this.buffers = buffers;
    this.gains = buffers.map((_, i) => {
      const gain = this.context.createGain();
      gain.gain.value = settings.mutes[i] ? 0 : settings.gains[i];
      gain.connect(this.master);
      return gain;
    });
    this.mixGain = settings.mixGain;
    this.master.gain.value = settings.master * this.mixGain;
    this.duration = buffers[0].duration;
    this.rate = buffers[0].sampleRate;
    this.repeat = Boolean(settings.repeat);
    this.loopStart = (settings.loopStart ?? 0) / this.rate;
    this.loopEnd = (settings.loopEnd ?? buffers[0].length) / this.rate;
  }

  get playing() {
    return this.sources.length > 0;
  }

  get position() {
    const elapsed = this.playing ? Math.max(0, this.context.currentTime - this.startedAt) : 0;
    const position = this.offset + elapsed;
    if (this.playing && this.repeat && position >= this.loopEnd) {
      return this.loopStart + (position - this.loopEnd) % (this.loopEnd - this.loopStart);
    }
    return Math.min(this.duration || 0, position);
  }

  start() {
    if (!this.buffers || this.playing) return;
    const rate = this.rate;
    const frame = Math.round(this.offset * rate);
    this.offset = frame >= this.buffers[0].length ? 0 : frame / rate;
    if (this.repeat && (this.offset < this.loopStart || this.offset >= this.loopEnd)) this.offset = this.loopStart;
    const sources = this.buffers.map((buffer, i) => {
      const source = this.context.createBufferSource();
      source.buffer = buffer;
      source.loop = this.repeat;
      if (this.repeat) {
        source.loopStart = this.loopStart;
        source.loopEnd = this.loopEnd;
      }
      source.connect(this.gains[i]);
      return source;
    });
    this.sources = sources;
    this.startedAt = this.context.currentTime + 0.03;
    sources[0].onended = () => {
      if (this.sources !== sources) return;
      this.stopSources();
      this.offset = this.duration;
      this.onEnd();
    };
    sources.forEach(source => source.start(this.startedAt, this.offset));
  }

  stopSources() {
    const sources = this.sources;
    this.sources = [];
    for (const source of sources) {
      source.onended = null;
      source.stop();
      source.disconnect();
    }
  }

  pause() {
    this.offset = this.position;
    this.stopSources();
  }

  seek(seconds) {
    const restart = this.playing;
    this.stopSources();
    this.offset = Math.max(0, Math.min(this.duration || 0, seconds));
    if (this.repeat && (this.offset < this.loopStart || this.offset >= this.loopEnd)) this.offset = this.loopStart;
    if (restart && this.offset < this.duration) this.start();
  }

  setLoop(start, end, repeat) {
    const position = this.position;
    const wasRepeating = this.repeat;
    this.loopStart = (start ?? 0) / this.rate;
    this.loopEnd = (end ?? this.buffers[0].length) / this.rate;
    this.repeat = repeat;
    if (repeat || wasRepeating) this.seek(position);
  }

  setStem(index, gain, muted) {
    this.ramp(this.gains[index].gain, muted ? 0 : gain);
  }

  setMaster(gain) {
    this.ramp(this.master.gain, gain * this.mixGain);
  }

  ramp(param, value) {
    const now = this.context.currentTime;
    if (param.cancelAndHoldAtTime) param.cancelAndHoldAtTime(now);
    else {
      const current = param.value;
      param.cancelScheduledValues(now);
      param.setValueAtTime(current, now);
    }
    param.linearRampToValueAtTime(value, now + 0.012);
  }

  clear() {
    this.stopSources();
    this.gains.forEach(gain => gain.disconnect());
    this.gains = [];
    this.buffers = undefined;
    this.duration = this.offset = 0;
  }
}
