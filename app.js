import { decode, wave } from './audio.js';
import { RATE, SEGMENT, STEMS } from './dsp.js';

import { modelFileLabel, modelLoadControls, modelNames, setupModel } from './model-selection.js';
import { browserWeights, remoteOnly } from './model-source.js';

const byId = id => document.getElementById(id);
const status = byId('status');
const picker = byId('audio');
const drop = byId('drop');
const separate = byId('separate');
const bench = byId('bench');
const cancel = byId('cancel');
const progress = byId('progress');
const mode = byId('mode');
const model = byId('separation-model');
const modelLoading = modelLoadControls(message => { status.textContent = message; }, progress, browserWeights);
let modelReady = false;
const trackUrls = [];
let file;
let busy = false;
let worker;
let reportUrl;
let cancelBenchmark;
let benchmarkController;
const benchmarkModes = browserWeights ? ['webgpu-fp32', 'wasm'] : ['webgpu-fp32', 'webgpu-fp16', 'wasm'];
let selectedMode = false;
mode.addEventListener('change', () => { selectedMode = true; });

async function chooseDefault() {
  if (remoteOnly) byId('optional-models').hidden = true;
  if (browserWeights) {
    byId('weights-note').hidden = false;
    for (const backend of ['native', 'webgpu-fp16']) mode.querySelector(`[value="${backend}"]`).remove();
  }
  const native = !browserWeights && await fetch('/native/status').then(response => response.ok).catch(() => false);
  if (native) {
    const option = mode.querySelector('[value="native"]');
    option.hidden = option.disabled = false;
  }
  const adapter = await navigator.gpu?.requestAdapter().catch(() => null);
  if ((!adapter || adapter.info.isFallbackAdapter) && !busy && !selectedMode) {
    mode.value = native ? 'native' : 'wasm';
  }
}
void chooseDefault().then(async () => {
  await setupModel(model, mode, byId('model-status'));
  modelReady = true;
  model.disabled = busy;
});

function setBusy(value) {
  busy = value;
  modelLoading.busy(value);
  picker.disabled = mode.disabled = value;
  model.disabled = value || !modelReady;
  separate.disabled = bench.disabled = value || !file;
  cancel.hidden = !value;
  if (!value) progress.hidden = true;
}

function choose(selected) {
  if (!selected || busy) return;
  file = selected;
  byId('filename').textContent = selected.name;
  status.textContent = 'Ready to separate or benchmark.';
  setBusy(false);
}

picker.addEventListener('change', () => choose(picker.files[0]));
drop.addEventListener('dragover', event => {
  event.preventDefault();
  if (!busy) drop.classList.add('dragging');
});
drop.addEventListener('dragleave', () => drop.classList.remove('dragging'));
drop.addEventListener('drop', event => {
  event.preventDefault();
  drop.classList.remove('dragging');
  choose(event.dataTransfer.files[0]);
});

function resetWorker() {
  worker?.terminate();
  worker = undefined;
}

cancel.onclick = () => {
  benchmarkController?.abort();
  cancelBenchmark?.();
  cancelBenchmark = undefined;
  resetWorker();
  setBusy(false);
  status.textContent = 'Cancelled.';
};

function renderStems(channels) {
  const modelId = model.value;
  byId('stem-heading').textContent = modelFileLabel(file.name, modelId);
  const outputName = modelFileLabel(file.name.replace(/\.[^.]+$/, ''), modelId);
  trackUrls.splice(0).forEach(url => URL.revokeObjectURL(url));
  byId('tracks').replaceChildren(...STEMS.map((name, index) => {
    const row = document.createElement('div');
    row.className = 'track';
    const label = document.createElement('span');
    label.textContent = name;
    const audio = document.createElement('audio');
    audio.controls = true;
    audio.preload = 'none';
    audio.setAttribute('aria-label', `Play ${name} stem`);
    const url = URL.createObjectURL(wave(channels[2 * index], channels[2 * index + 1]));
    trackUrls.push(url);
    const link = document.createElement('a');
    link.textContent = 'WAV';
    link.href = audio.src = url;
    link.download = `${outputName}-${name}.wav`;
    link.setAttribute('aria-label', `Download ${name} WAV`);
    row.append(label, audio, link);
    return row;
  }));
  byId('stems').hidden = false;
}

function renderBenchmark(data) {
  const cell = (row, value) => {
    const td = document.createElement('td');
    td.textContent = value;
    row.append(td);
  };
  const seconds = ms => `${(ms / 1000).toFixed(2)} s`;
  byId('timings').replaceChildren(...data.reports.map(result => {
    const row = document.createElement('tr');
    cell(row, result.mode);
    if (result.error) {
      cell(row, result.error);
      row.lastChild.colSpan = 3;
      return row;
    }
    cell(row, seconds(result.inference.medianMs));
    cell(row, seconds(result.endToEnd.medianMs));
    cell(row, `${result.realtimeFactor.toFixed(2)}×`);
    return row;
  }));
  byId('benchmark-note').textContent = `${modelNames[data.model]} · ${data.audioSeconds.toFixed(2)} s excerpt · median of 3 runs after warm-up`;
  if (reportUrl) URL.revokeObjectURL(reportUrl);
  reportUrl = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }));
  byId('report').href = reportUrl;
  byId('results').hidden = false;
}

function receive({ data }) {
  if (modelLoading.receive(data, worker)) return;
  switch (data.type) {
    case 'status':
      status.textContent = data.message;
      return;
    case 'progress':
      progress.hidden = false;
      progress.value = data.fraction;
      status.textContent = `Separating… ${Math.round(data.fraction * 100)}%`;
      return;
    case 'result':
      renderStems(data.channels);
      status.textContent = `Separated ${data.timing.audioSeconds.toFixed(2)} s in ${(data.timing.elapsedMs / 1000).toFixed(2)} s.`;
      break;
    case 'error':
      status.textContent = data.message;
      resetWorker();
      break;
  }
  setBusy(false);
}

async function runSeparation() {
  setBusy(true);
  status.textContent = 'Decoding audio…';
  if (!worker) {
    worker = new Worker('./worker.js', { type: 'module' });
    worker.onmessage = receive;
    worker.onerror = event => receive({ data: { type: 'error', message: event.message || 'Worker failed.' } });
  }
  const target = worker;
  try {
    const [left, right] = await decode(file);
    if (target === worker) target.postMessage({ action: 'separate', mode: mode.value, model: model.value, left, right }, [left.buffer, right.buffer]);
  } catch (error) {
    if (target === worker) receive({ data: { type: 'error', message: String(error) } });
  }
}

function measureBackend(backend, left, right) {
  return new Promise(resolve => {
    const measurement = new Worker('./worker.js', { type: 'module' });
    const finish = report => {
      measurement.terminate();
      cancelBenchmark = undefined;
      resolve(report);
    };
    cancelBenchmark = () => finish(null);
    measurement.onerror = event => finish({ mode: backend, error: event.message || 'Worker failed.' });
    measurement.onmessage = ({ data }) => {
      if (modelLoading.receive(data, measurement)) return;
      if (data.type === 'benchmark-mode') finish(data.report);
      else if (data.type === 'error') finish({ mode: backend, error: data.message });
    };
    const l = left.slice();
    const r = right.slice();
    measurement.postMessage({ action: 'benchmark', mode: backend, model: model.value, left: l, right: r }, [l.buffer, r.buffer]);
  });
}

async function runBenchmark() {
  setBusy(true);
  resetWorker();
  status.textContent = 'Decoding audio…';
  const controller = new AbortController();
  benchmarkController = controller;
  try {
    const [left, right] = await decode(file);
    if (controller.signal.aborted) return;
    const length = Math.min(Math.floor(0.75 * SEGMENT), left.length);
    const start = Math.floor((left.length - length) / 2);
    const l = left.subarray(start, start + length);
    const r = right.subarray(start, start + length);
    const reports = [];
    for (const backend of benchmarkModes.filter(value => model.value === 'htdemucs' || value !== 'webgpu-fp16')) {
      status.textContent = `Benchmarking ${backend}…`;
      const report = await measureBackend(backend, l, r);
      if (controller.signal.aborted) return;
      reports.push(report);
    }
    renderBenchmark({ reports, model: model.value, audioSeconds: length / RATE, userAgent: navigator.userAgent,
      threadsAvailable: navigator.hardwareConcurrency });
    status.textContent = 'Benchmark finished.';
  } catch (error) {
    if (!controller.signal.aborted) status.textContent = String(error);
  } finally {
    if (!controller.signal.aborted) setBusy(false);
    if (benchmarkController === controller) benchmarkController = undefined;
  }
}

separate.onclick = runSeparation;
bench.onclick = runBenchmark;
