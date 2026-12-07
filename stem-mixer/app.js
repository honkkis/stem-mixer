import { decode, wave } from '../audio.js';
import { makeZip, exportFilename, prepareNamedDownload, releaseNamedDownload } from './export.js?v=02';
import { RATE, STEMS } from '../dsp.js';
import { COLORS, Waveforms } from './waveform.js?v=02';
import { Mixer } from './mixer.js?v=02-mix-normalization';
import { mixNormalizationGain } from '../mix-normalization.js?v=02';
import { deleteProject, getProject, listProjects, saveProject, saveSettings } from './projects.js';

import { modelFileLabel, modelLoadControls, setupModel } from '../model-selection.js?v=02';
import { browserWeights, hybridDefault, mega53Default } from '../model-source.js';

const $ = id => document.getElementById(id);
const status = message => { $('status').textContent = message; };
const modelLoading = modelLoadControls(status, $('progress'), browserWeights);
const lastKey = 'htdemucs-stem-mixer:last-project';
const backendKey = 'htdemucs-stem-mixer:backend';
const waveforms = new Waveforms($('waveforms'));
let drag;
let mixer;
let current;
let pending;
let file;
let task;
let settingsTimer;
let animation;
let transportRevision = 0;

function remember(id) {
  try {
    if (id) localStorage.setItem(lastKey, id);
    else localStorage.removeItem(lastKey);
  } catch { /* Projects remain available in IndexedDB. */ }
}

function busy(value, cancellable = false) {
  modelLoading.busy(value);
  for (const id of ['file', 'backend', 'separation-model', 'projects', 'save']) $(id).disabled = value;
  $('delete').disabled = value || !$('projects').value;
  $('cancel').hidden = !cancellable;
  if (!value) $('progress').hidden = true;
}

async function refreshProjects() {
  const projects = await listProjects();
  $('projects').replaceChildren(new Option('Choose a project', ''), ...projects.map(project =>
    new Option(modelFileLabel(project.name, project.model), project.id)));
  $('projects').value = current?.saved ? current.id : '';
  $('delete').disabled = !$('projects').value;
  return projects;
}

function flushSettings() {
  if (!settingsTimer) return;
  clearTimeout(settingsTimer);
  settingsTimer = undefined;
  if (current?.saved) {
    saveSettings(structuredClone(current)).catch(() => status('Mixer settings could not be saved.'));
  }
}

function settingsChanged() {
  if (!current.saved) return;
  clearTimeout(settingsTimer);
  settingsTimer = setTimeout(flushSettings, 200);
}

function renderTransport() {
  cancelAnimationFrame(animation);
  if (!mixer) return;
  const play = $('play');
  const action = mixer.playing ? 'Pause' : 'Play';
  play.dataset.playing = String(mixer.playing);
  if (play.getAttribute('aria-label') !== action) {
    play.setAttribute('aria-label', action);
    play.title = action;
  }
  const position = mixer.position;
  $('seek').value = position;
  $('playhead').style.left = `${100 * position / mixer.duration}%`;
  const seconds = Math.floor(mixer.position);
  $('clock').value = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
  if (mixer.playing) animation = requestAnimationFrame(renderTransport);
}

function audioBuffer(left, right) {
  if (left.length !== right.length || !left.length) throw new Error('Invalid stereo stem.');
  const buffer = new AudioBuffer({ length: left.length, numberOfChannels: 2, sampleRate: RATE });
  buffer.copyToChannel(left, 0);
  buffer.copyToChannel(right, 1);
  return buffer;
}

// Multiple solos can be active; explicit mute always wins.
function effectiveMutes(project) {
  const hasSolo = project.solos.some(Boolean);
  return project.mutes.map((muted, i) => Boolean(muted || (hasSolo && !project.solos[i])));
}

function showMP3(name) {
  $('mp3-name').textContent = name || 'No MP3 selected';
}

let exporting = false;
let preparedDownload;

function releasePreparedDownload(prepared) {
  if (!prepared) return;
  if (prepared.named) void releaseNamedDownload(prepared.url).catch(() => {});
  else URL.revokeObjectURL(prepared.url);
}

function clearPreparedDownload() {
  const previous = preparedDownload;
  preparedDownload = undefined;
  const link = $('download-ready');
  link.hidden = true;
  link.removeAttribute('href');
  link.removeAttribute('download');
  $('save-download').hidden = true;
  $('share-download').hidden = true;
  // Do not invalidate an in-progress download when preparing another.
  if (previous) setTimeout(() => releasePreparedDownload(previous), 10 * 60_000);
}

async function showPreparedDownload(blob, filename, project) {
  let url, named = false;
  try {
    url = await prepareNamedDownload(blob, filename);
    named = true;
  } catch (error) {
    console.warn('Named local download unavailable:', error);
    url = URL.createObjectURL(blob);
  }
  const prepared = { blob, filename, url, named };
  if (current !== project) {
    releasePreparedDownload(prepared);
    return;
  }
  preparedDownload = prepared;
  const link = $('download-ready');
  link.href = url;
  if (named) {
    // Navigation lets the service worker send attachment headers; Chrome can
    // bypass service workers for links with the download attribute.
    link.removeAttribute('download');
    link.target = '_blank';
    link.rel = 'noopener';
  } else {
    link.download = filename;
    link.removeAttribute('target');
    link.removeAttribute('rel');
  }
  link.textContent = filename.endsWith('.zip') ? 'Download ZIP' : 'Download WAV';
  link.title = filename;
  link.hidden = false;
  $('save-download').hidden = typeof window.showSaveFilePicker !== 'function';
  let canShare = false;
  try {
    canShare = Boolean(navigator.share && navigator.canShare?.({
      files: [new File([blob], filename, {type: blob.type})],
    }));
  } catch { /* Sharing is optional. */ }
  $('share-download').hidden = !canShare;
  const size = (blob.size / (1024 * 1024)).toFixed(1);
  $('export-status').textContent = `${filename} · ${size} MiB. ${named ? 'Ready to download.' : 'Use Save as or Share if the browser changes the filename.'}`;
}

async function sharePreparedDownload() {
  const prepared = preparedDownload;
  if (!prepared) return;
  try {
    const file = new File([prepared.blob], prepared.filename, {type: prepared.blob.type});
    await navigator.share({files: [file]});
  } catch (error) {
    if (preparedDownload === prepared && error?.name !== 'AbortError') {
      $('export-status').textContent = `Sharing failed: ${error?.message ?? String(error)}. Try Download instead.`;
    }
  }
}

async function savePreparedDownload() {
  const prepared = preparedDownload;
  if (!prepared) return;
  const button = $('save-download');
  button.disabled = true;
  try {
    // The native picker is called immediately from the real button gesture.
    const handle = await window.showSaveFilePicker({ suggestedName: prepared.filename });
    const stream = await handle.createWritable();
    await prepared.blob.stream().pipeTo(stream);
    if (preparedDownload === prepared) $('export-status').textContent = 'File saved.';
  } catch (error) {
    if (preparedDownload === prepared && error?.name !== 'AbortError') {
      $('export-status').textContent = `Save failed: ${error?.message ?? String(error)}. Try Download instead.`;
    }
  } finally {
    button.disabled = false;
  }
}

function updateExportButtons() {
  $('export-all').disabled = exporting;
  for (const button of $('stems').querySelectorAll('.export-stem')) button.disabled = exporting;
}

async function exportProject(index = null) {
  if (exporting || !current) return;
  const project = current;
  const unsaved = pending;
  const report = message => {
    if (current === project) $('export-status').textContent = message;
  };
  exporting = true;
  clearPreparedDownload();
  updateExportButtons();
  report('Preparing download…');
  try {
    const blobs = unsaved ?? (await getProject(project.id)).blobs;
    let blob, filename;
    if (index !== null) {
      if (!(blobs[index] instanceof Blob)) throw new Error('The saved stem is missing.');
      blob = blobs[index];
      filename = exportFilename(project, STEMS[index]);
    } else {
      if (blobs.length !== STEMS.length || blobs.some(blob => !(blob instanceof Blob))) {
        throw new Error('One or more saved stems are missing.');
      }
      blob = await makeZip(STEMS.map((stem, i) => ({
        name: exportFilename(project, stem), blob: blobs[i],
      })), (done, total) => report(`Preparing ZIP · ${done}/${total}`));
      filename = exportFilename(project);
    }
    // A real, persistent link gives mobile browsers a fresh user gesture
    // instead of an asynchronous synthetic click that can be ignored.
    if (current === project) await showPreparedDownload(blob, filename, project);
  } catch (error) {
    report(`Export failed: ${error?.message ?? String(error)}`);
  } finally {
    exporting = false;
    updateExportButtons();
  }
}

function showProject(project, buffers) {
  flushSettings();
  transportRevision++;
  current = project;
  // Older saved projects have no normalization metadata. Measure their raw stems once on open.
  const needsNormalization = !(Number.isFinite(project.mixGain) && project.mixGain > 0);
  if (needsNormalization) {
    project.mixGain = mixNormalizationGain(buffers.flatMap(buffer => [buffer.getChannelData(0), buffer.getChannelData(1)]));
    if (project.saved) settingsChanged();
  }
  const valid = Number.isInteger(project.loopStart) && Number.isInteger(project.loopEnd) &&
    project.loopStart >= 0 && project.loopEnd <= project.frames && project.loopStart < project.loopEnd;
  if (!valid) project.loopStart = project.loopEnd = null;
  project.repeat = Boolean(project.repeat);
  project.solos = STEMS.map((_, i) => Boolean(project.solos?.[i]));
  project.waveformVisible = STEMS.map((_, i) => project.waveformVisible?.[i] !== false);
  drag = undefined;
  if (!mixer) mixer = new Mixer(new AudioContext(), renderTransport);
  mixer.load(buffers, { ...project, mutes: effectiveMutes(project) });
  showMP3(project.name);
  $('track').textContent = modelFileLabel(project.name, project.model);
  $('details').textContent = `${(project.frames / RATE).toFixed(1)} s · ${project.backend}`;
  $('seek').max = mixer.duration;
  $('master').value = project.master;
  showGain($('master-value'), project.master, $('master'));
  renderLoop();
  const waveformButtons = [];
  const legendButtons = [];
  function syncAudio() {
    const muted = effectiveMutes(project);
    project.gains.forEach((gain, i) => mixer.setStem(i, gain, muted[i]));
    waveforms.mutes = muted;
    waveforms.draw();
    settingsChanged();
  }
  function toggleWaveform(i) {
    project.waveformVisible[i] = !project.waveformVisible[i];
    waveformButtons[i].setAttribute('aria-pressed', project.waveformVisible[i]);
    legendButtons[i].setAttribute('aria-pressed', project.waveformVisible[i]);
    waveforms.draw();
    settingsChanged();
  }
  $('stems').replaceChildren(...STEMS.map((stem, i) => {
    const row = document.createElement('div');
    row.className = 'stem';
    row.style.setProperty('--stem-color', COLORS[i]);
    const label = document.createElement('label');
    const id = `gain-${stem}`;
    label.htmlFor = id;
    label.textContent = stem[0].toUpperCase() + stem.slice(1);
    const slider = document.createElement('input');
    Object.assign(slider, { id, type: 'range', min: 0, max: 1, step: 0.01, value: project.gains[i] });
    const mute = document.createElement('button');
    mute.textContent = 'Mute';
    mute.setAttribute('aria-label', `Mute ${stem}`);
    mute.setAttribute('aria-pressed', project.mutes[i]);
    const solo = document.createElement('button');
    solo.type = 'button';
    solo.className = 'solo-button';
    solo.textContent = 'Solo';
    solo.setAttribute('aria-label', `Solo ${stem}`);
    solo.setAttribute('aria-pressed', project.solos[i]);
    const visibility = document.createElement('button');
    visibility.type = 'button';
    visibility.className = 'waveform-button';
    visibility.textContent = 'Wave';
    visibility.setAttribute('aria-label', `Show ${stem} waveform`);
    visibility.setAttribute('aria-pressed', project.waveformVisible[i]);
    waveformButtons[i] = visibility;
    const adjust = () => {
      mixer.setStem(i, project.gains[i], effectiveMutes(project)[i]);
      settingsChanged();
    };
    const value = document.createElement('output');
    value.setAttribute('for', id);
    showGain(value, project.gains[i], slider);
    slider.oninput = () => {
      project.gains[i] = Number(slider.value);
      showGain(value, project.gains[i], slider);
      adjust();
    };
    mute.onclick = () => {
      project.mutes[i] = !project.mutes[i];
      mute.setAttribute('aria-pressed', project.mutes[i]);
      syncAudio();
    };
    solo.onclick = () => {
      project.solos[i] = !project.solos[i];
      solo.setAttribute('aria-pressed', project.solos[i]);
      syncAudio();
    };
    visibility.onclick = () => toggleWaveform(i);
    const exportButton = document.createElement('button');
    exportButton.type = 'button';
    exportButton.className = 'export-stem';
    exportButton.textContent = 'WAV';
    exportButton.setAttribute('aria-label', `Export ${stem} WAV`);
    exportButton.title = `Export ${stem} WAV`;
    exportButton.onclick = () => void exportProject(i);
    row.append(label, slider, value, mute, solo, visibility, exportButton);
    wrapFader(slider);
    return row;
  }));
  $('legend').replaceChildren(...STEMS.map((stem, i) => {
    const marker = document.createElement('button');
    marker.type = 'button';
    marker.textContent = stem;
    marker.style.setProperty('--stem-color', COLORS[i]);
    marker.setAttribute('aria-label', `Show ${stem} waveform`);
    marker.setAttribute('aria-pressed', project.waveformVisible[i]);
    marker.onclick = () => toggleWaveform(i);
    legendButtons[i] = marker;
    return marker;
  }));
  clearPreparedDownload();
  $('export-status').textContent = '';
  updateExportButtons();
  $('mixer').hidden = false;
  waveforms.load(buffers, effectiveMutes(project), project.waveformVisible);
  renderTransport();
}

async function persist() {
  $('mixer').inert = true;
  try {
    await saveProject(current, pending);
  } catch (error) {
    $('save').hidden = false;
    status(`The project is playable, but saving failed. ${error?.message ?? String(error)}`);
    return;
  } finally {
    $('mixer').inert = false;
  }
  pending = undefined;
  current.saved = true;
  $('save').hidden = true;
  remember(current.id);
  status('Project saved on this device.');
  await refreshProjects().catch(() => status('Project saved. The project list could not be refreshed.'));
}

async function openProject(id) {
  if (!id) return;
  busy(true);
  status('Opening project…');
  try {
    const { project, blobs } = await getProject(id);
    if (!project || blobs.some(blob => !blob)) throw new Error('The saved project is incomplete.');
    const buffers = [];
    for (const blob of blobs) {
      const [left, right] = await decode(blob);
      if (left.length !== project.frames) throw new Error('The saved stems have different lengths.');
      buffers.push(audioBuffer(left, right));
    }
    pending = undefined;
    $('save').hidden = true;
    showProject({ ...project, saved: true }, buffers);
    file = undefined;
    $('retry').hidden = true;
    remember(id);
    status('Project opened.');
  } catch (error) {
    status(error.message);
  } finally {
    $('projects').value = current?.saved ? current.id : '';
    busy(false);
  }
}

async function start(selected) {
  if (!selected || $('file').disabled) return;
  if (!/\.mp3$/i.test(selected.name) && selected.type !== 'audio/mpeg') {
    status('Choose an MP3 file.');
    return;
  }
  file = selected;
  showMP3(selected.name);
  const job = { backend: $('backend').value, model: $('separation-model').value };
  task = job;
  busy(true, true);
  $('retry').hidden = true;
  status('Decoding MP3…');
  try {
    const [left, right] = await decode(selected);
    const frames = left.length;
    const needed = STEMS.length * (44 + frames * 8);
    const estimate = await navigator.storage?.estimate?.().catch(() => null);
    if (task !== job) return;
    const lowSpace = estimate?.quota && estimate.quota - estimate.usage < needed;
    if (lowSpace && !confirm('Browser storage may be too low to save all six stems. Separate anyway?')) {
      finish();
      status('Separation skipped. Free browser storage and retry.');
      $('retry').hidden = false;
      return;
    }
    navigator.storage?.persist?.().catch(() => {});
    function retryOnWasm(reason) {
      if (task !== job || job.backend !== 'webgpu-fp32') return;
      clearTimeout(job.gpuTimer);
      job.gpuTimer = undefined;
      clearInterval(job.progressTimer);
      job.worker.terminate();
      job.backend = 'wasm';
      $('backend').value = 'wasm';
      $('backend-status').textContent = `${reason} Retried this file with WASM.`;
      status(`${reason} Retrying with WASM…`);
      try {
        launch();
      } catch (error) {
        fail(job, error?.message ?? String(error));
      }
    }

    function launch() {
      const retryOnGpuFailure = job.model === 'hybrid' && job.backend === 'webgpu-fp32';
      const worker = job.worker = new Worker(new URL('../worker.js?v=02-mix-normalization', import.meta.url), { type: 'module' });
      worker.onerror = event => fail(job, event.message || 'Separation worker failed.');
      worker.onmessageerror = () => fail(job, 'Could not read the separation worker response.');
      worker.onmessage = async ({ data }) => {
        if (task !== job || job.worker !== worker) return;
        try {
          if (retryOnGpuFailure && data.gpuPhase) {
            clearTimeout(job.gpuTimer);
            job.gpuTimer = undefined;
            if (data.gpuPhase !== 'idle') {
              const timeout = data.gpuPhase === 'startup' ? 25_000 : 90_000;
              job.gpuTimer = setTimeout(() => retryOnWasm('WebGPU stopped responding.'), timeout);
            }
          }
          if (data.type !== 'progress') {
            clearInterval(job.progressTimer);
            job.progressTimer = undefined;
          }
          if (modelLoading.receive(data, job.worker)) return;
          if (data.type === 'status') status(data.message);
          if (data.type === 'progress') showProgress(job, data);
          if (data.type === 'error') {
            if (retryOnGpuFailure && job.gpuTimer !== undefined) retryOnWasm(data.message);
            else fail(job, data.message);
          }
          if (data.type !== 'result') return;
          clearTimeout(job.gpuTimer);
          const project = {
            id: crypto.randomUUID(), name: selected.name, createdAt: Date.now(), backend: job.backend, model: job.model,
            frames, sampleRate: RATE, duration: frames / RATE,
            gains: STEMS.map(() => 1), mutes: STEMS.map(() => false), master: 1,
            mixGain: data.mixGain,
          };
          busy(true);
          status('Saving stems…');
          const { channels } = data;
          if (channels.length !== STEMS.length * 2 || channels.some(samples => samples.length !== frames)) {
            throw new Error('Separation returned misaligned stems.');
          }
          const buffers = [];
          const blobs = [];
          for (let i = 0; i < channels.length; i += 2) {
            buffers.push(audioBuffer(channels[i], channels[i + 1]));
            blobs.push(wave(channels[i], channels[i + 1]));
          }
          pending = blobs;
          showProject(project, buffers);
          $('projects').value = '';
          await persist();
          finish();
        } catch (error) {
          fail(job, error?.message ?? String(error));
        }
      };
      const inputs = retryOnGpuFailure ? [left.slice(), right.slice()] : [left, right];
      worker.postMessage({ action: 'separate', mode: job.backend, model: job.model,
        left: inputs[0], right: inputs[1] }, inputs.map(input => input.buffer));
    }
    launch();
  } catch (error) {
    fail(job, error?.message ?? String(error));
  }
}

function showProgress(job, { fraction, label = 'Separating' }) {
  job.inferenceStarted ??= performance.now();
  const backend = job.backend === 'webgpu-fp32' ? 'WebGPU' : 'WASM';
  const percent = Math.floor(fraction * 100);
  const render = () => {
    const seconds = Math.floor((performance.now() - job.inferenceStarted) / 1000);
    status(`${label} · ${backend} · ${percent}% · ${seconds}s elapsed`);
  };
  $('progress').hidden = false;
  $('progress').value = fraction;
  clearInterval(job.progressTimer);
  render();
  job.progressTimer = setInterval(render, 1000);
}

function finish() {
  clearInterval(task?.progressTimer);
  clearTimeout(task?.gpuTimer);
  task?.worker?.terminate();
  task = undefined;
  busy(false);
}

function fail(job, message) {
  if (task !== job) return;
  finish();
  status(message);
  $('retry').hidden = false;
}

// Keep native keyboard/mouse range behavior, but own touch drags explicitly.
function wrapFader(slider) {
  const zone = document.createElement('div');
  zone.className = 'fader-touch-zone';
  slider.replaceWith(zone);
  zone.append(slider);
  // Wheel up raises gain, wheel down lowers it, using the slider's native step.
  zone.addEventListener('wheel', event => {
    if (slider.disabled || slider.closest('[inert]') || event.ctrlKey ||
        !event.deltaY || Math.abs(event.deltaX) > Math.abs(event.deltaY)) return;
    if (event.cancelable) event.preventDefault();
    const previous = slider.value;
    if (event.deltaY < 0) slider.stepUp();
    else slider.stepDown();
    if (slider.value !== previous) {
      slider.dispatchEvent(new Event('input', { bubbles: true }));
      slider.dispatchEvent(new Event('change', { bubbles: true }));
    }
  }, { passive: false });
  let finger = null;
  let offset = 0;
  let geometry;
  const prevent = event => { if (event.cancelable) event.preventDefault(); };
  function update(touch) {
    const fraction = Math.max(0, Math.min(1, (geometry.bottom - touch.clientY + offset) / geometry.travel));
    const min = Number(slider.min);
    const max = Number(slider.max);
    const previous = slider.value;
    slider.value = min + fraction * (max - min);
    if (slider.value !== previous) slider.dispatchEvent(new Event('input', { bubbles: true }));
  }
  zone.addEventListener('touchstart', event => {
    if (slider.disabled || slider.closest('[inert]')) return;
    prevent(event);
    if (finger !== null) return;
    const touch = event.changedTouches[0];
    const rect = slider.getBoundingClientRect();
    const style = getComputedStyle(slider);
    const thumbRem = parseFloat(style.getPropertyValue('--fader-thumb-height')) || 1.35;
    const rootFont = parseFloat(getComputedStyle(document.documentElement).fontSize);
    const half = thumbRem * rootFont / 2;
    geometry = { bottom: rect.bottom - half, travel: Math.max(1, rect.height - 2 * half) };
    const fraction = (Number(slider.value) - Number(slider.min)) / (Number(slider.max) - Number(slider.min));
    const center = geometry.bottom - fraction * geometry.travel;
    offset = Math.abs(touch.clientY - center) <= half ? touch.clientY - center : 0;
    finger = touch.identifier;
    update(touch);
  }, { passive: false });
  zone.addEventListener('touchmove', event => {
    if (finger === null) return;
    prevent(event);
    const touch = Array.from(event.changedTouches).find(t => t.identifier === finger);
    if (touch) update(touch);
  }, { passive: false });
  function finishTouch(event) {
    if (finger === null) return;
    const touch = Array.from(event.changedTouches).find(t => t.identifier === finger);
    if (!touch) return;
    prevent(event);
    if (event.type === 'touchend') update(touch);
    finger = null;
    slider.dispatchEvent(new Event('change', { bubbles: true }));
  }
  zone.addEventListener('touchend', finishTouch, { passive: false });
  zone.addEventListener('touchcancel', finishTouch, { passive: false });
}

function showGain(output, value, slider) {
  output.textContent = `${Math.round(value * 100)}%`;
  const fraction = (value - Number(slider.min)) / (Number(slider.max) - Number(slider.min));
  slider.style.setProperty('--fader-fill', `${Math.max(0, Math.min(1, fraction)) * 100}%`);
}

function renderLoop(preview) {
  const frames = current.frames;
  const start = preview?.[0] ?? current.loopStart;
  const end = preview?.[1] ?? current.loopEnd;
  const active = start !== null && end !== null;
  const first = start ?? 0;
  const last = end ?? frames;
  const left = 100 * first / frames;
  const right = 100 * last / frames;
  $('repeat').setAttribute('aria-pressed', current.repeat);
  $('region').hidden = !active;
  $('region').style.left = `${left}%`;
  $('region').style.width = `${right - left}%`;
  $('loop-handle-start').hidden = $('loop-handle-end').hidden = !active;
  $('loop-handle-start').style.left = `${left}%`;
  $('loop-handle-end').style.left = `${right}%`;
  $('loop-start').max = last - 1;
  $('loop-end').min = first + 1;
  $('loop-end').max = frames;
  $('loop-start').value = first;
  $('loop-end').value = last;
  $('loop-start-time').value = `${(first / RATE).toFixed(3)} s`;
  $('loop-end-time').value = `${(last / RATE).toFixed(3)} s`;
  $('clear-loop').disabled = !active;
}

function setLoop(start, end) {
  transportRevision++;
  current.loopStart = start;
  current.loopEnd = end;
  mixer.setLoop(start, end, current.repeat);
  renderLoop();
  renderTransport();
  settingsChanged();
}

$('repeat').onclick = () => {
  current.repeat = !current.repeat;
  setLoop(current.loopStart, current.loopEnd);
};
$('clear-loop').onclick = () => setLoop(null, null);
$('loop-start').oninput = () => setLoop(Number($('loop-start').value), current.loopEnd ?? current.frames);
$('loop-end').oninput = () => setLoop(current.loopStart ?? 0, Number($('loop-end').value));

const timeline = $('timeline');
function frameAt(event) {
  const rect = timeline.getBoundingClientRect();
  return Math.round(current.frames * Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width)));
}

timeline.onpointerdown = event => {
  if (!event.isPrimary || event.button !== 0) return;
  drag = { id: event.pointerId, anchor: frameAt(event), x: event.clientX, bound: event.target.dataset.bound };
  timeline.setPointerCapture(event.pointerId);
};

function rangeAt(event) {
  const frame = frameAt(event);
  if (drag.bound === 'start') return [Math.min(frame, current.loopEnd - 1), current.loopEnd];
  if (drag.bound === 'end') return [current.loopStart, Math.max(frame, current.loopStart + 1)];
  if (Math.abs(event.clientX - drag.x) < 3 || frame === drag.anchor) return null;
  return [Math.min(frame, drag.anchor), Math.max(frame, drag.anchor)];
}

timeline.onpointermove = event => {
  if (drag?.id === event.pointerId) renderLoop(rangeAt(event));
};
timeline.onpointerup = event => {
  if (drag?.id !== event.pointerId) return;
  const bounds = rangeAt(event);
  drag = undefined;
  if (bounds) setLoop(...bounds);
  else {
    transportRevision++;
    mixer.seek(frameAt(event) / RATE);
    renderLoop();
    renderTransport();
  }
};
timeline.onlostpointercapture = event => {
  if (drag?.id !== event.pointerId) return;
  drag = undefined;
  if (current) renderLoop();
};

$('settings').onclick = () => $('settings-dialog').showModal();
$('settings-dialog').onclose = () => $('settings').focus();
$('backend').onchange = () => {
  try { localStorage.setItem(backendKey, $('backend').value); } catch { /* Optional preference. */ }
  $('backend-status').textContent = 'Applies to the next import.';
};

$('file').onchange = event => {
  const selected = event.target.files[0];
  event.target.value = '';
  void start(selected);
};
$('drop').ondragover = event => {
  event.preventDefault();
  if (!$('file').disabled) $('drop').classList.add('over');
};
$('drop').ondragleave = () => $('drop').classList.remove('over');
$('drop').ondrop = event => {
  event.preventDefault();
  $('drop').classList.remove('over');
  void start(event.dataTransfer.files[0]);
};
$('cancel').onclick = () => {
  finish();
  $('retry').hidden = false;
  status('Separation cancelled.');
};
$('retry').onclick = () => start(file);
$('play').onclick = async () => {
  const revision = ++transportRevision;
  try {
    if (mixer.playing) mixer.pause();
    else {
      await mixer.context.resume();
      if (transportRevision === revision) mixer.start();
    }
    renderTransport();
  } catch (error) {
    status(error.message);
  }
};
$('seek').oninput = () => {
  transportRevision++;
  mixer.seek(Number($('seek').value));
  renderTransport();
};
$('export-all').onclick = () => void exportProject();
$('save-download').onclick = () => void savePreparedDownload();
$('share-download').onclick = () => void sharePreparedDownload();
wrapFader($('master'));
$('master').oninput = () => {
  current.master = Number($('master').value);
  mixer.setMaster(current.master);
  showGain($('master-value'), current.master, $('master'));
  settingsChanged();
};
$('projects').onchange = () => openProject($('projects').value);
$('save').onclick = async () => {
  busy(true);
  try { await persist(); } finally { busy(false); }
};
$('delete').onclick = async () => {
  const id = $('projects').value;
  if (!id || !confirm('Delete this saved project and its stems?')) return;
  flushSettings();
  busy(true);
  try {
    await deleteProject(id);
    if (current?.id === id) {
      transportRevision++;
      mixer.clear();
      cancelAnimationFrame(animation);
      current = undefined;
      clearPreparedDownload();
      file = undefined;
      showMP3('');
      $('retry').hidden = true;
      remember('');
      $('mixer').hidden = true;
    }
    await refreshProjects();
    status('Project deleted.');
  } catch (error) {
    status(error.message);
  } finally {
    busy(false);
  }
};
window.addEventListener('pagehide', flushSettings);

async function initialize() {
  busy(true);
  try {
    const adapter = await navigator.gpu?.requestAdapter().catch(() => null);
    const gpu = Boolean(adapter && !adapter.info?.isFallbackAdapter);
    $('backend').querySelector('[value=webgpu-fp32]').disabled = !gpu;
    let preferred;
    try { preferred = localStorage.getItem(backendKey); } catch { /* Optional preference. */ }
    const options = Array.from($('backend').options);
    const selected = options.find(option => option.value === preferred && !option.disabled);
    const fallback = gpu ? 'webgpu-fp32' : 'wasm';
    $('backend').value = selected?.value ?? fallback;
    $('backend-status').textContent = preferred && !selected
      ? `Saved backend unavailable. Using ${$('backend').selectedOptions[0].text} for the next import.`
      : 'Applies to the next import.';
    await setupModel($('separation-model'), $('backend'), $('model-status'), { remember: true, defaultModel: 'hybrid' });
    const projects = await refreshProjects();
    let last;
    try { last = localStorage.getItem(lastKey); } catch { /* Optional preference. */ }
    if (projects.some(project => project.id === last)) await openProject(last);
  } catch (error) {
    status(`Mixer setup failed. ${error?.message ?? String(error)}`);
  } finally {
    busy(false);
  }
}

void initialize();
