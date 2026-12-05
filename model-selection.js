import { clearCheckpointCache } from './checkpoint-cache.js';
import { mega53Default, remoteOnly } from './model-source.js';

const defaults = new WeakMap();

export const modelNames = { htdemucs: 'HTDemucs 6s', mega53: 'Mega 53', hybrid: 'SCNet-RoFormer + Mega 53' };

export function modelFileLabel(filename, model = 'htdemucs') {
  const name = modelNames[model];
  return name ? `${filename} [${name}]` : filename;
}

export async function setupModel(select, backend, status, { remember = false, defaultModel = 'htdemucs' } = {}) {
  const preferred = mega53Default ? 'stem-separation:mega53:model' : 'stem-separation:model';
  if (mega53Default) defaultModel = 'mega53';
  const mega = select.querySelector('[value="mega53"]');
  const hybrid = select.querySelector('[value="hybrid"]');
  async function manifestFor(id) {
    const response = await fetch(new URL(`./models/${id}/weights.json`, import.meta.url)).catch(() => null);
    return response?.ok ? await response.json().catch(() => null) : null;
  }

  const modelIds = remoteOnly ? (mega53Default ? ['mega53'] : []) : ['mega53', 'mega53-gp', 'scnet-roformer'];
  const [megaManifest, guitarPiano, scnet] = await Promise.all(modelIds.map(manifestFor));
  const remoteMega = megaManifest?.format === 'pytorch-zip-v1' && megaManifest.tensors?.length &&
    Object.keys(megaManifest.checkpoints ?? {}).length === 5;
  mega.disabled = !(megaManifest?.files?.length || remoteMega);
  hybrid.disabled = !(guitarPiano?.files?.length && scnet?.files?.length);
  if (remoteOnly) {
    mega.hidden = !mega53Default;
    hybrid.hidden = true;
  }
  const downloadMB = remoteMega ? Math.round(Object.values(megaManifest.checkpoints)
    .reduce((sum, source) => sum + source.bytes, 0) / 1e6) : 180;

  function update(event) {
    const isMega = select.value !== 'htdemucs';
    if (isMega && !defaults.has(backend)) defaults.set(backend, backend.value);
    for (const option of backend.options) {
      if (option.value === 'wasm' || option.value === 'webgpu-fp32') continue;
      if (isMega && !option.disabled) {
        option.disabled = true;
        option.dataset.modelDisabled = 'true';
      } else if (!isMega && option.dataset.modelDisabled) {
        option.disabled = false;
        delete option.dataset.modelDisabled;
      }
    }
    if (isMega && backend.selectedOptions[0]?.disabled) {
      backend.value = backend.querySelector('[value="webgpu-fp32"]:not(:disabled)') ? 'webgpu-fp32' : 'wasm';
    }
    if (!isMega && defaults.has(backend)) {
      backend.value = defaults.get(backend);
      defaults.delete(backend);
    }
    status.textContent = select.value === 'hybrid'
      ? 'SCNet-RoFormer separates vocals, bass and drums; Mega 53 separates guitar and piano. Other is the mixture residual.'
      : select.value === 'mega53'
        ? `Mega 53 downloads about ${downloadMB} MB on first use and assigns the mixture residual to Other.`
        : (!remoteOnly && (mega.disabled || hybrid.disabled)) ? 'Build optional model assets to enable additional separators.' : '';
    if (remember && event) {
      try { localStorage.setItem(preferred, select.value); } catch { /* Optional preference. */ }
    }
  }

  const availableOption = value => Array.from(select.options).some(option => option.value === value && !option.disabled);
  select.value = availableOption(defaultModel) ? defaultModel : 'htdemucs';
  if (remember) {
    try {
      const saved = localStorage.getItem(preferred);
      if (Array.from(select.options).some(option => option.value === saved && !option.disabled)) select.value = saved;
    } catch { /* Optional preference. */ }
  }
  select.addEventListener('change', update);
  select.disabled = false;
  update();
}

export function modelLoadControls(status, progress, browserWeights) {
  const panel = document.getElementById('checkpoint-import');
  const input = document.getElementById('checkpoint-file');
  const link = document.getElementById('checkpoint-download');
  const clear = document.getElementById('clear-model-cache');
  let activeWorker, busy = false, clearing = false;
  clear.hidden = !browserWeights;

  function resetImport() {
    panel.hidden = true;
    input.value = '';
    activeWorker = undefined;
  }

  input.addEventListener('change', () => {
    const file = input.files[0];
    if (!file || !activeWorker) return;
    activeWorker.postMessage({ action: 'checkpoint-file', file });
    resetImport();
  });
  clear.addEventListener('click', async () => {
    clearing = clear.disabled = true;
    try {
      await clearCheckpointCache();
      if (!busy) status('Downloaded checkpoints cleared.');
    } catch (error) {
      if (!busy) status(`Could not clear downloaded checkpoints. ${error.message}`);
    } finally {
      clearing = false;
      clear.disabled = busy;
    }
  });

  return {
    busy(value) {
      busy = value;
      clear.disabled = busy || clearing;
      if (!busy) resetImport();
    },
    receive(data, worker) {
      if (data.type === 'checkpoint-file') {
        activeWorker = worker;
        link.href = data.source.url;
        link.textContent = `Download ${data.source.filename}`;
        panel.hidden = false;
        progress.hidden = true;
        status(`${data.message} Import ${data.source.filename} to continue.`);
        return true;
      }
      if (data.type !== 'model-download') return false;
      progress.hidden = data.fraction === undefined;
      if (!progress.hidden) progress.value = data.fraction;
      status(data.message);
      return true;
    },
  };
}
