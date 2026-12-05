import { clearCheckpointCache } from '../checkpoint-cache.js';
import { hybridAvailable, hybridDefault, mega53Default, remoteOnly } from '../model-source.js';

const defaults = new WeakMap();

export const modelNames = { htdemucs: 'HTDemucs 6s', mega53: 'Mega 53', hybrid: 'SCNet-RoFormer + Mega 53' };

export function modelFileLabel(filename, model = 'htdemucs') {
  const name = modelNames[model];
  return name ? `${filename} [${name}]` : filename;
}

const modelLicenses = {
  htdemucs: {
    text: 'HTDemucs 6s: MIT-licensed source code; the pretrained weights were provided for scientific purposes. The code license does not establish unrestricted rights to the weights.',
    links: [
      ['Code license', 'https://github.com/facebookresearch/demucs/blob/main/LICENSE'],
      ['Weight usage terms', 'https://github.com/facebookresearch/demucs/issues/327']
    ]
  },
  mega53: {
    text: 'Mega 53: MIT-licensed weights, as confirmed by the author. The author does not hold copyright to all training audio; the weight license does not guarantee rights to that audio.',
    links: [
      ['Weight license and training-data statement', 'https://github.com/ZFTurbo/Music-Source-Separation-Training/issues/245'],
      ['MIT license', 'https://github.com/ZFTurbo/Music-Source-Separation-Training/blob/main/LICENSE']
    ]
  },
  hybrid: {
    text: 'SCNet-RoFormer: MIT license declared in the model release. Mega 53: MIT-licensed weights, as confirmed by the author. These licenses do not guarantee rights to the training audio; the datasets have separate usage terms.',
    links: [
      ['SCNet-RoFormer release and license', 'https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.24'],
      ['Mega 53 weight license and training-data statement', 'https://github.com/ZFTurbo/Music-Source-Separation-Training/issues/245'],
      ['MIT license', 'https://github.com/ZFTurbo/Music-Source-Separation-Training/blob/main/LICENSE']
    ]
  }
};

function appendModelLicense(status, model) {
  const license = modelLicenses[model];
  if (!license) return;
  if (status.textContent) status.append(document.createElement('br'));
  const label = document.createElement('strong');
  label.textContent = 'License: ';
  status.append(label, license.text, ' ');
  for (const [index, [title, url]] of license.links.entries()) {
    if (index) status.append(' · ');
    const link = document.createElement('a');
    link.href = url;
    link.textContent = title;
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    status.append(link);
  }
  status.append(document.createElement('br'));
  const warning = document.createElement('strong');
  warning.textContent = 'This UI is intended for scientific purposes only.';
  status.append(warning, ' You are responsible for complying with the license and usage terms of any model you use.');
}

export async function setupModel(select, backend, status, { remember = false, defaultModel = 'htdemucs' } = {}) {
  const variant = hybridDefault ? 'hybrid' : mega53Default ? 'mega53' : null;
  const preferred = variant ? `stem-separation:${variant}:model` : 'stem-separation:model';
  if (remoteOnly) defaultModel = variant ?? 'htdemucs';
  const mega = select.querySelector('[value="mega53"]');
  const hybrid = select.querySelector('[value="hybrid"]');
  async function manifestFor(id) {
    const response = await fetch(new URL(`../models/${id}/weights.json`, import.meta.url)).catch(() => null);
    return response?.ok ? await response.json().catch(() => null) : null;
  }

  const allModels = ['mega53', 'mega53-gp', 'scnet-roformer'];
  const modelIds = !remoteOnly || hybridAvailable ? allModels : mega53Default ? ['mega53'] : [];
  const [megaManifest, guitarPiano, scnet] = await Promise.all(modelIds.map(manifestFor));
  const remote = (manifest, count) => manifest?.format === 'pytorch-zip-v1' && manifest.tensors?.length &&
    Object.keys(manifest.checkpoints ?? {}).length === count;
  const remoteMega = remote(megaManifest, 5);
  mega.disabled = !(megaManifest?.files?.length || remoteMega);
  hybrid.disabled = !((guitarPiano?.files?.length || remote(guitarPiano, 2)) &&
                      (scnet?.files?.length || remote(scnet, 1)));
  if (remoteOnly) {
    mega.hidden = !(hybridAvailable || mega53Default);
    hybrid.hidden = !hybridAvailable;
  }

  const scnetSource = scnet?.checkpoints?.scnet;
  const hybridDownloadNote = scnetSource?.downloadUrl
    ? ' The SCNet checkpoint downloads through GH-Proxy on first use.'
    : scnetSource?.localOnly ? ' On first use, download and import the SCNet checkpoint when prompted.' : '';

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
      ? 'SCNet-RoFormer separates vocals, bass and drums. Mega 53 separates guitar and piano. Other is the mixture residual.' +
        hybridDownloadNote
      : select.value === 'mega53'
        ? 'Mega 53 separates five stems; Other is the mixture residual.'
        : (!remoteOnly && (mega.disabled || hybrid.disabled)) ? 'Build optional model assets to enable additional separators.' : '';
    const licenseNotice = document.getElementById('model-license');
    if (licenseNotice) {
      licenseNotice.replaceChildren();
      appendModelLicense(licenseNotice, select.value);
    } else {
      appendModelLicense(status, select.value);
    }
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
