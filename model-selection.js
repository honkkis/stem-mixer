const defaults = new WeakMap();

export const modelNames = { htdemucs: 'HTDemucs 6s', mega53: 'Mega 53', hybrid: 'SCNet-RoFormer + Mega 53' };

export function modelFileLabel(filename, model = 'htdemucs') {
  const name = modelNames[model];
  return name ? `${filename} [${name}]` : filename;
}

export async function setupModel(select, backend, status, { remember = false, defaultModel = 'htdemucs' } = {}) {
  const preferred = 'stem-separation:model';
  const mega = select.querySelector('[value="mega53"]');
  const hybrid = select.querySelector('[value="hybrid"]');
  async function available(id) {
    const response = await fetch(new URL(`./models/${id}/weights.json`, import.meta.url)).catch(() => null);
    const manifest = response?.ok ? await response.json().catch(() => null) : null;
    return Boolean(manifest?.files?.length);
  }
  const [hasMega, hasGP, hasSC] = await Promise.all(['mega53', 'mega53-gp', 'scnet-roformer'].map(available));
  mega.disabled = !hasMega;
  hybrid.disabled = !(hasGP && hasSC);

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
        ? 'Mega 53 downloads about 180 MB on first use and assigns the mixture residual to Other.'
        : (mega.disabled || hybrid.disabled) ? 'Build optional model assets to enable additional separators.' : '';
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
