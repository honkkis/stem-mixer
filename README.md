# Stem Mixer

**[Open the live Stem Mixer](https://honkkis.github.io/stem-mixer/)**

The hosted mixer offers HTDemucs 6s, Mega 53, and SCNet-RoFormer + Mega 53 from a single model selector. The hybrid is the default when available, unless a previous selection has been saved. The interface is intended for scientific purposes only; users are responsible for complying with the model licenses and usage terms.

A local web app that splits mono or stereo music into drums, bass, other, vocals, guitar, and piano. It plays the resulting stems and exports 44.1 kHz stereo float WAVs. Audio processing runs in a browser worker. Native CPU inference, when installed, runs on the same device through the loopback server.

## Static browser-weight build

This experimental build runs from a static HTTPS origin, including a GitHub Pages project subdirectory.
The first separation downloads the 54,885,744-byte [author-published safetensors checkpoint](https://huggingface.co/adefossez/HTDemucs-6s/blob/3c5ee475be622df764938de97e4281a7b07ffa58/5c90dfd2.safetensors)
directly from Hugging Face. Audio stays in the browser. The static host serves a 2.19 MB compressed
graph template, its tensor mapping, the app, and the ONNX Runtime Web files. The browser verifies the
checkpoint SHA-256, expands the FP16 storage values to FP32, and supplies the reconstructed
initializers to ONNX Runtime in memory. The graph retains the existing attention tiling and external
FFT pipeline. The static app offers WebGPU FP32 and WASM FP32. WASM uses one thread on hosts without
cross-origin isolation. The browser caches the verified original checkpoint in IndexedDB and
checks its size and SHA-256 again before reuse. Clear it with **Clear downloaded checkpoints**.
If the download fails, the app offers the pinned file for manual download and verifies it on import.

From the Python and PyTorch environment described under “Run on a Mac”, build and preview the static files:

```sh
npm ci
python -m pip install -r requirements-browser.txt
python scripts/prepare.py --fp32-only
python scripts/browser_model.py
python scripts/build_static.py --remote-only
python -m http.server 5199 --bind 127.0.0.1 --directory dist
```

Open [the mixer preview](http://127.0.0.1:5199/).
The previous [mixer link](http://127.0.0.1:5199/stem-mixer/) forwards to the main page.
Use an empty `dist` directory for each build. The build directory contains the static site,
and build-time copies of the original checkpoint and reference ONNX stay under `models/`.
The pilot includes HTDemucs 6s. The plain `build_static.py` command still supports local packed
exports for the optional models.

Run `python scripts/build_static.py --verify-remote` to audit the static inventory, including all
initializers and tensor-valued node attributes. Run `python test/verify_remote_tensors.py` to
compare the reconstructed weights byte-for-byte with the existing export.

To verify on Chromium, run `python test/verify_browser_weights.py` after installing Playwright and
Chromium as described below. The test fetches the real pinned weights from the browser and compares
all six generated WAV files byte-for-byte against the existing ONNX export on the same backend.
It also checks reuse, cancellation, corrupt cache entries, and fallback import. Select
`--mode webgpu-fp32` to repeat on a WebGPU adapter. The remote HTDemucs workflow uploads the
audited static files for review. Public deployment remains gated on licensing review.

The author’s Hugging Face model card identifies the checkpoint and omits an explicit license.
The Demucs maintainer [states that pretrained weights were provided for scientific purposes](https://github.com/facebookresearch/demucs/issues/327).
Direct browser download avoids hosting a copy of the weights. Permission for general-public
end-user inference remains unresolved. Publishing this source code does not grant additional rights to the pretrained weights.

## Mega 53 six-stem model

Select **Mega 53 · six stems** in the main mixer. HTDemucs remains available in the model selector. On first separation,
the browser downloads about 388 MB across five pinned upstream checkpoints, verifies
each SHA-256, and reconstructs and verifies the FP32 weights before inference. The
original checkpoints are cached in the browser. The Pages build contains the graph
template and tensor mapping, and uses the same local-only audio pipeline.

To build this variant after generating the HTDemucs browser files:

```sh
python -m pip install -r requirements-mega53.txt
python scripts/prepare_mega53.py --remote
python test/verify_remote_tensors.py --mega53
python scripts/build_static.py --remote-only --mega53-default
python scripts/build_static.py --verify-remote --mega53-default
```


Choose **Mega 53 · six stems** in the separator or below the mixer’s MP3 drop area.
The drums, bass, vocal, guitar, and piano heads run after one shared band-split
and Transformer pass. Other is the input mixture minus those five stems.
The browser expands the FP16 weight files to FP32 before inference. WebGPU FP32
and WASM FP32 use the same graph with tiled time attention. The browser handles the
STFT, complex masks, inverse STFT, and overlap-add outside ONNX.

The export uses 131,072 samples per window at 44.1 kHz (about 2.97 s),
with 50% overlap. This is shorter than the inference windows in the upstream
configuration. Separation quality at this context still needs a listening comparison.
In a plain static build with packed assets, the browser fetches about 180 MB
of Mega 53 graph and weights from the app host when first selected for separation. HTDemucs fetches its own checkpoint from Hugging Face.

Build the Mega 53 assets in the Python/PyTorch environment described below:

```sh
python -m pip install -r requirements-mega53.txt
python scripts/prepare_mega53.py
python scripts/build_static.py
```

Prepare the HTDemucs browser files first and use an empty `dist` directory.
The exporter pins five pruned source checkpoints and checks that they have
identical trunk weights before combining the heads.
Run `python test/verify_mega53.py` with Playwright and Chromium installed to check
six-stem output, mixture reconstruction, and mixer model preference. Pass
`--mode webgpu-fp32` to test with a WebGPU adapter.

### Mega 53 downloads and license

- [Original Mega 53 checkpoint and config](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.21)
- [Pruned checkpoints used by the exporter](https://huggingface.co/noblebarkrr/BS-Roformer-MVSep-Mega-53-stems/tree/26e80a71fdf63069fd5eb1e431807b7dad24d5c8/v1)
- [Author’s MIT license confirmation for the Mega 53 weights](https://github.com/ZFTurbo/Music-Source-Separation-Training/issues/245)
- [MIT license text](https://github.com/ZFTurbo/Music-Source-Separation-Training/blob/main/LICENSE)

The author confirmed that the Mega 53 weights are MIT-licensed and separately
stated that he does not hold copyright to all training audio. The static build
includes the Mega 53 MIT notice when it includes the model.

## Run on a Mac

**Prepared ZIP**. Unzip the app, open a terminal in the extracted `htdemucs-6s-webgpu` directory, and run:

```sh
python3 server.py
```

Open [http://127.0.0.1:5199](http://127.0.0.1:5199) in Chrome or Edge. Choose an audio file and select **Separate**. The loopback server supplies the cross-origin isolation headers required for multithreaded WASM.

**Build from source**. Use Python 3.12 and Node.js 24. On Apple Silicon install the standard PyTorch wheels:

```sh
npm ci
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchaudio==2.7.1
python -m pip install -r requirements.txt
python scripts/prepare.py
python server.py
```

On Linux x86-64, add `--index-url https://download.pytorch.org/whl/cpu` to the PyTorch install command for CPU-only wheels. Setup needs internet access for dependencies and the official checkpoint. The prepared ZIP and the app serve all runtime assets locally.

## Stem mixer

Open [the stem mixer](http://127.0.0.1:5199/stem-mixer/) on the same running server. Drop an MP3 to separate it and save a browser-local project. Reopen projects from the dropdown and use the shared transport, loop controls, master fader, per-stem gain, mute, multi-solo and independent waveform visibility controls. Click WAV to prepare an individual original stereo float WAV, or Export all stems (ZIP) to prepare all six. Then use the download link or a supported native save/share option. Exports retain the song, stem and model names, independently of mixer settings. IndexedDB holds the stem audio and mixer settings at this browser origin. The local download service worker can temporarily store prepared downloads in CacheStorage; audio is never uploaded.

## Native CPU mode

Native CPU FP32 uses the same official model through Python ONNX Runtime. It is the default CPU backend when installed, and you can select it explicitly under **Inference backend**. For the prepared ZIP, install the optional dependencies using Python 3.12, then restart the server:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-native.txt
python server.py
```

The source-build environment already includes these dependencies. Audio tensors go only to the loopback server and are processed in memory. Use the documented `127.0.0.1` URL for this mode.

## Benchmark

Choose an audio file and click **Benchmark**. Each backend uses the same centered excerpt, up to 5.85 seconds, with one warm-up and three timed runs. The downloadable JSON includes all timings, session setup time, the browser, and the WebGPU adapter metadata when available. The inference measurement includes tensor transfers and output readback. End-to-end timing also includes the FFTs, overlap-add, and normalization. A real-time factor of 1.0 means wall time equals audio duration.

| Backend | Precision |
| --- | --- |
| WebGPU FP32 | FP32 graph |
| WebGPU FP16 | Mixed precision. Learned blocks use FP16, while normalization and softmax retain FP32. Requires the `shader-f16` adapter feature. |
| WASM | FP32 graph, up to four WASM SIMD threads |

The app defaults to WebGPU FP32 when it finds a hardware adapter. Without a hardware adapter, it selects Native CPU when available and WASM otherwise. Compare GPU timings on the target Mac and check the adapter in the JSON.

## Verify against PyTorch

Install FFmpeg and the test dependencies in the same Python environment:

```sh
python -m pip install -r requirements-test.txt
python -m playwright install chromium
python test/verify.py --benchmark
```

The test downloads two checksum-pinned music excerpts, opens the app, separates both tracks, and downloads all six WAVs from the UI. It compares each stem with the original Demucs model using the same input, no test-time shifts, and 25% overlap. The report records per-stem waveform-error SNR, RMS error, and peak absolute error. These metrics compare implementations against PyTorch output. Separation scores against isolated ground-truth tracks require a labeled dataset.

Run the synthetic regression through the native path with `python test/verify.py --mode native --clips synthetic fishin vibeace`. Run the same parity test against either GPU mode with `--mode webgpu-fp32` or `--mode webgpu-fp16`. To test with a locally installed Chrome on the Mac, add `--headed --browser "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"`. Test reports are written to `test/output/`. The GitHub Actions workflow runs the WASM check and packages the offline app. To build the ZIP locally after preparing the models, run `python scripts/package.py`.

## Linux CPU benchmark results

Headless Chromium 143 on Linux ran the 5-second music excerpt in **4.41 seconds for WASM inference** and **4.74 seconds end to end**, using four WASM threads. Both music clips passed the comparison criterion of at least 35 dB waveform-error SNR or at most 0.00003 RMS absolute error per stem. WASM’s “other” stem on the synthetic excerpt fell below that criterion at 18.9 dB (0.000716 RMS error). An upstream activation difference between the runtimes changed one final spectral gate from 0.428 to 0.474. The gate multiplied a roughly −62 activation, magnifying the difference. Native CPU passes the synthetic regression at 40.5 dB (0.000060 RMS error). The [raw report](benchmarks/work-mode-wasm.json) includes each stem and all timed runs.

The benchmark browser exposed no hardware WebGPU adapter. Both GPU modes still need representative Mac timings and GPU-output parity checks.

## Implementation and provenance

- The exporter traces [Meta’s Demucs 4.0.1](https://github.com/facebookresearch/demucs/tree/v4.0.1) directly. It downloads and verifies the SHA-256 of the [official `htdemucs_6s` checkpoint](https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/5c90dfd2-34c22ccb.th). The model operates on overlapping 343,980-sample windows. No third-party ONNX graph is needed.
- Radix-4 FFTs handle the spectral transforms outside ONNX. Attention is split along the query axis to cap each large score tensor at 64 MiB while retaining all keys. The same model session is reused across windows.
- The runtime uses MIT-licensed [ONNX Runtime Web](https://github.com/microsoft/onnxruntime/tree/v1.23.2) and [fft.js](https://github.com/indutny/fft.js). The source contains the Demucs license notice.
- Verification music is fetched from the [librosa example collection](https://librosa.org/doc/latest/generated/librosa.ex.html), using excerpts of “Let’s Go Fishin’” by Karissa Hobbs (CC BY-NC-SA 4.0) and “Vibe Ace” by Kevin MacLeod (CC BY 4.0). Test audio is fetched during verification.

## SCNet-RoFormer + Mega 53 (experimental six-stem hybrid)

Select **SCNet-RoFormer + Mega 53 · six stems** in the main mixer. The first run downloads the pinned SCNet checkpoint through
[GH-Proxy](https://gh-proxy.com/en/docs/quick-start), which serves the upstream GitHub release
with cross-origin access. The browser verifies the release file's SHA-256 and caches it.
The guitar and piano checkpoints download from Hugging Face and share the same cache as the
five-head Mega 53 page. The two Mega 53 heads share one transformer pass. SCNet has a
separate pass for vocals, bass, and drums. The browser runs both sequentially.

To build this variant after generating HTDemucs's browser files:

```sh
python -m pip install -r requirements-scnet-roformer.txt
python scripts/prepare_mega53.py --remote
python scripts/prepare_mega53.py --guitar-piano --remote
python scripts/prepare_scnet_roformer.py --remote
python test/verify_remote_tensors.py --hybrid
python scripts/build_static.py --remote-only --hybrid-default
python scripts/build_static.py --verify-remote --hybrid-default
```


Choose **SCNet-RoFormer + Mega 53 · six stems** in either model selector. In the mixer it is the default when both hybrid asset manifests are available and no explicit model preference has been saved.
The two models receive the original mixture independently. SCNet-RoFormer
predicts vocals, bass and drums; a two-head Mega 53 predicts guitar and piano.
Other is computed as the mixture minus all five estimates after overlap-add.
No retraining is required. Model sessions are released between components to
limit peak GPU memory; hybrid end-to-end benchmark timing includes both session
loads on every trial (inference timing excludes loading).

### Setup on macOS (Conda)

Clone the public repository and create a fresh Conda environment with Python 3.12.
Install Node.js 24 before running `npm ci`:

```sh
git clone https://github.com/honkkis/stem-mixer.git
cd stem-mixer
conda create -n stem-mixer python=3.12 -y
conda activate stem-mixer
npm ci
python -m pip install torch==2.7.1 torchaudio==2.7.1
python -m pip install -r requirements-scnet-roformer.txt
```

If you already have a compatible Python/PyTorch environment, activate it instead.

Prepare the two hybrid model assets separately:

```sh
python scripts/prepare_scnet_roformer.py
python scripts/prepare_mega53.py --guitar-piano
```

The SCNet exporter supports the upstream YAML's `!!python/tuple` tag through
a restricted safe loader. Downloaded source files, configurations and checkpoints
are cached and checksum-verified, so rerunning an exporter reuses valid downloads.

The Mega 53 exporter may emit PyTorch `TracerWarning` messages during its
fixed-shape ONNX export. These are not fatal by themselves; check that each
exporter exits successfully. Verify the generated assets:

```sh
ls -lh models/scnet-roformer/
ls -lh models/mega53-gp/
```

Both directories must contain `graph.onnx`, `weights.json` and the FP16
`weights-*.f16` shards listed in their manifests. If the Mega 53 two-head
export has already completed successfully, there is no need to rerun it when
retrying the SCNet exporter.

### Run locally

From the repository root:

```sh
conda activate stem-mixer
python3 server.py
```

Open [the stem mixer](http://127.0.0.1:5199/stem-mixer/) in Chrome or Edge.
Below the MP3 drop area, choose **SCNet-RoFormer + Mega 53 · six stems** as the model (the default when available, unless a previous explicit selection is saved).
Under Settings, choose **WebGPU FP32** as the inference backend. The standalone separator is at
[http://127.0.0.1:5199/](http://127.0.0.1:5199/).
Audio processing remains local in the browser; the server supplies model assets.
WebGPU FP32 and WASM FP32 are supported as intended backends; FP16 is storage only.
The optional selector is enabled when both hybrid asset manifests exist. The
existing HTDemucs and five-head Mega 53 options are unchanged. Static hosting:
prepare HTDemucs browser files as documented above, then run
`python scripts/build_static.py` with an empty dist directory.

SCNet uses 352,800 samples (8 s), 50% overlap, 4096-point zero-padded STFT and
the original shifted Hann window. Its internal RFFT/iRFFT are expressed as
fixed-size real matrix multiplications, with query-tiled attention. The exporter
checks strict checkpoint loading, Fourier transform parity, mask and waveform
parity before ONNX packing. Mega 53 retains the existing shorter 131,072-sample
windows and only guitar/piano heads. Quality at that window length is unverified.
The two-head export verifies the shared weights and tiled mask inference.

After building dist, run `python test/verify_mega53.py --model hybrid --mode wasm`
or `python test/verify_mega53.py --model hybrid --mode webgpu-fp32` to check six
finite stems, reconstruction and saved model preference. These are implementation
checks, not source-separation SDR benchmarks. End-to-end export and WebGPU
performance must be validated on the target machine before deployment.

SCNet-RoFormer source and release are pinned to
[ZFTurbo v1.0.24](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.24)
(MUSDB18HQ + MoisesDB checkpoint, SHA-256 verified). The release declares MIT;
the static build includes the upstream MIT notice. The original Mega 53 weights
have an explicit MIT grant as described above. Neither grant guarantees rights
to the training audio; MUSDB18HQ and MoisesDB have separate usage restrictions.

Run `node --test test/verify_hybrid.mjs` after `npm ci` for an asset-free
SCNet DSP and hybrid channel-routing regression. The offline ZIP packager
includes optional exported models and their license notices when present.
