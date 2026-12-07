# Stem Mixer

**[Open the live Stem Mixer](https://honkkis.github.io/stem-mixer/)**

Browser-based music source separation into six stems: drums, bass, vocals, guitar, piano and other.

Audio files, inference, saved projects and exports stay on your device. The app downloads model checkpoints from their upstream sources and caches them locally. No audio is uploaded to an external server.

## Features

- MP3 import by file selection or drag and drop.
- Three separation models: HTDemucs 6s, Mega 53, and SCNet-RoFormer + Mega 53.
- WebGPU FP32 inference with WASM FP32 available as an alternative.
- Per-stem volume, mute, multi-solo and independent waveform visibility.
- Full-mix peak normalization to -1 dBFS at 100% master gain, using one shared playback gain calculated after separation. Original WAV exports are unchanged; boosting the master or changing the stem mix can clip.
- Playback, looping and browser-local saved projects.
- Individual original stereo float WAV exports and ZIP export of all six stems, with song and model names.

## Run locally

This branch is the standalone static website. All required JavaScript, model graph templates, tensor mappings and browser runtime binaries are included. Model checkpoints are downloaded on demand; the full pretrained weights are not bundled.

Serve the repository directory using any static HTTP server on localhost, or an HTTPS host. For example, with Node.js installed:

```sh
npx --yes http-server . -a 127.0.0.1 -p 5199 -c-1
```

Open [http://127.0.0.1:5199/](http://127.0.0.1:5199/). A browser supporting WebGPU is recommended; WASM also works. No Python environment, model conversion, or build step is required.

## Models and licenses

**For scientific purposes only.** Users are responsible for complying with the licenses and usage terms of each model.

- **HTDemucs 6s:** [Demucs code (MIT)](https://github.com/facebookresearch/demucs) and [pretrained weight usage terms](https://github.com/facebookresearch/demucs/issues/327). The code license does not establish unrestricted rights to the weights.
- **Mega 53:** [Upstream model release](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.21), [MIT weight license confirmation and training data caveat](https://github.com/ZFTurbo/Music-Source-Separation-Training/issues/245).
- **SCNet-RoFormer:** [Model release and MIT license](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.24). Training audio may have separate rights and usage terms.

See [LICENSE](LICENSE), the included model and library license files, and [ONNX Runtime third-party notices](ONNX-Runtime-ThirdPartyNotices.txt).
