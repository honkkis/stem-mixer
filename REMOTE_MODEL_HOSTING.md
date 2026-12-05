# Remote-only model hosting

## Goal

Deploy the static stem mixer to GitHub Pages without distributing pretrained weights from this repository, its Releases, or its Pages artifact. Audio and inference remain local to the browser. Preserve WebGPU FP32 as the preferred backend, WASM FP32 fallback (one thread without cross-origin isolation), the hybrid default when available, and the offline/local Python-server build.

## Sources

Pin the exact upstream revisions and SHA-256 digests already specified by the exporters.

| Configuration | Remote checkpoints |
| --- | --- |
| HTDemucs 6s | [Author-published SafeTensors](https://huggingface.co/adefossez/HTDemucs-6s/tree/3c5ee475be622df764938de97e4281a7b07ffa58) |
| Mega 53 | [Five pruned checkpoints](https://huggingface.co/noblebarkrr/BS-Roformer-MVSep-Mega-53-stems/tree/26e80a71fdf63069fd5eb1e431807b7dad24d5c8/v1): drums, bass, vocal, guitar, piano |
| SCNet-RoFormer + Mega 53 | [SCNet-RoFormer v1.0.24](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.24): MUSDB18HQ + MoisesDB FP16 checkpoint; reuse the guitar and piano checkpoints above |

The original Mega 53 release is approximately 1.37 GB; prefer the existing pruned files to avoid downloading unused heads. Verify actual download sizes and availability before displaying estimates.

## Implementation sequence

- [x] Create a dedicated branch from the public repository's main branch.
- [ ] Probe CORS from an HTTPS browser origin for each pinned model URL, including redirects. For SCNet, identify a byte-identical public mirror if the GitHub release cannot be fetched directly. If neither is available, offer a local file import with SHA-256 verification; do not silently introduce a proxy or mirror.
- [ ] Extend the existing HTDemucs browser weight loader with a shared download/cache module. Cache original checkpoint bytes by digest in IndexedDB or OPFS; validate size and digest on retrieval; report progress and errors; allow cache removal. Download lazily only for the selected configuration.
- [ ] Implement a restricted ZIP/PyTorch checkpoint reader for the pinned Mega 53 and SCNet files. Accept only the storage types and data-only pickle operations needed by these checkpoints; reject arbitrary globals, execution, unknown opcodes, out-of-bounds views and oversized allocations. Validate dtype, shape, strides and storage ranges. No remote code execution.
- [ ] Extend the Python exporters to emit ONNX graphs with external FP32 tensors and mapping manifests, without learned parameter payloads. Map optimized initializers to original tensor names, slices, transforms and rounding. Deterministic non-learned constants (including Fourier matrices) may be included or generated locally. For Mega 53 merge the required heads, verify identical shared trunk tensors and preserve the existing head order. Preserve existing FP16 storage rounding before expanding to FP32.
- [ ] Add browser reconstruction to mega53.js and scnet-roformer.js. Verify each assembled external data buffer against the reference export SHA-256 before creating the ONNX Runtime session. Maintain sequential model sessions for the hybrid and reuse cached guitar/piano source checkpoints between configurations.
- [ ] Update model-selection.js to recognize remote manifests and show real download progress and errors. Keep the existing backend choice, labeling and local-mode behavior.
- [ ] Add a remote-only static build option to scripts/build_static.py. Publish only application files, runtime, license notices, graph templates and mappings. Use an explicit allowlist; fail if an original checkpoint, learned weight shard or weight-bearing ONNX file would be copied. Inspect graph initializers and Constant nodes to ensure no learned tensors are embedded. Do not upload intermediate export or checkpoint directories as public CI artifacts.
- [ ] Add a GitHub Actions build and verification workflow. Enable Pages deployment only after validation and licensing review; keep main unchanged until review.

## Acceptance tests

1. Test parser bounds checks, restricted pickle decoding, FP16 conversion and cache integrity with synthetic fixtures.
2. Compare reconstructed external tensor buffers byte-for-byte against the existing packed model exports for HTDemucs, five-head Mega 53, two-head Mega 53, and three-head SCNet.
3. Run browser tests for all three model selections, with WASM and hardware WebGPU FP32 where available. Compare output to the existing exports on the same backend; check six finite stereo stems and mixture reconstruction. Test model switching and saved preference.
4. Test cold-cache and warm-cache operation, aborted downloads, corrupted caches, unavailable remote sources, and the local-file fallback. Confirm that shared Mega 53 checkpoint bytes are not downloaded twice.
5. Serve the static artifact under a project subdirectory and audit network traffic: no audio upload, no pretrained weights served by the application host, no Python API requests.
6. Verify generated Pages artifact inventory and size. Do not publish model binaries via Git, Releases, or Pages.

## Licensing and release gates

Demucs code is MIT, but its pretrained weights have unresolved public-use permissions; the maintainer described them as provided for scientific purposes ([issue #327](https://github.com/facebookresearch/demucs/issues/327)). Direct download does not grant broader rights. Mega 53 weights have an [explicit MIT confirmation](https://github.com/ZFTurbo/Music-Source-Separation-Training/issues/245), and the SCNet release declares MIT; training-audio rights are a separate issue. Keep attribution and license notices and resolve intended end-user use before public deployment. Do not assume a publicly accessible checkpoint is unrestricted.

## Status

The first implementation is an HTDemucs 6s pilot. The static build audits the graph and its
initializer mapping and allows only the reviewed site files. The browser downloads the pinned
author checkpoint on first use, verifies it before reconstruction and on cache reuse, and offers
verified manual import if the download fails. The pilot has an independent byte-for-byte tensor
check and a Chromium parity test under a project subdirectory. Build with
`python scripts/build_static.py --remote-only` after preparing the reference and browser graph.

The separate Mega 53 Pages build reconstructs the five-head model from the pinned upstream
checkpoints and selects it by default. The hybrid Pages build defaults to SCNet-RoFormer with
the two-head Mega 53 export. GitHub's release server omits CORS headers. The browser
downloads the exact SCNet release asset through [GH-Proxy](https://gh-proxy.com/en/docs/quick-start)
and verifies its SHA-256. A manual import is available if that download fails. The hybrid
reuses cached guitar and piano checkpoints from the five-head page. The public HTDemucs pilot
is intended for scientific purposes only. Both entry pages state the scope, link to the
maintainer’s weight usage terms, and ask users to follow each model’s license and usage terms.

The main Pages build includes all three models and defaults to HTDemucs. Build it with
`python scripts/build_static.py --remote-only --all-models` after generating the remote graphs.
