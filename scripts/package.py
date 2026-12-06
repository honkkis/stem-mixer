"""Build a runnable offline ZIP from the prepared models and installed dependencies."""
import argparse
import json
from importlib.util import find_spec
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
ORT = ROOT / "node_modules/onnxruntime-web/dist"
FILES = [
    "README.md", "requirements-native.txt", "benchmarks/work-mode-wasm.json", "benchmarks/native-parity.json", "LICENSE", "LICENSE-Demucs", "server.py", "index.html", "style.css",
    "app.js", "audio.js", "dsp.js", "inference.js", "worker.js", "model-source.js", "model-selection.js", "mega53.js", "scnet-roformer.js", "hybrid.js", "browser-model.js",
    "checkpoint-cache.js", "checkpoint-pytorch.js",
    "models/htdemucs-fp32.onnx", "models/htdemucs-fp16.onnx",
    "node_modules/fft.js/lib/fft.js",
    "stem-mixer/index.html",
    "stem-mixer/styles.css",
    "stem-mixer/app.js",
    "stem-mixer/projects.js",
    "stem-mixer/mixer.js",
    "stem-mixer/waveform.js",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?",
                        default=ROOT / "test/output/htdemucs-6s-webgpu.zip")
    args = parser.parse_args()
    dependencies = [ORT / "ort.wasm.min.mjs", ORT / "ort.webgpu.min.mjs",
                    *sorted(ORT.glob("ort-wasm-simd-threaded*.mjs")),
                    *sorted(ORT.glob("ort-wasm-simd-threaded*.wasm"))]
    files = [*(ROOT / filename for filename in FILES), *dependencies, *sorted((ROOT / "licenses").glob("*"))]
    for model, license_file in (("mega53", "LICENSE-Mega53"),
                                ("mega53-gp", "LICENSE-Mega53"),
                                ("scnet-roformer", "LICENSE-SCNet-RoFormer")):
        folder = ROOT / "models" / model
        manifest = folder / "weights.json"
        if manifest.exists():
            files.extend([ROOT / license_file, folder / "graph.onnx", manifest])
            files.extend(folder / entry["file"] for entry in json.loads(manifest.read_text())["files"])
    files = list(dict.fromkeys(files))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
        for path in files:
            archive.write(path, Path("htdemucs-6s-webgpu") / path.relative_to(ROOT))
        runtime = Path(find_spec("onnxruntime").origin).parent
        archive.write(runtime / "ThirdPartyNotices.txt",
                      "htdemucs-6s-webgpu/licenses/ONNX-Runtime-ThirdPartyNotices.txt")
    print(args.output)


if __name__ == "__main__":
    main()
