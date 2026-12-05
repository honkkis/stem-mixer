"""Build the browser-weight app for any static HTTPS host."""
from importlib.util import find_spec
import json
from pathlib import Path
from shutil import copy2

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "dist"


def copy(relative):
    target = SITE / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    copy2(ROOT / relative, target)


def main():
    files = (
        "LICENSE", "LICENSE-Demucs", "index.html", "style.css", "app.js", "audio.js",
        "dsp.js", "inference.js", "worker.js", "browser-model.js", "mega53.js", "scnet-roformer.js", "hybrid.js", "model-selection.js",
        "stem-mixer/index.html", "stem-mixer/app.js", "stem-mixer/mixer.js",
        "stem-mixer/projects.js", "stem-mixer/styles.css", "stem-mixer/waveform.js",
        "models/browser/graph.onnx.gz", "models/browser/weights.json",
    )
    runtime = (
        "ort.webgpu.min.mjs", "ort.wasm.min.mjs",
        "ort-wasm-simd-threaded.asyncify.mjs", "ort-wasm-simd-threaded.asyncify.wasm",
        "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm",
    )
    if SITE.exists() and any(SITE.iterdir()):
        raise SystemExit("Use an empty dist directory for the static build.")
    for relative in files:
        copy(relative)
    for model, license_file in (("mega53", "LICENSE-Mega53"),
                                ("mega53-gp", "LICENSE-Mega53"),
                                ("scnet-roformer", "LICENSE-SCNet-RoFormer")):
        manifest = ROOT / f"models/{model}/weights.json"
        if manifest.exists():
            copy(license_file)
            copy(f"models/{model}/graph.onnx")
            copy(f"models/{model}/weights.json")
            for entry in json.loads(manifest.read_text())["files"]:
                copy(f'models/{model}/{entry["file"]}')
    for filename in runtime:
        copy(f"node_modules/onnxruntime-web/dist/{filename}")
    copy("LICENSE-ORT")
    copy("LICENSE-FFT")
    ort = Path(find_spec("onnxruntime").origin).parent
    copy2(ort / "ThirdPartyNotices.txt", SITE / "ONNX-Runtime-ThirdPartyNotices.txt")
    fft = Path("node_modules/fft.js/lib/fft.js")
    (SITE / fft).parent.mkdir(parents=True, exist_ok=True)
    (SITE / fft).write_text("const module = {exports: {}};\n" +
                           (ROOT / fft).read_text() + "\nexport default module.exports;\n")
    (SITE / "model-source.js").write_text("export const browserWeights = true;\n")
    (SITE / ".nojekyll").touch()
    print(f"Static files are ready in {SITE}.")


if __name__ == "__main__":
    main()
