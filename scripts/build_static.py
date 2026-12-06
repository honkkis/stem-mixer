"""Build the browser-weight app for any static HTTPS host."""
import argparse
import gzip
from importlib.util import find_spec
import json
from math import prod
from pathlib import Path
import re
from shutil import copy2

import onnx

from remote_graph import EXTERNAL, attribute_tensors, digest, fingerprint, inline_tensors

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "dist"
APP = (
    "LICENSE", "LICENSE-Demucs", "LICENSE-ORT", "LICENSE-FFT",
    "audio.js", "dsp.js", "inference.js", "worker.js", "download-sw.js",
    "browser-model.js", "checkpoint-cache.js", "checkpoint-pytorch.js",
    "mega53.js", "scnet-roformer.js", "hybrid.js", "model-selection.js",
    "stem-mixer/index.html", "stem-mixer/app.js", "stem-mixer/mixer.js",
    "stem-mixer/projects.js", "stem-mixer/styles.css", "stem-mixer/waveform.js", "stem-mixer/export.js",
)
SEPARATOR = ("index.html", "style.css", "app.js")
RUNTIME = tuple(f"node_modules/onnxruntime-web/dist/{name}" for name in (
    "ort.webgpu.min.mjs", "ort.wasm.min.mjs",
    "ort-wasm-simd-threaded.asyncify.mjs", "ort-wasm-simd-threaded.asyncify.wasm",
    "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm",
))
MODELS = {
    "mega53": "LICENSE-Mega53",
    "mega53-gp": "LICENSE-Mega53", "scnet-roformer": "LICENSE-SCNet-RoFormer",
}
TEMPLATE_FILES = ("graph.onnx.gz", "weights.json")
REMOTE_SOURCES = {
    "mega53": {"drums", "bass", "vocal", "guitar", "piano"},
    "mega53-gp": {"guitar", "piano"},
    "scnet-roformer": {"scnet"},
}
GENERATED = (
    "index.html",
    "ONNX-Runtime-ThirdPartyNotices.txt", "node_modules/fft.js/lib/fft.js",
    "model-source.js", ".nojekyll",
)
REMOTE_FILES = set(APP + RUNTIME + GENERATED) | {
    f"models/browser/{file}" for file in TEMPLATE_FILES
}


def copy(source):
    if (ROOT / source).is_symlink():
        raise ValueError(f"Static build rejects symlink: {source}")
    target = SITE / source
    target.parent.mkdir(parents=True, exist_ok=True)
    copy2(ROOT / source, target)


def verify_template(folder, audit_path, *, model="browser"):
    pytorch = model != "browser"
    source_field = "checkpoints" if pytorch else "checkpoint"
    expected_format = "pytorch-zip-v1" if pytorch else "safetensors-v1"
    compressed = (folder / "graph.onnx.gz").read_bytes()
    mapping = (folder / "weights.json").read_bytes()
    if not 0 < len(compressed) <= 5_000_000 or not 0 < len(mapping) <= 2_000_000:
        raise ValueError(f"{model}: unexpected graph or mapping size.")
    manifest = json.loads(mapping)
    audit = json.loads(audit_path.read_text())
    if (set(manifest) != {"format", source_field, "graphSha256", "external", "externalBytes",
                          "externalSha256", "tensors"} or
        manifest["format"] != expected_format or
        digest(compressed) != manifest["graphSha256"] or manifest["graphSha256"] != audit["graphSha256"] or
        manifest["external"] != EXTERNAL or not re.fullmatch(r"[a-f0-9]{64}", manifest["externalSha256"])):
        raise ValueError(f"{model}: graph or manifest failed the exporter audit.")
    sources = manifest[source_field] if pytorch else {"htdemucs": manifest[source_field]}
    if pytorch and set(sources) != REMOTE_SOURCES[model]:
        raise ValueError(f"{model}: unexpected checkpoint list.")
    source_fields = {"url", "bytes", "sha256", "filename", "label"}
    for source in sources.values():
        scnet = model == "scnet-roformer"
        permitted = source_fields | {"downloadUrl"} if scnet else source_fields
        host = r"github\.com/ZFTurbo/Music-Source-Separation-Training/releases/download/" if scnet else r"huggingface\.co/"
        if (set(source) != permitted or (scnet and source["downloadUrl"] != "https://gh-proxy.org/" + source["url"]) or
            not re.fullmatch(rf"https://{host}[^?]+", source["url"]) or
            not re.fullmatch(r"[a-f0-9]{64}", source["sha256"]) or not 0 < source["bytes"] <= 128 * 1024**2):
            raise ValueError(f"{model}: unexpected checkpoint source.")

    graph = onnx.load_model_from_string(gzip.decompress(compressed))
    if [fingerprint(tensor) for tensor in inline_tensors(graph)] != audit["inline"]:
        raise ValueError(f"{model}: unexpected embedded initializer or node tensor.")
    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in attribute_tensors(graph)):
        raise ValueError(f"{model}: unexpected external node tensor.")
    external = [tensor for tensor in graph.graph.initializer if tensor.data_location == onnx.TensorProto.EXTERNAL]
    offset = 0
    payloads = {"raw_data", "float_data", "int32_data", "string_data", "int64_data", "double_data", "uint64_data"}
    recipe_fields = {"initializer", "name", "shape", "axes", "repeat", "scales", "start"}
    if pytorch:
        recipe_fields.add("source")
    for tensor, recipe in zip(external, manifest["tensors"], strict=True):
        length = 4 * prod(tensor.dims)
        shape = recipe["shape"]
        axes = recipe.get("axes", list(range(len(shape))))
        repeat = recipe.get("repeat", 1)
        if (tensor.name != recipe["initializer"] or tensor.data_type != onnx.TensorProto.FLOAT or
            prod(shape) * repeat * 4 != length or sorted(axes) != list(range(len(shape))) or
            not length or len(tensor.external_data) != 3 or
            {field.name for field, _ in tensor.ListFields()} & payloads or
            {field.key: field.value for field in tensor.external_data} != {
                "location": EXTERNAL, "offset": str(offset), "length": str(length),
            } or set(recipe) - recipe_fields or (pytorch and recipe.get("source") not in sources)):
            raise ValueError(f"{model}: invalid external tensor {tensor.name}.")
        offset += length
    if not offset or offset != manifest["externalBytes"]:
        raise ValueError(f"{model}: external tensor size mismatch.")


def verify_inventory(remote_models):
    expected = REMOTE_FILES | {MODELS[model] for model in remote_models} | {
        f"models/{model}/{name}" for model in remote_models for name in TEMPLATE_FILES
    }
    found = {path.relative_to(SITE).as_posix() for path in SITE.rglob("*") if path.is_file() or path.is_symlink()}
    if found != expected or any(path.is_symlink() for path in SITE.rglob("*")):
        raise ValueError(f"Unexpected remote-only inventory: extra {found - expected}, missing {expected - found}")
    verify_template(SITE / "models/browser", ROOT / "models/browser/graph-audit.json")
    for model in remote_models:
        verify_template(SITE / "models" / model, ROOT / "models/remote" / model / "graph-audit.json", model=model)
    total = sum((SITE / file).stat().st_size for file in found)
    print(f"Verified {len(found)} static files totaling {total:,} bytes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote-only", action="store_true", help="Build an HTDemucs-only site with no hosted weights")
    parser.add_argument("--verify-remote", action="store_true", help="Audit an existing remote-only dist directory")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--mega53-default", action="store_true", help="Include remote Mega 53 and select it by default")
    variants.add_argument("--hybrid-default", action="store_true", help="Include the remote hybrid and select it by default")
    variants.add_argument("--all-models", action="store_true", help="Include all remote models with HTDemucs as the default")
    args = parser.parse_args()
    hybrid_available = args.hybrid_default or args.all_models
    remote_models = tuple(REMOTE_SOURCES) if hybrid_available else ("mega53",) if args.mega53_default else ()
    if remote_models and not (args.remote_only or args.verify_remote):
        parser.error("Remote variants require --remote-only or --verify-remote")
    if args.verify_remote:
        verify_inventory(remote_models)
        return
    if SITE.exists() and any(SITE.iterdir()):
        raise SystemExit("Use an empty dist directory for the static build.")

    if args.remote_only:
        folder = ROOT / "models/browser"
        verify_template(folder, folder / "graph-audit.json")
        for model in remote_models:
            source = ROOT / "models/remote" / model
            verify_template(source, source / "graph-audit.json", model=model)
    for relative in APP + RUNTIME:
        copy(relative)
    for filename in TEMPLATE_FILES:
        copy(f"models/browser/{filename}")
    for model in remote_models:
        copy(MODELS[model])
        for filename in TEMPLATE_FILES:
            target = SITE / "models" / model / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            copy2(ROOT / "models/remote" / model / filename, target)
    if args.remote_only:
        # Serve the mixer at the site root while keeping its assets together.
        mixer = (SITE / "stem-mixer/index.html").read_text(encoding="utf-8")
        homepage = mixer.replace('href="./styles.css"', 'href="./stem-mixer/styles.css"')
        homepage = homepage.replace('src="./app.js"', 'src="./stem-mixer/app.js"')
        (SITE / "index.html").write_text(homepage, encoding="utf-8")
        (SITE / "stem-mixer/index.html").write_text("""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>Stem Mixer</title>
<meta http-equiv="refresh" content="0; url=../">
<p><a href="../">Open Stem Mixer</a></p>
</html>
""", encoding="utf-8")
    else:
        for relative in SEPARATOR:
            copy(relative)
        for model, license_file in MODELS.items():
            local = f"models/{model}"
            if not (ROOT / local / "weights.json").exists():
                continue
            copy(license_file)
            copy(f"{local}/graph.onnx")
            copy(f"{local}/weights.json")
            for entry in json.loads((ROOT / local / "weights.json").read_text())["files"]:
                copy(f'{local}/{entry["file"]}')
    ort = Path(find_spec("onnxruntime").origin).parent
    copy2(ort / "ThirdPartyNotices.txt", SITE / "ONNX-Runtime-ThirdPartyNotices.txt")
    fft = Path("node_modules/fft.js/lib/fft.js")
    (SITE / fft).parent.mkdir(parents=True, exist_ok=True)
    (SITE / fft).write_text("const module = {exports: {}};\n" +
                           (ROOT / fft).read_text() + "\nexport default module.exports;\n")
    (SITE / "model-source.js").write_text("export const browserWeights = true;\n"
                                         f"export const remoteOnly = {str(args.remote_only).lower()};\n"
                                         f"export const mega53Default = {str(args.mega53_default).lower()};\n"
                                         f"export const hybridDefault = {str(args.hybrid_default).lower()};\n"
                                         f"export const hybridAvailable = {str(hybrid_available).lower()};\n")
    (SITE / ".nojekyll").touch()
    if args.remote_only:
        verify_inventory(remote_models)
    print(f"Static files are ready in {SITE}.")


if __name__ == "__main__":
    main()
