"""Export the official six-stem Demucs checkpoint with external FFTs."""
import argparse
import hashlib
from fractions import Fraction
from math import prod
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

import numpy as np
import onnx
import onnxruntime as ort
import torch
from demucs.htdemucs import HTDemucs
from demucs.pretrained import get_model
from onnx import TensorProto, helper, numpy_helper, shape_inference

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
CHECKPOINT = (
    "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/5c90dfd2-34c22ccb.th",
    "34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd",
)
SAMPLES = 343980
FRAMES = 336


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_download(path, source):
    url, expected = source
    if path.exists() and sha256(path) == expected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}", flush=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as target:
        tmp = Path(target.name)
        try:
            with urlopen(url, timeout=120) as response:
                while chunk := response.read(1024 * 1024):
                    target.write(chunk)
            target.close()
            if sha256(tmp) != expected:
                raise ValueError(f"SHA-256 verification failed for {url}")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def load_checkpoint(path=None):
    path = path or MODELS / Path(CHECKPOINT[0]).name
    verified_download(path, CHECKPOINT)
    with torch.serialization.safe_globals([HTDemucs, Fraction]):
        return get_model("5c90dfd2", repo=path.parent).eval()


class ExportCore(torch.nn.Module):
    """Trace upstream forward with the complex STFT and inverse STFT at the boundary."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, mix, spectrum):
        model = self.model
        original_methods = {name: getattr(model, name)
                            for name in ("_spec", "_magnitude", "_mask", "_ispec")}
        spectral_outputs = []

        def capture(value, *args, **kwargs):
            spectral_outputs.append(value)
            return 0

        try:
            model._spec = lambda mix: None
            model._magnitude = lambda spec: spectrum
            # For this CaC model, _mask just interprets real/imaginary pairs as complex.
            model._mask = lambda spec, prediction: prediction
            model._ispec = capture
            time = model(mix)
        finally:
            for name, method in original_methods.items():
                setattr(model, name, method)
        return time, spectral_outputs[0]


def export_graph(model):
    assert model.cac and model.samplerate == 44100
    assert int(model.segment * model.samplerate) == SAMPLES
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.mha.set_fastpath_enabled(False)
    with tempfile.TemporaryDirectory(dir=MODELS) as folder, torch.no_grad():
        raw = Path(folder) / "raw.onnx"
        fixed = Path(folder) / "fixed.onnx"
        inputs = (torch.zeros(1, 2, SAMPLES), torch.zeros(1, 4, 2048, FRAMES))
        torch.onnx.export(ExportCore(model), inputs, str(raw), input_names=["mix", "spectrum"],
                          output_names=["time", "stft"], opset_version=17, dynamo=False)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.optimized_model_filepath = str(fixed)
        ort.InferenceSession(str(raw), options, providers=["CPUExecutionProvider"])
        return onnx.load(fixed)


def tile_attention(model):
    """Split large query matrices so a single attention tensor stays below 64 MiB."""
    model = shape_inference.infer_shapes(model)
    graph = model.graph
    shapes = {info.name: [dim.dim_value for dim in info.type.tensor_type.shape.dim]
              for info in graph.value_info}
    producer = {name: node for node in graph.node for name in node.output}
    counts = {}
    for node in graph.node:
        for name in node.input:
            counts[name] = counts.get(name, 0) + 1
    removed, replacements = set(), {}
    for softmax in graph.node:
        if softmax.op_type != "Softmax" or counts.get(softmax.output[0]) != 1:
            continue
        logits = softmax.input[0]
        qk = producer[logits]
        shape = shapes.get(logits, [])
        pv = next(node for node in graph.node if softmax.output[0] in node.input)
        axes = {attribute.name: helper.get_attribute_value(attribute) for attribute in softmax.attribute}
        if qk.op_type != "MatMul" or pv.op_type != "MatMul" or pv.input[0] != softmax.output[0]:
            continue
        if counts.get(logits) != 1 or not shape or axes.get("axis", -1) not in (-1, len(shape) - 1):
            continue
        row_bytes = 4 * prod(shape[:-2]) * shape[-1]
        if not row_bytes or row_bytes * shape[-2] <= 64 * 1024**2:
            continue
        rows = (64 * 1024**2 // row_bytes // 32) * 32
        if not rows:
            raise ValueError("The attention row exceeds the graph's tile size.")
        block_sizes = [min(rows, shape[-2] - offset) for offset in range(0, shape[-2], rows)]
        prefix = qk.name + "/tiles"
        splits = [f"{prefix}/q{i}" for i in range(len(block_sizes))]
        blocks = [f"{prefix}/out{i}" for i in range(len(block_sizes))]
        sizes = numpy_helper.from_array(np.asarray(block_sizes, dtype=np.int64), prefix + "/sizes")
        graph.initializer.append(sizes)
        new = [helper.make_node("Split", [qk.input[0], sizes.name], splits,
                                name=prefix + "/Split", axis=-2)]
        for i, (query, output) in enumerate(zip(splits, blocks, strict=True)):
            tile_scores, tile_probs = f"{prefix}/scores{i}", f"{prefix}/probs{i}"
            new.extend([
                helper.make_node("MatMul", [query, qk.input[1]], [tile_scores], name=tile_scores),
                helper.make_node("Softmax", [tile_scores], [tile_probs], name=tile_probs, axis=-1),
                helper.make_node("MatMul", [tile_probs, pv.input[1]], [output], name=output),
            ])
        new.append(helper.make_node("Concat", blocks, list(pv.output), name=prefix + "/Concat", axis=-2))
        removed.update((qk.name, softmax.name))
        replacements[pv.name] = new
    for i, info in reversed(list(enumerate(graph.value_info))):
        if producer.get(info.name) is not None and producer[info.name].name in removed:
            del graph.value_info[i]
    nodes = [replacement for node in graph.node if node.name not in removed
             for replacement in replacements.get(node.name, [node])]
    del graph.node[:]
    graph.node.extend(nodes)
    print(f"Tiled {len(replacements)} attention blocks", flush=True)
    return shape_inference.infer_shapes(model)


def mixed_precision(model):
    model = shape_inference.infer_shapes(model)
    graph = model.graph
    float32, float16 = TensorProto.FLOAT, TensorProto.FLOAT16
    types = {info.name: info.type.tensor_type.elem_type
             for info in (*graph.input, *graph.value_info, *graph.output)}
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    types.update((name, tensor.data_type) for name, tensor in initializers.items())
    keep_ops = {"InstanceNormalization", "LayerNormalization", "Softmax", "ReduceMean"}
    precision = {name: float32 for name, dtype in types.items() if dtype == float32}
    nodes, casts, used = [], {}, set()
    for node in graph.node:
        # Top-level reductions and de-normalization need FP32; use FP16 for learned blocks.
        top_level = node.name.removeprefix("/model/").count("/") == 0
        target = float32 if top_level or node.op_type in keep_ops else float16
        for index, name in enumerate(node.input):
            if types.get(name) != float32 or precision[name] == target:
                used.add(name)
                continue
            key = (name, target)
            if key not in casts:
                converted = f"{name}.fp{32 if target == float32 else 16}"
                casts[key] = converted
                if name in initializers:
                    data = numpy_helper.to_array(initializers[name]).astype(np.float16)
                    graph.initializer.append(numpy_helper.from_array(data, converted))
                else:
                    nodes.append(helper.make_node("Cast", [name], [converted], to=target))
            node.input[index] = casts[key]
            used.add(casts[key])
        for name in node.output:
            if types.get(name) == float32:
                precision[name] = target
        nodes.append(node)
    for info in graph.output:
        assert precision[info.name] == float32, info.name
    for info in graph.value_info:
        if info.name in precision:
            info.type.tensor_type.elem_type = precision[info.name]
    for i in range(len(graph.initializer) - 1, -1, -1):
        if graph.initializer[i].name not in used:
            del graph.initializer[i]
    del graph.node[:]
    graph.node.extend(nodes)
    return model


def save(model, name):
    target = MODELS / name
    onnx.checker.check_model(model, full_check=True)
    temporary = target.with_suffix(".tmp")
    onnx.save(model, temporary)
    os.replace(temporary, target)
    print(f"{name}  {target.stat().st_size:,} bytes  SHA-256 {sha256(target)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp32-only", action="store_true")
    args = parser.parse_args()
    MODELS.mkdir(exist_ok=True)
    model = tile_attention(export_graph(load_checkpoint()))
    save(model, "htdemucs-fp32.onnx")
    if not args.fp32_only:
        save(mixed_precision(model), "htdemucs-fp16.onnx")


if __name__ == "__main__":
    main()
