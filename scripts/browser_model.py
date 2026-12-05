"""Extract a weight-free ONNX graph and its checkpoint-to-initializer mapping."""
import gzip
import hashlib
import json
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import torch
from onnx import numpy_helper
from safetensors.numpy import load_file

from prepare import FRAMES, MODELS, export_graph, load_checkpoint, sha256, tile_attention, verified_download

CHECKPOINT = (
    "https://huggingface.co/adefossez/HTDemucs-6s/resolve/"
    "3c5ee475be622df764938de97e4281a7b07ffa58/5c90dfd2.safetensors",
    "d2a1745f0744721f6b8ca5bf469b67c651ea5ed1b52998cab033b2158609d411",
)
EXTERNAL = "checkpoint.bin"


def data_key(array):
    return array.size, hashlib.sha256(array.tobytes()).digest()


def checkpoint_candidates(name, weight):
    # PyTorch exports separate query and combined key/value tensors for cross-attention.
    size = weight.size
    yield weight, 0
    if name.endswith(("in_proj_weight", "in_proj_bias")):
        first, rest = np.split(weight, [weight.shape[0] // 3])
        yield first, 0
        yield rest, size - rest.size


def extract(reference, checkpoint, target):
    model = onnx.load(reference)
    weights = load_file(checkpoint)
    initializers = {
        data_key(numpy_helper.to_array(tensor))
        for tensor in model.graph.initializer if tensor.data_type == onnx.TensorProto.FLOAT
    }
    matches = {}
    sizes = {size for size, _ in initializers}
    for name, weight in weights.items():
        for source, start in checkpoint_candidates(name, weight):
            if source.size not in sizes:
                continue
            float32 = source.astype("<f4")
            identity = tuple(range(source.ndim))
            for axes in permutations(identity):
                converted = float32.transpose(axes)
                key = data_key(converted)
                if key in initializers:
                    recipe = {"name": name, "shape": source.shape, "start": start}
                    if axes != identity:
                        recipe["axes"] = axes
                    matches.setdefault(key, (recipe, converted))

    # The export folds Demucs' learned frequency embedding into a repeated constant.
    name = "freq_emb.embedding.weight"
    source = weights[name].astype("<f4")
    scales = [10, 0.2]
    expanded = np.repeat(((source * np.float32(scales[0])) * np.float32(scales[1])).T,
                         FRAMES, axis=-1)
    matches[data_key(expanded)] = ({
        "name": name, "shape": source.shape, "start": 0,
        "axes": [1, 0], "scales": scales, "repeat": FRAMES,
    }, expanded)

    target.mkdir(parents=True, exist_ok=True)
    tensors = []
    unmatched = []
    with TemporaryDirectory() as directory:
        check_dir = Path(directory)
        offset = 0
        with (check_dir / EXTERNAL).open("wb") as data:
            for tensor in model.graph.initializer:
                array = numpy_helper.to_array(tensor)
                match = matches.get(data_key(array)) if array.dtype == np.float32 else None
                if match is None:
                    unmatched.append(tensor.name)
                    continue
                recipe, converted = match
                data.write(converted.tobytes())
                onnx.external_data_helper.set_external_data(tensor, EXTERNAL, offset, array.nbytes)
                tensor.ClearField("raw_data")
                tensors.append(recipe)
                offset += array.nbytes
        # Serialize directly so ONNX does not copy the external weights next to the template.
        external_sha256 = sha256(check_dir / EXTERNAL)
        graph = model.SerializeToString()
        check_path = check_dir / "graph.onnx"
        check_path.write_bytes(graph)
        rebuilt = onnx.load(check_path)
        original = onnx.load(reference)
        for tensor, previous in zip(rebuilt.graph.initializer, original.graph.initializer, strict=True):
            if not previous.HasField("data_location"):
                tensor.ClearField("data_location")
        if rebuilt.SerializeToString() != original.SerializeToString():
            raise ValueError("Reassembled FP32 graph differs from the reference.")

    # Prove the remaining graph contents do not depend on the learned parameters.
    zero_model = load_checkpoint()
    with torch.no_grad():
        for parameter in zero_model.parameters():
            parameter.zero_()
    zero_graph = tile_attention(export_graph(zero_model)).graph

    def constant_key(tensor):
        array = numpy_helper.to_array(tensor)
        return tensor.data_type, tuple(tensor.dims), data_key(array)

    def attribute_tensors(graph):
        for node in graph.node:
            for attribute in node.attribute:
                if attribute.type == onnx.AttributeProto.TENSOR:
                    yield attribute.t
                yield from attribute.tensors

    # Constant folding deduplicates values and can rename constants.
    fixed = {constant_key(tensor) for tensor in (*zero_graph.initializer, *attribute_tensors(zero_graph))}
    kept = [tensor for tensor in original.graph.initializer if tensor.name in unmatched]
    for tensor in (*kept, *attribute_tensors(original.graph)):
        if constant_key(tensor) not in fixed:
            raise ValueError(f"Unmapped checkpoint-dependent constant: {tensor.name}")
    print(f"Externalized {len(tensors)} initializers, {offset:,} bytes.")
    compressed = gzip.compress(graph, mtime=0)
    if len(compressed) > 5_000_000:
        raise ValueError("Compressed graph template unexpectedly exceeds 5 MB.")
    (target / "graph.onnx.gz").write_bytes(compressed)
    manifest = {
        "url": CHECKPOINT[0], "sha256": CHECKPOINT[1], "bytes": checkpoint.stat().st_size,
        "external": EXTERNAL, "externalBytes": offset, "externalSha256": external_sha256,
        "tensors": tensors,
    }
    (target / "weights.json").write_text(json.dumps(manifest, separators=(",", ":")) + "\n")
    print(f"Compressed graph template: {len(compressed):,} bytes.")


if __name__ == "__main__":
    checkpoint = MODELS / "5c90dfd2.safetensors"
    verified_download(checkpoint, CHECKPOINT)
    extract(MODELS / "htdemucs-fp32.onnx", checkpoint, MODELS / "browser")
