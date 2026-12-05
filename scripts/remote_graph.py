"""Map packed ONNX weights back to the original pinned FP16 checkpoints."""
import gzip
import hashlib
from itertools import permutations
import json

import numpy as np
import onnx
from onnx import numpy_helper

EXTERNAL = "checkpoint.bin"
FLOAT = onnx.TensorProto.FLOAT


def digest(data):
    return hashlib.sha256(data).hexdigest()


def key(array):
    return array.dtype.str, array.size, digest(array.tobytes())


def fingerprint(tensor, array=None):
    if array is None:
        array = numpy_helper.to_array(tensor)
    return [tensor.data_type, list(array.shape), digest(array.tobytes())]


def attribute_tensors(model):
    """Visit payloads including Constant nodes, and reject unused graph features."""
    if model.functions or model.training_info or model.graph.sparse_initializer:
        raise ValueError("Unexpected ONNX model feature in a static graph template.")
    for node in model.graph.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.TENSOR:
                yield attr.t
            elif attr.type == onnx.AttributeProto.TENSORS:
                yield from attr.tensors
            elif attr.type not in {
                onnx.AttributeProto.INT, onnx.AttributeProto.INTS, onnx.AttributeProto.FLOAT,
                onnx.AttributeProto.FLOATS, onnx.AttributeProto.STRING, onnx.AttributeProto.STRINGS,
            } or node.op_type == "Constant":
                raise ValueError(f"Unexpected {node.op_type} attribute: {attr.name}")


def inline_tensors(model):
    for tensor in model.graph.initializer:
        if tensor.data_location != onnx.TensorProto.EXTERNAL:
            yield tensor
    yield from attribute_tensors(model)


def packed_values(array):
    half = array.astype("<f2")
    if not np.isfinite(half).all():
        raise ValueError("FP16 storage overflow.")
    return half.astype("<f4")


def match_sources(sources, needed):
    matches = {}
    sizes = {size for _, size, _ in needed}
    for source_id, state, prefix in sources:
        for name, value in state.items():
            if prefix is not None and name.startswith("mask_estimators.") != prefix:
                continue
            source = value.detach().cpu().numpy()
            if source.dtype != np.float16 or source.size not in sizes:
                continue
            identity = tuple(range(source.ndim))
            for axes in permutations(identity):
                transposed = source.transpose(axes)
                candidate = key(transposed)
                if candidate in needed:
                    recipe = {"source": source_id, "name": name, "shape": list(source.shape)}
                    if axes != identity:
                        recipe["axes"] = list(axes)
                    matches.setdefault(candidate, recipe)
    return matches


def audit_fixed(model, proof):
    fixed = {tuple_key(tensor) for tensor in inline_tensors(proof)}
    for tensor in inline_tensors(model):
        if tuple_key(tensor) not in fixed:
            raise ValueError(f"Unmapped checkpoint-dependent ONNX constant: {tensor.name}")


def tuple_key(tensor):
    array = numpy_helper.to_array(tensor)
    return tuple(array.shape), key(array)


def write_template(model, target, manifest):
    target.mkdir(parents=True, exist_ok=True)
    graph = model.SerializeToString()
    compressed = gzip.compress(graph, mtime=0)
    if len(compressed) > 5_000_000:
        raise ValueError("Compressed graph template unexpectedly exceeds 5 MB.")
    (target / "graph.onnx.gz").write_bytes(compressed)
    manifest["graphSha256"] = digest(compressed)
    (target / "weights.json").write_text(json.dumps(manifest, separators=(",", ":")) + "\n")
    # Keep the independent exporter audit beside the input to the static build only.
    (target / "graph-audit.json").write_text(json.dumps({
        "graphSha256": manifest["graphSha256"],
        "inline": [fingerprint(tensor) for tensor in inline_tensors(model)],
    }, separators=(",", ":")) + "\n")


def extract(graph, proof, sources, checkpoints, target):
    """Externalize learned tensors, preserving the existing packed FP16 rounding."""
    initializers = {key(numpy_helper.to_array(t).astype("<f2")) for t in graph.graph.initializer
                    if t.data_type == FLOAT}
    matches = match_sources(sources, initializers)
    fixed = {tuple_key(tensor) for tensor in inline_tensors(proof)}
    entries = []
    offset = 0
    external = hashlib.sha256()
    for tensor in graph.graph.initializer:
        array = numpy_helper.to_array(tensor)
        recipe = matches.get(key(array.astype("<f2"))) if tensor.data_type == FLOAT else None
        if recipe is not None:
            data = packed_values(array).tobytes()
            external.update(data)
            onnx.external_data_helper.set_external_data(tensor, EXTERNAL, offset, len(data))
            tensor.ClearField("raw_data")
            entries.append({**recipe, "initializer": tensor.name})
            offset += len(data)
        elif (tuple(array.shape), key(array)) in fixed:
            if tensor.data_type == FLOAT:
                tensor.CopyFrom(numpy_helper.from_array(packed_values(array), tensor.name))
        else:
            raise ValueError(f"Unmapped initializer {tensor.name}: {array.shape} {array.dtype}")
    for tensor in attribute_tensors(graph):
        if tuple_key(tensor) not in fixed:
            raise ValueError(f"Unmapped checkpoint-dependent ONNX node constant: {tensor.name} {list(tensor.dims)}")
    if not entries:
        raise ValueError("No checkpoint tensors found.")
    write_template(graph, target, {
        "format": "pytorch-zip-v1", "checkpoints": checkpoints,
        "external": EXTERNAL, "externalBytes": offset, "externalSha256": external.hexdigest(),
        "tensors": entries,
    })
