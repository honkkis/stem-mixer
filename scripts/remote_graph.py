"""Audit inline ONNX tensors and write a verified static graph template."""
import gzip
import hashlib
import json

import onnx
from onnx import numpy_helper

EXTERNAL = "checkpoint.bin"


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
