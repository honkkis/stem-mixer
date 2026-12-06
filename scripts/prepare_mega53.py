"""Export the five Mega 53 mask heads over one shared RoFormer trunk."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import numpy as np
import onnx
from onnx import numpy_helper
import torch

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "models/mega53-source"
TARGET = ROOT / "models/mega53"
UPSTREAM = ("https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/"
            "a939b38dcf606c6e444aadacd133ef741e4df507/")
HUB = ("https://huggingface.co/noblebarkrr/BS-Roformer-MVSep-Mega-53-stems/resolve/"
       "26e80a71fdf63069fd5eb1e431807b7dad24d5c8/v1/")
SOURCE = {
    "bs_roformer.py": "a6f670325cdb8a7a212914f62602119b23eb888df9bcfe4a85f9be74728b3ef4",
    "attend.py": "9e2bc619b93482c61bf18b807f170c5a95f94a68dc7832171b3377d8114ad661",
}
HEADS = {
    "drums": "abfa64203417f0874aa3936320b1666364ef1badd917f5613a3017d0ea73c7a2",
    "bass": "b17600dd1c2027a72ab34180ff6191d3bdeb786db9fbb13c58337c33fc10163c",
    "vocal": "917580ad6a1bab75d1b438db537ab98387839efb1809e5a50c78b7afdb96c8af",
    "guitar": "9e4524d60cc7eb01eae4048ecda6e3fbf9a9a404e12838f4ed58b8dfb733762d",
    "piano": "8e58ad544386136028ec1f5764bb95a235235492144112d94782ff1333905fe9",
}
FRAMES = 257
FEATURES = 4100


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url, path, digest):
    if path.exists() and sha(path) == digest:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    try:
        urlretrieve(url, temporary)
        if sha(temporary) != digest:
            raise ValueError(f"Checksum mismatch: {url}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def load_model(heads=HEADS, *, sources=None, checkpoints=None):
    folder = CACHE / "models/bs_roformer"
    for filename, digest in SOURCE.items():
        relative = f"models/bs_roformer/{filename}"
        download(UPSTREAM + relative, folder / filename, digest)
    sys.path.insert(0, str(CACHE))
    from models.bs_roformer.bs_roformer import BSRoformer

    model = BSRoformer(dim=256, depth=12, stereo=True, num_stems=len(heads), dim_head=64,
                      heads=8, time_transformer_depth=1, freq_transformer_depth=1,
                      mask_estimator_depth=2, mlp_expansion_factor=2, flash_attn=False)
    merged, trunk = {}, {}
    for index, (stem, digest) in enumerate(heads.items()):
        filename = f"bs_mega_53stem_{stem}_mvsep.ckpt"
        url = HUB + filename
        path = download(url, CACHE / f"{stem}.ckpt", digest)
        if checkpoints is not None:
            checkpoints[stem] = {"url": url, "filename": filename, "bytes": path.stat().st_size,
                                 "sha256": digest, "label": f"Mega 53 {stem}"}
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = state.get("state_dict", state)
        if sources is not None:
            if index == 0:
                sources.append((stem, state, False))
            sources.append((stem, state, True))
        shared = {key: value for key, value in state.items() if not key.startswith("mask_estimators.")}
        if index == 0:
            trunk = shared
            merged.update(trunk)
        elif shared.keys() != trunk.keys() or any(not torch.equal(value, trunk[key]) for key, value in shared.items()):
            raise ValueError(f"{stem} checkpoint differs in the shared transformer or band split.")
        head_state = {key.replace("mask_estimators.0.", f"mask_estimators.{index}.", 1): value
                 for key, value in state.items() if key.startswith("mask_estimators.0.")}
        merged.update(head_state)
    model.load_state_dict(merged)
    return model.eval()


def tiled_attention(q, k, v):
    scale = q.shape[-1] ** -0.5
    keys = k.transpose(-2, -1)
    rows = 32 if q.shape[-2] > 64 else q.shape[-2]
    return torch.cat([((q[..., start:start + rows, :] @ keys) * scale).softmax(dim=-1) @ v
                           for start in range(0, q.shape[-2], rows)], dim=-2)


def transformer_features(model, x):
    batch, frames, bands, dim = x.shape
    for time, freq in model.layers:
        x = time(x.transpose(1, 2).reshape(batch * bands, frames, dim))
        x = x.reshape(batch, bands, frames, dim).transpose(1, 2)
        x = freq(x.reshape(batch * frames, bands, dim)).reshape(batch, frames, bands, dim)
    return model.final_norm(x)


class MaskCore(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, spectrum):
        band_split = self.model.band_split
        bands_in = []
        start = 0
        for width, projection in zip(band_split.dim_inputs, band_split.to_features, strict=True):
            bands_in.append(projection(spectrum[..., start:start + width]).unsqueeze(-2))
            start += width
        x = transformer_features(self.model, torch.cat(bands_in, dim=-2))
        masks = []
        for head in self.model.mask_estimators:
            masks.append(torch.cat([mlp(x[..., band, :]) for band, mlp in enumerate(head.to_freqs)], -1))
        return torch.stack(masks, dim=1)


def bound_graph_concats(graph):
    # Each input and the output consume a storage binding on WebGPU.
    nodes = []
    for index, node in enumerate(graph.graph.node):
        if node.op_type == "Concat" and len(node.input) > 4:
            axis = next(attribute.i for attribute in node.attribute if attribute.name == "axis")
            inputs = list(node.input)
            level = 0
            while len(inputs) > 4:
                by_group = []
                for start in range(0, len(inputs), 4):
                    group = inputs[start:start + 4]
                    if len(group) == 1:
                        by_group.extend(group)
                        continue
                    name = f"mega53_concat_{index}_{level}_{start}"
                    nodes.append(onnx.helper.make_node("Concat", group, [name], name=name, axis=axis))
                    by_group.append(name)
                inputs = by_group
                level += 1
            del node.input[:]
            node.input.extend(inputs)
        nodes.append(node)
    del graph.graph.node[:]
    graph.graph.node.extend(nodes)


def pack_model(graph, target):
    manifest = []
    data = bytearray()

    def flush():
        name = f"weights-{len(manifest)}.f16"
        path = target / name
        path.write_bytes(data)
        manifest.append({"file": name, "bytes": len(data), "sha256": sha(path)})
        data.clear()

    for tensor in graph.graph.initializer:
        if tensor.data_type != onnx.TensorProto.FLOAT:
            continue
        values = numpy_helper.to_array(tensor)
        half = values.astype("<f2")
        if not np.isfinite(half).all():
            raise ValueError(f"FP16 storage overflow: {tensor.name}")
        if len(data) + half.nbytes > 32 * 1024**2:
            flush()
        onnx.external_data_helper.set_external_data(
            tensor, f"weights-{len(manifest)}.f16", offset=2 * len(data), length=2 * half.nbytes,
        )
        tensor.ClearField("raw_data")
        data.extend(half.tobytes())
    if data:
        flush()
    (target / "graph.onnx").write_bytes(graph.SerializeToString())
    (target / "weights.json").write_text(json.dumps({"files": manifest}, indent=2) + "\n")


def export_remote(core, spectrum, raw, sources, checkpoints, target):
    from rotary_embedding_torch import RotaryEmbedding

    from remote_graph import extract

    proof_path = raw.with_name("proof.onnx")
    with torch.no_grad():
        # Both exports reuse rotary tables. Regenerate those in the audit from
        # the architecture's fixed frequencies after proving exact FP16 parity.
        rotary = [module for module in core.modules() if isinstance(module, RotaryEmbedding)]
        fixed = []
        for module in rotary:
            frequency = RotaryEmbedding(dim=2 * module.freqs.numel()).freqs.half().float()
            if module.learned_freq or not torch.equal(module.freqs, frequency):
                raise ValueError("Mega 53 rotary frequencies do not match the fixed architecture.")
            fixed.append((module, frequency, module.cached_freqs_seq_len))
        for parameter in core.parameters():
            parameter.zero_()
        for module, frequency, length in fixed:
            module.freqs.copy_(frequency)
            module.cached_freqs.zero_()
            module.cached_freqs_seq_len = 0
            module(torch.arange(length, dtype=torch.float32), seq_len=length)
        torch.onnx.export(core, (spectrum,), str(proof_path), input_names=["spectrum"],
                          output_names=["masks"], opset_version=17, dynamo=False)
    graph = onnx.load(raw)
    bound_graph_concats(graph)
    extract(graph, onnx.load(proof_path), sources, checkpoints, ROOT / "models/remote" / target.name)
    print(f"Remote model template written for {target.name}", flush=True)


def main():
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--guitar-piano', action='store_true', help='Export only the two hybrid-model heads')
    parser.add_argument("--remote", action="store_true", help="Also generate a weight-free graph and mapping")
    args = parser.parse_args()
    heads = {k: HEADS[k] for k in ('guitar', 'piano')} if args.guitar_piano else HEADS
    target = ROOT / 'models/mega53-gp' if args.guitar_piano else TARGET
    sources, checkpoints = [], {}
    model = load_model(heads, sources=sources if args.remote else None, checkpoints=checkpoints if args.remote else None)
    core = MaskCore(model).eval()
    torch.manual_seed(53)
    spectrum = torch.randn(1, FRAMES, FEATURES)
    with TemporaryDirectory(dir=ROOT / "models") as folder, torch.no_grad():
        raw = Path(folder) / "raw.onnx"
        features = transformer_features(model, model.band_split(spectrum))
        expected = torch.stack([head(features) for head in model.mask_estimators], dim=1)
        for time, freq in model.layers:
            for transformer in (time, freq):
                for attention, _ in transformer.layers:
                    attention.attend.forward = tiled_attention
        torch.testing.assert_close(core(spectrum), expected, atol=1e-4, rtol=1e-4)
        torch.onnx.export(core, (spectrum,), str(raw), input_names=["spectrum"],
                          output_names=["masks"], opset_version=17, dynamo=False)
        graph = onnx.load(raw)
        bound_graph_concats(graph)
        onnx.checker.check_model(graph)
        target.mkdir(exist_ok=True)
        pack_model(graph, target)
        print(f"Mega 53 model written to {target}", flush=True)
        if args.remote:
            export_remote(core, spectrum, raw, sources, checkpoints, target)


if __name__ == "__main__":
    main()
