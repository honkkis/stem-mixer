"""Export three SCNet-RoFormer masks (vocals, bass, drums) for FP32 browser inference."""
import argparse
import hashlib
from pathlib import Path
import importlib.util
import math
from tempfile import TemporaryDirectory
from types import MethodType

import onnx
import torch
import torch.nn.functional as F
import yaml

from prepare_mega53 import ROOT, download, bound_graph_concats, export_remote, pack_model

CACHE = ROOT / "models/scnet-roformer-source"
TARGET = ROOT / "models/scnet-roformer"
COMMIT = "1ad1194b6f99aa367087e2ea9102d304cc46517b"
SOURCE = "https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/" + COMMIT + "/models/scnet_roformer/scnet_roformer.py"
SOURCE_BLOB = "77d4193d63ba8fd55b3f1852ffd75ced8093bcc9"
RELEASE = "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.24/"
DOWNLOAD_PROXY = "https://gh-proxy.org/"
NAME = "scnet_roformer_fp16_musdb_moises_sdr_9.3759"
CHECKPOINT_SHA256 = "34e1d65708d77491012aeeda3c0a84a6e8da67bc967c75bc2fabcb7ed541f3cb"
STEMS = ("vocals", "bass", "drums")
SAMPLES = 352800


class ConfigLoader(yaml.SafeLoader):
    """Allow the upstream YAML's tuple notation without arbitrary Python objects."""


ConfigLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple",
    lambda loader, node: tuple(loader.construct_sequence(node, deep=True)),
)


def load_model(*, remote=False):
    from urllib.request import urlretrieve
    CACHE.mkdir(parents=True, exist_ok=True)
    source = CACHE / "scnet_roformer.py"
    def blob(path):
        data = path.read_bytes()
        return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    if not source.exists() or blob(source) != SOURCE_BLOB:
        temp = source.with_suffix(".partial")
        try:
            urlretrieve(SOURCE, temp)
            if blob(temp) != SOURCE_BLOB:
                raise ValueError("SCNet-RoFormer source checksum mismatch")
            temp.replace(source)
        finally:
            temp.unlink(missing_ok=True)
    spec = importlib.util.spec_from_file_location("pinned_scnet_roformer", source)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    config_path = download(RELEASE + NAME + ".yaml", CACHE / "config.yaml",
                           "b266174fc1333a3335f9808293d896df8878e7a73c0435b8bd1ea85e8f77de17")
    checkpoint = download(RELEASE + NAME + ".ckpt", CACHE / "model.ckpt",
                          CHECKPOINT_SHA256)
    config = yaml.load(config_path.read_text(), Loader=ConfigLoader)
    model = upstream.SCNetRoformer(**config["model"]).eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    model.load_state_dict(state, strict=True)
    assert model.nfft == 4096 and model.hop_length == 1024 and model.audio_channels == 2
    assert all(name in model.sources for name in STEMS)
    if remote:
        url = RELEASE + NAME + ".ckpt"
        source = {"url": url, "downloadUrl": DOWNLOAD_PROXY + url, "filename": NAME + ".ckpt",
                  "bytes": checkpoint.stat().st_size, "sha256": CHECKPOINT_SHA256,
                  "label": "SCNet-RoFormer"}
        return model, upstream, state, source
    return model, upstream


class RealFourier(torch.nn.Module):
    """Fixed-size orthonormal RFFT/iRFFT expressed as real matrix multiplies."""
    def __init__(self, frames, inverse):
        super().__init__()
        self.inverse = inverse
        phase = (2 * math.pi / frames) * torch.arange(frames, dtype=torch.float64)[:, None] * torch.arange(frames // 2 + 1, dtype=torch.float64)[None, :]
        cosine = phase.cos() / math.sqrt(frames)
        sine = -phase.sin() / math.sqrt(frames)
        sine[:, 0] = 0
        sine[:, -1] = 0
        if inverse:
            scale = torch.full((frames // 2 + 1,), 2., dtype=torch.float64)
            scale[0] = scale[-1] = 1.
            cosine = (cosine * scale).T.contiguous()
            sine = (sine * scale).T.contiguous()
        self.register_buffer("cosine", cosine.float())
        self.register_buffer("sine", sine.float())

    def forward(self, x):
        if self.inverse:
            real, imag = x.chunk(2, dim=1)
            return real @ self.cosine + imag @ self.sine
        return torch.cat((x @ self.cosine, x @ self.sine), dim=1)


class MaskCore(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, spectrum):
        x = self.model.first_conv(spectrum)
        skips, lengths, original = [], [], []
        for layer in self.model.encoder:
            x, skip, sizes, initial = layer(x)
            skips.append(skip)
            lengths.append(sizes)
            original.append(initial)
        x = self.model.separation_net(x)
        masks = []
        for source in STEMS:
            y = x
            for level, (fusion, up) in enumerate(self.model.decoders[source]):
                depth = len(skips) - 1 - level
                y = up(fusion(y, skips[depth]), lengths[depth], original[depth])
            masks.append(F.glu(y, dim=1))
        return torch.stack(masks, dim=1)


def patch_attention(model, upstream):
    def forward(attention, x):
        x = attention.norm(x)
        q, k, v = upstream.rearrange(attention.to_qkv(x),
                                    "b n (qkv h d) -> qkv b h n d", qkv=3, h=attention.heads)
        if attention.rotary_embed is not None:
            q, k = upstream.rotate_queries_and_keys_exact(attention.rotary_embed, q, k)
        kt = k.transpose(-2, -1)
        # Limit the score tensor along its query dimension while retaining every key.
        rows = 16
        out = torch.cat([((q[..., i:i+rows, :] @ kt) * attention.scale).softmax(-1) @ v
                         for i in range(0, q.shape[-2], rows)], dim=-2)
        out = out * upstream.rearrange(attention.to_gates(x), "b n h -> b h n 1").sigmoid()
        return attention.to_out(upstream.rearrange(out, "b h n d -> b n (h d)"))
    for module in model.modules():
        if isinstance(module, upstream.Attention):
            module.forward = MethodType(forward, module)


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    torch.manual_seed(53)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", action="store_true", help="Also generate a weight-free graph and mapping")
    args = parser.parse_args()
    model, upstream, *remote = load_model(remote=args.remote)
    frames = math.ceil(SAMPLES / model.hop_length) + model.nfft // model.hop_length - 1
    frames += frames % 2
    assert frames == 348
    audio = torch.randn(1, 2, SAMPLES) * 0.1
    spec = model.stft(audio, frames)
    spectrum = torch.view_as_real(spec).permute(0, 1, 4, 2, 3).reshape(1, 4, 2048, frames)
    ids = [model.sources.index(name) for name in STEMS]
    reference = model(audio, active_stem_ids=ids)
    model.decoders = torch.nn.ModuleDict({name: model.decoders[name] for name in STEMS})
    model.sources = list(STEMS)
    core = MaskCore(model).eval()
    expected = core(spectrum)
    for i, original in enumerate(model.separation_net.feature_conversion):
        transform = RealFourier(frames, original.inverse)
        example = torch.randn(1, 4 if original.inverse else 2, 3, frames // 2 + 1 if original.inverse else frames)
        # The upstream inverse conversion splits at its configured channel count.
        if original.inverse:
            example = torch.randn(1, original.channels, 2, frames // 2 + 1)
        torch.testing.assert_close(transform(example), original(example), atol=2e-5, rtol=2e-5)
        model.separation_net.feature_conversion[i] = transform
    patch_attention(model, upstream)
    masks = core(spectrum)
    torch.testing.assert_close(masks, expected, atol=3e-4, rtol=3e-4)
    complex_masks = torch.view_as_complex(masks.reshape(1, 3, 2, 2, 2048, frames).permute(0, 1, 2, 4, 5, 3).contiguous())
    actual = model.istft(spec.unsqueeze(1) * complex_masks, SAMPLES)
    torch.testing.assert_close(actual, reference, atol=3e-4, rtol=3e-4)
    TARGET.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT / "models") as folder:
        raw = Path(folder) / "raw.onnx"
        torch.onnx.export(core, (spectrum,), str(raw), input_names=["spectrum"],
                          output_names=["masks"], opset_version=17, dynamo=False)
        graph = onnx.load(raw)
        bound_graph_concats(graph)
        onnx.checker.check_model(graph)
        pack_model(graph, TARGET)
        if remote:
            state, source = remote
            export_remote(core, spectrum, raw, [("scnet", state, None)], {"scnet": source}, TARGET)
    print(f"SCNet-RoFormer three-head graph written to {TARGET}")


if __name__ == "__main__":
    main()
