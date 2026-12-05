"""Compare JavaScript reconstruction byte-for-byte with the existing exports."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

RECONSTRUCT = """
import { readFile, writeFile } from 'node:fs/promises';
import { reconstructModel } from './browser-model.js';
const [manifestPath, outputPath, ...sourcePaths] = process.argv.slice(1);
const manifest = JSON.parse(await readFile(manifestPath, 'utf8'));
const sources = Object.values(manifest.checkpoints ?? { htdemucs: manifest.checkpoint });
const paths = new Map(sources.map((source, i) => [source.url, sourcePaths[i]]));
const [{ data }] = await reconstructModel(manifest, {
  request: async url => new Response(await readFile(paths.get(url))),
});
await writeFile(outputPath, data);
"""


def verify(mega53):
    model = "Mega 53" if mega53 else "HTDemucs"
    folder = MODELS / ("remote/mega53" if mega53 else "browser")
    reference_path = MODELS / ("mega53/graph.onnx" if mega53 else "htdemucs-fp32.onnx")
    reference = onnx.load(reference_path, load_external_data=False)
    template = onnx.load_model_from_string(gzip.decompress((folder / "graph.onnx.gz").read_bytes()))
    manifest = json.loads((folder / "weights.json").read_text())
    source_paths = (
        [MODELS / "mega53-source" / f"{stem}.ckpt" for stem in manifest["checkpoints"]] if mega53
        else [MODELS / manifest["checkpoint"]["filename"]]
    )
    with TemporaryDirectory() as directory:
        assembled = Path(directory) / "external.bin"
        subprocess.run(["node", "--input-type=module", "-e", RECONSTRUCT,
                        folder / "weights.json", assembled, *source_paths], cwd=ROOT, check=True)
        shards = {}
        with assembled.open("rb") as stream:
            for candidate, original in zip(template.graph.initializer, reference.graph.initializer, strict=True):
                assert candidate.name == original.name
                if original.data_location == onnx.TensorProto.EXTERNAL:
                    fields = {e.key: e.value for e in original.external_data}
                    shard = reference_path.parent / fields["location"]
                    if shard not in shards:
                        shards[shard] = shard.read_bytes()
                    offset, length = int(fields["offset"]) // 2, int(fields["length"]) // 2
                    expected = np.frombuffer(shards[shard], "<f2", length // 2, offset).astype("<f4").tobytes()
                else:
                    expected = numpy_helper.to_array(original).tobytes()
                if candidate.data_location == onnx.TensorProto.EXTERNAL:
                    actual = stream.read(len(expected))
                else:
                    actual = numpy_helper.to_array(candidate).tobytes()
                assert actual == expected, original.name
            assert not stream.read(1)
        assert [node.SerializeToString() for node in template.graph.node] == [
            node.SerializeToString() for node in reference.graph.node
        ]
        print(f"{model}: {assembled.stat().st_size:,} reconstructed bytes match the existing FP32 export.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mega53", action="store_true", help="Compare the remote Mega 53 export")
    verify(parser.parse_args().mega53)
