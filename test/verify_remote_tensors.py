"""Compare HTDemucs's JavaScript reconstruction byte-for-byte with the FP32 export."""
import gzip
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
REFERENCE = MODELS / "htdemucs-fp32.onnx"
BROWSER = MODELS / "browser"

RECONSTRUCT = """
import { readFile, writeFile } from 'node:fs/promises';
import { reconstructModel } from './browser-model.js';
const [manifestPath, sourcePath, outputPath] = process.argv.slice(1);
const manifest = JSON.parse(await readFile(manifestPath, 'utf8'));
const [{ data }] = await reconstructModel(manifest, {
  request: async () => new Response(await readFile(sourcePath)),
});
await writeFile(outputPath, data);
"""


def main():
    reference = onnx.load(REFERENCE)
    template = onnx.load_model_from_string(gzip.decompress((BROWSER / "graph.onnx.gz").read_bytes()))
    manifest = json.loads((BROWSER / "weights.json").read_text())
    with TemporaryDirectory() as directory:
        assembled = Path(directory) / "external.bin"
        subprocess.run(["node", "--input-type=module", "-e", RECONSTRUCT,
                        BROWSER / "weights.json", MODELS / manifest["checkpoint"]["filename"], assembled],
                       cwd=ROOT, check=True)
        with assembled.open("rb") as stream:
            for candidate, original in zip(template.graph.initializer, reference.graph.initializer, strict=True):
                assert candidate.name == original.name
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
        print(f"HTDemucs: {assembled.stat().st_size:,} reconstructed bytes match the existing FP32 export.")


if __name__ == "__main__":
    main()
