"""Serve this prototype only on loopback, including the headers needed by WASM threads."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from importlib.util import find_spec
import os
from threading import Lock

ROOT = Path(__file__).resolve().parent
FFT_PATH = "/node_modules/fft.js/lib/fft.js"


MIX_SHAPE = (1, 2, 343980)
SPEC_SHAPE = (1, 4, 2048, 336)
MIX_FLOATS = 2 * 343980
REQUEST_BYTES = 4 * (MIX_FLOATS + 4 * 2048 * 336)


class NativeInference:
    def __init__(self):
        self.session = None
        self.lock = Lock()

    def run(self, stream, response):
        import numpy as np
        import onnxruntime as ort

        with self.lock:
            data = stream.read(REQUEST_BYTES)
            if len(data) != REQUEST_BYTES:
                raise ValueError("Incomplete inference input.")
            if self.session is None:
                options = ort.SessionOptions()
                options.intra_op_num_threads = min(4, os.cpu_count() or 1)
                options.enable_cpu_mem_arena = False
                options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
                model = ROOT / "models/htdemucs-fp32.onnx"
                self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
            inputs = np.frombuffer(data, dtype="<f4")
            output = self.session.run(["time", "stft"], {
                "mix": inputs[:MIX_FLOATS].reshape(MIX_SHAPE),
                "spectrum": inputs[MIX_FLOATS:].reshape(SPEC_SHAPE),
            })
            response(output)


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript", ".wasm": "application/wasm"}

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()

    def do_POST(self):
        if self.path != "/native/infer" or self.server.native is None:
            self.send_error(404)
            return
        origin = f"http://127.0.0.1:{self.server.server_port}"
        if self.headers.get("Origin") != origin:
            self.send_error(403)
            return
        if (self.headers.get("Content-Type") != "application/octet-stream" or
                self.headers.get("Content-Length") != str(REQUEST_BYTES)):
            self.send_error(400, "Invalid inference request.")
            return
        try:
            self.server.native.run(self.rfile, self.write_tensors)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as error:
            self.log_error("Native inference failed: %s", error)
            self.send_error(500, "Native inference failed.")

    def write_tensors(self, tensors):
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(sum(tensor.nbytes for tensor in tensors)))
        self.end_headers()
        for tensor in tensors:
            self.wfile.write(memoryview(tensor.astype("<f4", copy=False)).cast("B"))

    def send_head(self):
        if self.path == "/native/status":
            self.send_response(204 if self.server.native is not None else 404)
            self.end_headers()
            return None
        # fft.js ships a CommonJS build. Wrap it locally without a separate bundler.
        if self.path == FFT_PATH:
            from io import BytesIO

            source = (ROOT / FFT_PATH.lstrip("/")).read_bytes()
            payload = b"const module = {exports: {}};\n" + source + b"\nexport default module.exports;\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/javascript")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            return BytesIO(payload)
        return super().send_head()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=5199, type=int)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=str(ROOT))) as server:
        server.native = NativeInference() if find_spec("onnxruntime") and find_spec("numpy") else None
        print(f"Open http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
