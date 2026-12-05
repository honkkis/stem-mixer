"""Compare static browser-assembled stems with the existing FP32 ONNX export."""
import argparse
from array import array
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import urlsplit
import wave

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = "https://huggingface.co/adefossez/HTDemucs-6s/resolve/"


class Handler(SimpleHTTPRequestHandler):
    def translate_path(self, path):
        parts = urlsplit(path).path.split("/", 2)
        if len(parts) == 3 and parts[1] in {"assembled", "reference"}:
            if parts[1] == "reference":
                overrides = {
                    "model-source.js": ROOT / "model-source.js",
                    "models/htdemucs-fp32.onnx": ROOT / "models/htdemucs-fp32.onnx",
                }
                if parts[2] in overrides:
                    return str(overrides[parts[2]])
            return super().translate_path("/" + parts[2])
        return super().translate_path(path)


@contextmanager
def site():
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=ROOT / "dist")) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def make_audio(path):
    with wave.open(str(path), "wb") as track:
        track.setparams((2, 2, 44100, 0, "NONE", "not compressed"))
        samples = array("h")
        for index in range(44100):
            time = index / 44100
            envelope = math.sin(math.pi * time) ** 2
            for frequency in (220, 330):
                signal = math.sin(2 * math.pi * frequency * time) + 0.2 * math.sin(2 * math.pi * 880 * time)
                samples.append(round(8000 * envelope * signal))
        track.writeframes(samples.tobytes())


def separate(page, url, mode, audio):
    page.goto(url)
    page.locator("#audio").set_input_files(audio)
    page.locator("#mode").select_option(mode)
    page.locator("#separate").click()
    page.wait_for_function(
        "() => document.querySelector('#cancel').hidden",
        timeout=240_000,
    )
    stems = page.locator("#tracks a[download]")
    if stems.count() != 6:
        raise RuntimeError(page.locator("#status").inner_text())
    return stems.evaluate_all("""async links => Object.fromEntries(await Promise.all(links.map(async link => {
      const wav = await fetch(link.href).then(response => response.arrayBuffer());
      const samples = new Float32Array(wav, 44);
      if (samples.some(value => !Number.isFinite(value)) || !samples.some(value => value !== 0)) {
        throw new Error(`Invalid audio in ${link.download}`);
      }
      const sha256 = await crypto.subtle.digest('SHA-256', wav);
      return [link.download, Array.from(new Uint8Array(sha256))];
    })))""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser")
    parser.add_argument("--mode", default="wasm", choices=("wasm", "webgpu-fp32"))
    parser.add_argument("--browser-arg", action="append", default=[])
    parser.add_argument("--proxy")
    parser.add_argument("--ignore-https-errors", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as directory, site() as origin, sync_playwright() as playwright:
        audio = Path(directory) / "test.wav"
        make_audio(audio)
        proxy = {"server": args.proxy, "bypass": "127.0.0.1"} if args.proxy else None
        browser = playwright.chromium.launch(executable_path=args.browser, proxy=proxy, args=args.browser_arg)
        page = browser.new_page(ignore_https_errors=args.ignore_https_errors)
        requests = []
        page.on("request", lambda request: requests.append((request.method, request.url)))
        assembled = separate(page, origin + "/assembled/", args.mode, audio)
        assert any(url.startswith(CHECKPOINT) for _, url in requests), requests
        assert all(method == "GET" for method, _ in requests)
        assert all("/native/" not in url and not url.endswith("htdemucs-fp32.onnx") for _, url in requests)
        print(f"Downloaded the pinned Hugging Face checkpoint and separated six stems ({args.mode}).", flush=True)
        page.goto("about:blank")
        reference = separate(page, origin + "/reference/", args.mode, audio)
        assert assembled == reference, "Stem WAV bytes differ from the existing ONNX export."
        print("All six WAV outputs are byte-identical to the existing FP32 ONNX export.")
        browser.close()


if __name__ == "__main__":
    main()
