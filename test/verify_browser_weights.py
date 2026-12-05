"""Compare static browser-assembled stems with the existing FP32 ONNX export."""
import argparse
from array import array
from contextlib import contextmanager
from functools import partial
from http.cookies import SimpleCookie
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import urlsplit
import wave

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = "https://huggingface.co/adefossez/HTDemucs-6s/resolve/"


class Handler(SimpleHTTPRequestHandler):
    def send_head(self):
        if urlsplit(self.path).path.startswith("/assembled/models/browser/"):
            cookies = SimpleCookie(self.headers.get("Cookie", ""))
            session = cookies.get("preview_session")
            if session is None or session.value != "test":
                self.send_error(401, "Preview authentication required")
                return None
        return super().send_head()

    def translate_path(self, path):
        parts = urlsplit(path).path.split("/", 2)
        if parts[1:] == ["assembled", "test/checkpoint_cache_browser.mjs"]:
            return str(ROOT / "test/checkpoint_cache_browser.mjs")
        if len(parts) == 3 and parts[1] in {"assembled", "reference"}:
            # The separator's WAV controls are the parity fixture. The public
            # build opens the project mixer instead.
            if parts[2] in {"", "index.html", "app.js", "style.css"}:
                return str(ROOT / (parts[2] or "index.html"))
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
      const header = new DataView(wav);
      if (header.getUint16(22, true) !== 2 || header.getUint32(24, true) !== 44100 ||
          wav.byteLength !== 44 + 44100 * 2 * 4) {
        throw new Error(`Invalid stereo WAV in ${link.download}`);
      }
      const samples = new Float32Array(wav, 44);
      if (samples.some(value => !Number.isFinite(value)) || !samples.some(value => value !== 0)) {
        throw new Error(`Invalid audio in ${link.download}`);
      }
      const sha256 = await crypto.subtle.digest('SHA-256', wav);
      return [link.download, Array.from(new Uint8Array(sha256))];
    })))""")


def verify_cors(page):
    probe = "https://honkkis.github.io/stem-mixer/__cors_probe__"
    page.route(probe, lambda route: route.fulfill(content_type="text/html", body="<title>CORS probe</title>"))
    page.goto(probe)
    checkpoint = CHECKPOINT + "3c5ee475be622df764938de97e4281a7b07ffa58/5c90dfd2.safetensors"
    result = page.evaluate("""async url => {
      const response = await fetch(url, { credentials: 'omit', signal: AbortSignal.timeout(30000) });
      const result = [response.status, response.type, response.redirected,
        Number(response.headers.get('content-length'))];
      await response.body?.cancel();
      return result;
    }""", checkpoint)
    assert result == [200, "cors", True, 54_885_744], result
    print("The pinned checkpoint and CDN redirect allow CORS from an HTTPS browser origin.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser")
    parser.add_argument("--mode", default="wasm", choices=("wasm", "webgpu-fp32"))
    parser.add_argument("--browser-arg", action="append", default=[])
    parser.add_argument("--proxy", default=os.environ.get("HTTPS_PROXY"))
    parser.add_argument("--skip-if-no-hardware", action="store_true")
    parser.add_argument("--ignore-https-errors", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as directory, site() as origin, sync_playwright() as playwright:
        audio = Path(directory) / "test.wav"
        make_audio(audio)
        chromium_args = args.browser_arg[:]
        if args.proxy:
            chromium_args.extend([f"--proxy-server={args.proxy}", "--proxy-bypass-list=127.0.0.1;localhost"])
        browser = playwright.chromium.launch(executable_path=args.browser, args=chromium_args)
        page = browser.new_page(ignore_https_errors=args.ignore_https_errors)
        page.context.add_cookies([{
            "name": "preview_session", "value": "test", "url": origin, "httpOnly": True,
        }])
        remote_only = "export const remoteOnly = true;" in (ROOT / "dist/model-source.js").read_text()
        routes = ("/", "/stem-mixer/") if remote_only else ("/stem-mixer/",)
        for route in routes:
            page.goto(origin + route)
            page.wait_for_url(origin + ("/" if remote_only else route))
            assert page.title() == "Stem Mixer"
            assert page.locator("#file").is_visible()
            assert page.get_by_text("For scientific purposes only.", exact=True).is_visible()
            page.wait_for_function("!document.querySelector('#file').disabled")
        page.goto(origin + "/assembled/")
        if args.skip_if_no_hardware and args.mode == "webgpu-fp32" and not page.evaluate(
            """async () => {
              const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
              return Boolean(adapter && !adapter.info.isFallbackAdapter);
            }"""
        ):
            print("Hardware WebGPU is unavailable. Skipped hardware parity.")
            browser.close()
            return
        verify_cors(page)
        page.goto(origin + "/assembled/")
        assert page.evaluate("""async () => {
          const { verifyCache } = await import('./test/checkpoint_cache_browser.mjs');
          return (await verifyCache()).attempts === 2;
        }""")
        print("Checkpoint cache passed concurrent reuse, size and digest validation, cancellation and local import.", flush=True)
        assert page.evaluate("""async () =>
          (await fetch('./models/browser/weights.json', { credentials: 'omit' })).status === 401
        """), "The test server must require a session for model assets."
        requests = []
        page.on("request", lambda request: requests.append((request.method, request.url)))
        assembled = separate(page, origin + "/assembled/", args.mode, audio)
        assert sum(url.startswith(CHECKPOINT) for _, url in requests) == 1, requests
        assert all(method == "GET" for method, _ in requests)
        assert all("/native/" not in url and not url.endswith("htdemucs-fp32.onnx") for _, url in requests)
        assert all(
            url.endswith(("/graph.onnx.gz", "/weights.json"))
            for _, url in requests if url.startswith(origin + "/assembled/models/")
        ), requests
        print(f"Loaded authenticated graph assets, downloaded the pinned checkpoint, "
              f"and separated six stems ({args.mode}).", flush=True)
        requests.clear()
        warm = separate(page, origin + "/assembled/", args.mode, audio)
        assert assembled == warm and not any(url.startswith(CHECKPOINT) for _, url in requests)
        page.locator("#clear-model-cache").click()
        page.wait_for_function("document.querySelector('#status').textContent === 'Downloaded checkpoints cleared.'")
        print("Warm cache reused verified bytes without a second checkpoint request.", flush=True)
        page.goto("about:blank")
        reference = separate(page, origin + "/reference/", args.mode, audio)
        assert assembled == reference, "Stem WAV bytes differ from the existing ONNX export."
        print("All six WAV outputs are byte-identical to the existing FP32 ONNX export.")
        browser.close()


if __name__ == "__main__":
    main()
