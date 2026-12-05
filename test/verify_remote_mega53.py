"""Verify the Mega 53 and hybrid mixers from their pinned checkpoints."""
import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright

from verify_browser_weights import make_audio, site

CHECKPOINT_HOST = "https://huggingface.co/noblebarkrr/BS-Roformer-MVSep-Mega-53-stems/resolve/"


def verify_gpu_retry(browser, origin, audio, ignore_https_errors=False):
    page = browser.new_page(ignore_https_errors=ignore_https_errors)
    page.add_init_script("""(() => {
      Object.defineProperty(navigator, 'gpu', { value: {
        requestAdapter: async () => ({ info: { isFallbackAdapter: false } }),
      } });
      localStorage.setItem('htdemucs-stem-mixer:backend', 'webgpu-fp32');
      const setTimeoutOriginal = window.setTimeout;
      window.setTimeout = (callback, delay, ...args) =>
        setTimeoutOriginal(callback, delay === 25000 ? 100 : delay, ...args);
      window.Worker = class {
        postMessage({ mode, model, left, right }, transfer) {
          const samples = structuredClone({ left, right }, { transfer });
          if (mode === 'webgpu-fp32') {
            this.onmessage({ data: { type: 'model-download', gpuPhase: 'startup',
              message: 'Checking WebGPU adapter…' } });
            return;
          }
          if (model !== 'hybrid' || !samples.left.some(value => value !== 0)) {
            throw new Error('The retry lost its original audio or model.');
          }
          queueMicrotask(() => this.onmessage({ data: { type: 'result',
            channels: [...Array(5)].flatMap(() => [samples.left.slice(), samples.right.slice()])
              .concat([samples.left, samples.right]) } }));
        }
        terminate() {}
      };
    })();""")
    page.goto(origin + "/")
    expect(page.locator("#separation-model")).to_have_value("hybrid")
    page.locator("#file").set_input_files(audio)
    expect(page.locator("#status")).to_have_text("Project saved on this device.")
    expect(page.locator("#backend-status")).to_contain_text("Retried this file with WASM")
    assert page.locator("#stems .stem").count() == 6
    print("A stalled WebGPU worker restarted on WASM with the original audio.", flush=True)
    page.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="Test a deployed mixer instead of dist")
    parser.add_argument("--browser")
    parser.add_argument("--model", default="mega53", choices=("mega53", "hybrid"))
    parser.add_argument("--mode", default="wasm", choices=("wasm", "webgpu-fp32"))
    parser.add_argument("--ignore-https-errors", action="store_true")
    args = parser.parse_args()
    hosting = nullcontext(args.url.rstrip("/")) if args.url else site()
    with TemporaryDirectory() as directory, hosting as origin, sync_playwright() as playwright:
        clip = Path(directory) / "fixture.wav"
        audio = clip.with_suffix(".mp3")
        make_audio(clip)
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", clip, audio], check=True)

        proxy = os.environ.get("HTTPS_PROXY")
        launch = [f"--proxy-server={proxy}", "--proxy-bypass-list=127.0.0.1;localhost"] if proxy else []
        browser = playwright.chromium.launch(executable_path=args.browser, args=launch)
        if args.model == "hybrid":
            verify_gpu_retry(browser, origin, audio, args.ignore_https_errors)
        page = browser.new_page(ignore_https_errors=args.ignore_https_errors)
        # A previous visit to the HTDemucs page may have stored this preference.
        page.add_init_script("localStorage.setItem('stem-separation:model', 'htdemucs');")
        requests = []
        page.on("request", lambda request: requests.append((request.method, request.url)))
        page.goto(origin + "/")
        selector = page.locator("#separation-model")
        expect(selector).to_be_enabled()
        expect(selector).to_have_value(args.model)
        print(f"{args.model} is selected even with an existing HTDemucs preference.", flush=True)

        page.get_by_role("button", name="Settings").click()
        page.locator("#backend").select_option(args.mode)
        page.keyboard.press("Escape")
        page.locator("#file").set_input_files(audio)
        if args.model == "hybrid":
            expect(page.locator("#status")).to_contain_text("SCNet-RoFormer ·", timeout=60_000)
            expect(page.locator("#progress")).to_be_visible()
            page.wait_for_function("""() =>
              /SCNet-RoFormer · .* · [1-9][0-9]*s elapsed/.test(document.querySelector('#status').textContent)
            """, timeout=15_000)
            expect(page.locator("#status")).to_contain_text("Mega 53 guitar and piano ·", timeout=180_000)
        expect(page.locator("#cancel")).to_be_hidden(timeout=360_000)
        assert page.locator("#stems .stem").count() == 6, page.locator("#status").inner_text()
        result = page.evaluate("""async input => {
          const [{ listProjects, getProject }, { decode }] = await Promise.all([
            import('./stem-mixer/projects.js'), import('./audio.js'),
          ]);
          const [latest] = await listProjects();
          const { project, blobs } = await getProject(latest.id);
          const mix = await decode(new Blob([Uint8Array.from(input)]));
          const stems = await Promise.all(blobs.map(async blob => new Float32Array(await blob.arrayBuffer(), 44)));
          let peak = 0;
          for (let side = 0; side < 2; side++) {
            for (let i = 0; i < mix[side].length; i++) {
              const sum = stems.reduce((value, stem) => value + stem[2 * i + side], 0);
              peak = Math.max(peak, Math.abs(mix[side][i] - sum));
            }
          }
          return { model: project.model, count: stems.length, peak, valid: stems.every(
            stem => stem.length === mix[0].length * 2 && stem.every(Number.isFinite) &&
              stem.some(sample => sample !== 0)) };
        }""", list(audio.read_bytes()))
        assert result["model"] == args.model and result["count"] == 6 and result["valid"]
        assert result["peak"] < 1e-6, result
        downloads = [url for _, url in requests if url.startswith(CHECKPOINT_HOST)]
        expected = 2 if args.model == "hybrid" else 5
        assert len(downloads) == len(set(downloads)) == expected, downloads
        if args.model == "hybrid":
            checkpoint_requests = [url for _, url in requests if url.startswith(
                "https://gh-proxy.org/https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/")]
            assert len(checkpoint_requests) == 1, checkpoint_requests
            assert checkpoint_requests[0].endswith("scnet_roformer_fp16_musdb_moises_sdr_9.3759.ckpt")
            assert {url.rsplit("/", 1)[-1] for url in downloads} == {
                "bs_mega_53stem_guitar_mvsep.ckpt", "bs_mega_53stem_piano_mvsep.ckpt",
            }
        assert all(method == "GET" and "/native/" not in url for method, url in requests)
        hosted = [url for _, url in requests if url.startswith(origin + "/models/")]
        assert all(url.endswith(("/graph.onnx.gz", "/weights.json")) for url in hosted), hosted
        print(f"Downloaded {expected + (args.model == 'hybrid')} checkpoints and saved six {args.mode} stems. "
              f"Peak mixture error: {result['peak']:.2g}.", flush=True)

        selector.select_option("htdemucs")
        page.reload()
        expect(selector).to_be_enabled()
        expect(selector).to_have_value("htdemucs")
        expect(page.locator("#stems .stem")).to_have_count(6)
        if args.model == "hybrid":
            selector.select_option("hybrid")
            page.route("**/models/scnet-roformer/graph.onnx.gz", lambda route: route.abort())
            page.locator("#file").set_input_files(audio)
            expect(page.locator("#status")).to_contain_text(f"SCNet-RoFormer failed on {args.mode}.")
            expect(page.locator("#retry")).to_be_visible()
        browser.close()


if __name__ == "__main__":
    main()
