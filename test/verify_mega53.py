"""Run six-stem Mega 53 separation from the static UI in Chromium."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright

from verify_browser_weights import make_audio, site


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser")
    parser.add_argument("--model", default="mega53", choices=("mega53", "hybrid"))
    parser.add_argument("--mode", default="wasm", choices=("wasm", "webgpu-fp32"))
    parser.add_argument("--browser-arg", action="append", default=[])
    args = parser.parse_args()
    with TemporaryDirectory() as directory, site() as origin, sync_playwright() as playwright:
        clip = Path(directory) / "test.wav"
        make_audio(clip)
        browser = playwright.chromium.launch(executable_path=args.browser, args=args.browser_arg)
        page = browser.new_page()
        page.on("pageerror", lambda error: print(error, flush=True))
        page.on("console", lambda message: print(message.text, flush=True) if message.type == "error" else None)
        page.goto(origin + "/assembled/")
        selector = page.locator("#separation-model")
        expect(selector).to_be_enabled()
        expect(selector).to_have_value("htdemucs")
        selector.select_option(args.model)
        page.locator("#mode").select_option(args.mode)
        page.locator("#audio").set_input_files(clip)
        page.locator("#separate").click()
        expect(page.locator("#cancel")).to_be_hidden(timeout=360_000)
        stems = page.locator("#tracks a[download]")
        assert stems.count() == 6, page.locator("#status").inner_text()
        result = stems.evaluate_all("""async links => {
          const samples = await Promise.all(links.map(async link => new Float32Array(
            await fetch(link.href).then(response => response.arrayBuffer()), 44)));
          const file = document.querySelector('#audio').files[0];
          const target = await new OfflineAudioContext(2, 1, 44100).decodeAudioData(await file.arrayBuffer());
          let peak = 0;
          for (let side = 0; side < 2; side++) {
            const reference = target.getChannelData(side);
            for (let i = 0; i < reference.length; i++) {
              const sum = samples.reduce((value, stem) => value + stem[2 * i + side], 0);
              peak = Math.max(peak, Math.abs(reference[i] - sum));
            }
          }
          return { peak, valid: samples.every(stem => stem.length === target.length * 2 &&
                   stem.every(Number.isFinite) && stem.some(value => value !== 0)) };
        }""")
        assert result["valid"] and result["peak"] < 1e-6, result
        print(f"Six finite {args.mode} stems. Peak mixture residual error: {result['peak']:.2g}.")
        page.goto(origin + "/assembled/stem-mixer/")
        selector = page.locator("#separation-model")
        expect(selector).to_be_visible()
        expect(selector).to_be_enabled()
        expect(page.locator("#drop + .model-choice #separation-model")).to_have_count(1)
        expect(page.locator("#settings-dialog #separation-model")).to_have_count(0)
        if args.model == "hybrid":
            expect(selector).to_have_value("hybrid")
        # A manual selection overrides the default and survives a reload.
        selector.select_option("htdemucs")
        page.reload()
        expect(selector).to_be_enabled()
        expect(selector).to_have_value("htdemucs")
        selector.select_option(args.model)
        page.reload()
        expect(selector).to_be_enabled()
        expect(selector).to_have_value(args.model)
        selector.select_option("htdemucs")
        browser.close()


if __name__ == "__main__":
    main()
