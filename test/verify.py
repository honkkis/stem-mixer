"""Compare the real browser worker outputs against upstream PyTorch HTDemucs."""
import argparse
import json
import platform
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter
import wave

import numpy as np
from playwright.sync_api import sync_playwright
import torch
from demucs.apply import apply_model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare import CHECKPOINT, load_checkpoint, verified_download

RATE = 44100
TRACKS = {
    "fishin": ("Karissa_Hobbs_-_Lets_Go_Fishin.hq.ogg",
               "85901bde0bc5f2cad28acb83487ccf99bd6908d7359f1a449fd799d8bebb3319", 20, 5),
    "vibeace": ("Kevin_MacLeod_-_Vibe_Ace.hq.ogg",
                "73d6443ef90a7c022f164e5aa90e56c2291585930b39b1656d0765abbc1f1779", 7, 9),
}
MODES = ("native", "wasm", "webgpu-fp32", "webgpu-fp16")
SOFTWARE_GPU = ["--use-angle=swiftshader", "--enable-unsafe-webgpu", "--enable-unsafe-swiftshader"]


def make_clip(name, output):
    if name == "synthetic":
        n = np.arange(RATE * 4, dtype=np.float64)
        t = n / RATE
        rng = np.random.default_rng(21)
        phase = t % 0.4
        bass = 0.22 * np.sin(2 * np.pi * 82.41 * t) * np.exp(-5 * phase)
        drum = 0.19 * np.exp(-60 * phase) * rng.uniform(-1, 1, size=t.shape)
        harmonic = 0.12 * np.sin(2 * np.pi * (265 * t + 0.5 * np.sin(8 * t)))
        left, right = bass + drum + harmonic, 0.9 * bass + drum - 0.4 * harmonic
        audio = np.stack([left, right], axis=-1)
        with wave.open(str(output), "wb") as wav:
            wav.setparams((2, 2, RATE, 0, "NONE", ""))
            wav.writeframes(np.rint(audio * 32768).astype("<i2").tobytes())
        return
    filename, digest, start, seconds = TRACKS[name]
    source = output.with_name(filename)
    verified_download(source, (f"https://librosa.org/data/audio/{filename}", digest))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-i", str(source),
                    "-t", str(seconds), "-ar", str(RATE), "-ac", "2",
                    "-c:a", "pcm_s16le", str(output)], check=True)


def reference(model, wav):
    with wave.open(str(wav), "rb") as stream:
        data = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
    mix = torch.from_numpy(data.reshape(-1, 2).T.astype(np.float32) / 32768)
    mono = mix.mean(0)
    mean, std = mono.mean(), mono.std()
    start = perf_counter()
    sources = apply_model(model, ((mix - mean) / std)[None], shifts=0, overlap=0.25,
                          split=True, progress=False, device="cpu")[0]
    return (sources * std + mean).numpy(), (perf_counter() - start) * 1000


def metrics(reference, separated, stems):
    output = []
    for name, ref, pred in zip(stems, reference, separated, strict=True):
        ref, pred = ref.astype(np.float64), pred.astype(np.float64)
        residual = pred - ref
        rmse = np.sqrt(np.mean(residual ** 2))
        rms = np.sqrt(np.mean(ref ** 2))
        output.append({"stem": name, "reference_rms": float(rms), "rmse": float(rmse),
                       "relative_snr_db": float(20 * np.log10(max(rms, 1e-15) / max(rmse, 1e-15))),
                       "peak_abs_error": float(np.max(np.abs(residual)))})
    return output


def run_browser(browser, base, clips, mode, repeat, timeout, benchmark):
    results = []
    for name, (wav, ref, ref_ms, stems) in clips.items():
        context = browser.new_context(accept_downloads=True)
        try:
            page = context.new_page()
            page.on("pageerror", lambda error: print("PAGE:", error, flush=True))
            page.on("console", lambda msg: print("ORT:", msg.text[:400], flush=True)
                    if msg.type == "error" else None)
            page.goto(base)
            page.locator("#audio").set_input_files(wav)
            page.locator("#mode").select_option(mode)
            times = []
            for run in range(repeat + 1):
                started = perf_counter()
                page.locator("#separate").click()
                page.wait_for_function("document.querySelector('#separate').disabled === false",
                                       timeout=timeout * 1000)
                status = page.locator("#status").inner_text()
                if not status.startswith("Separated "):
                    raise RuntimeError(status)
                times.append((perf_counter() - started) * 1000)
            output = []
            links = page.locator("#tracks a").all()
            if len(links) != len(stems):
                raise RuntimeError(f"Expected {len(stems)} stem downloads, got {len(links)}")
            for link in links:
                with page.expect_download() as pending:
                    link.click()
                content = pending.value.path().read_bytes()
                output.append(np.frombuffer(content, dtype="<f4", offset=44).reshape(-1, 2).T)
            scores = metrics(ref, np.stack(output), stems)
            threshold = 25 if mode == "webgpu-fp16" else 35
            failures = [item["stem"] for item in scores
                        if item["relative_snr_db"] < threshold and item["rmse"] > 3e-5]
            results.append({
                "clip": name, "samples": ref.shape[-1], "duration_s": ref.shape[-1] / RATE,
                "pytorch_ms": ref_ms, "browser_status": status, "warmup_ui_ms": times[0],
                "repeat_ui_ms": times[1:], "min_snr_db_if_rmse_gt_3e-5": threshold,
                "parity_failures": failures, "stems": scores,
            })
            if benchmark and len(results) == 1:
                page.locator("#bench").click()
                page.wait_for_function("document.querySelector('#bench').disabled === false",
                                       timeout=timeout * 4000)
                if page.locator("#status").inner_text() != "Benchmark finished.":
                    raise RuntimeError(page.locator("#status").inner_text())
                with page.expect_download() as pending:
                    page.locator("#report").click()
                results[-1]["benchmark"] = json.loads(pending.value.path().read_text())
            print(json.dumps(results[-1]), flush=True)
        finally:
            context.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="wasm")
    parser.add_argument("--clips", nargs="+", choices=(*TRACKS, "synthetic"),
                        default=list(TRACKS))
    parser.add_argument("--browser", help="Chromium executable (defaults to Playwright Chromium)")
    parser.add_argument("--software-webgpu", action="store_true")
    parser.add_argument("--headed", action="store_true")
    parser.add_argument("--port", default=5200, type=int)
    parser.add_argument("--timeout", default=300, type=int)
    parser.add_argument("--repeat", default=0, type=int, help="Extra UI runs per clip")
    parser.add_argument("--output", type=Path, default=ROOT / "test/output/verify.json")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--benchmark", action="store_true", help="Also run the app benchmark on the first clip")
    args = parser.parse_args()
    model_dir = ROOT / "models"
    checkpoint = model_dir / Path(CHECKPOINT[0]).name
    if args.checkpoint and not checkpoint.exists():
        checkpoint.parent.mkdir(exist_ok=True)
        shutil.copyfile(args.checkpoint, checkpoint)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    model = load_checkpoint(checkpoint)
    with tempfile.TemporaryDirectory() as directory:
        clips = {}
        for name in args.clips:
            path = Path(directory) / f"{name}.wav"
            make_clip(name, path)
            ref, ms = reference(model, path)
            print(f"PyTorch {name}: {ms / 1000:.2f} s", flush=True)
            clips[name] = (path, ref, ms, model.sources)
        server = subprocess.Popen([sys.executable, str(ROOT / "server.py"), "--port", str(args.port)],
                                  stdout=subprocess.PIPE, text=True)
        try:
            base = server.stdout.readline().strip().removeprefix("Open ")
            if not base:
                raise RuntimeError("Local test server failed to start.")
            launch_args = SOFTWARE_GPU if args.software_webgpu else []
            with sync_playwright() as p:
                browser = p.chromium.launch(executable_path=args.browser, args=launch_args,
                                            headless=not args.headed)
                runs = run_browser(browser, base, clips, args.mode, args.repeat, args.timeout, args.benchmark)
                report = {"mode": args.mode, "software_webgpu": args.software_webgpu,
                          "browser_version": browser.version, "torch_version": torch.__version__,
                          "platform": platform.platform(),
                          "clips": runs}
                browser.close()
        finally:
            server.terminate()
            server.wait()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if any(run["parity_failures"] for run in runs):
        raise SystemExit("Stem parity threshold failed.")


if __name__ == "__main__":
    main()
