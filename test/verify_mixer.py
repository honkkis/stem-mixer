"""Exercise the mixer UI with a real MP3 and the native Demucs backend."""
from pathlib import Path
import subprocess
import sys
import tempfile

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def verify(browser, url, clip):
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("dialog", lambda dialog: dialog.accept())
    page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(url + "/") else route.abort())
    page.goto(url + "/stem-mixer/")
    page.get_by_role("button", name="Settings").click()
    expect(page.get_by_role("dialog")).to_be_visible()
    expect(page.locator("#backend")).to_have_value("native")
    page.keyboard.press("Escape")
    expect(page.get_by_role("dialog")).to_be_hidden()
    expect(page.get_by_role("button", name="Settings")).to_be_focused()
    expect(page.get_by_role("link", name="honkkis on GitHub")).to_have_attribute("href", "https://github.com/honkkis")
    page.evaluate(
        """async bytes => {
            const transfer = new DataTransfer();
            transfer.items.add(new File([new Uint8Array(bytes)], 'fixture.mp3', {type: 'audio/mpeg'}));
            document.querySelector('#drop').dispatchEvent(
                new DragEvent('drop', {dataTransfer: transfer, cancelable: true}));
        }""",
        list(clip.read_bytes()),
    )
    expect(page.locator("#status")).to_have_text("Project saved on this device.", timeout=180000)
    expect(page.locator("#stems .stem")).to_have_count(6)
    expect(page.locator("#legend span")).to_have_count(6)
    expect(page.locator("#gain-guitar")).to_have_css("writing-mode", "vertical-lr")
    page.locator("#timeline").scroll_into_view_if_needed()
    timeline = page.locator("#timeline").bounding_box()
    page.mouse.move(timeline["x"] + timeline["width"] * 0.2, timeline["y"] + 15)
    page.mouse.down()
    page.mouse.move(timeline["x"] + timeline["width"] * 0.7, timeline["y"] + 15, steps=6)
    page.mouse.up()
    expect(page.locator("#region")).to_be_visible()
    page.get_by_role("button", name="Repeat").click()
    guitar = page.get_by_role("button", name="Mute guitar")
    guitar.click()
    expect(guitar).to_have_attribute("aria-pressed", "true")
    page.get_by_role("button", name="Play", exact=True).click()
    expect(page.get_by_role("button", name="Pause", exact=True)).to_be_visible()
    page.locator("#seek").evaluate("""slider => {
        slider.value = '0.25';
        slider.dispatchEvent(new Event('input'));
    }""")
    page.get_by_role("button", name="Pause", exact=True).click()
    expect(page.get_by_role("button", name="Play", exact=True)).to_be_visible()
    # Wait for the debounced write to become durable before testing reload.
    page.evaluate("""async () => {
      const deadline = performance.now() + 5000;
      while (performance.now() < deadline) {
        const saved = await new Promise(resolve => {
        const req = indexedDB.open('htdemucs-stem-mixer', 1);
        req.onsuccess = () => {
            const db = req.result;
            const get = db.transaction('projects').objectStore('projects').getAll();
            get.onsuccess = () => { db.close(); resolve(get.result[0]?.mutes[4] === true && get.result[0]?.repeat === true && get.result[0]?.loopEnd > get.result[0]?.loopStart); };
        };
        });
        if (saved) return;
        await new Promise(resolve => setTimeout(resolve, 30));
      }
      throw new Error("Mute setting was not persisted.");
    }""")
    page.route("**/native/infer", lambda route: route.abort())
    page.reload()
    expect(page.locator("#status")).to_have_text("Project opened.")
    expect(page.get_by_role("button", name="Repeat")).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#region")).to_be_visible()
    page.get_by_role("button", name="Repeat").click()
    expect(page.get_by_role("button", name="Repeat")).to_have_attribute("aria-pressed", "false")
    expect(guitar).to_have_attribute("aria-pressed", "true")
    guitar.click()
    expect(guitar).to_have_attribute("aria-pressed", "false")
    page.get_by_role("button", name="Delete", exact=True).click()
    expect(page.locator("#status")).to_have_text("Project deleted.")
    expect(page.locator("#projects option")).to_have_count(1)
    aligned = page.evaluate("""async () => {
      const { Mixer } = await import('/stem-mixer/mixer.js');
      const rate = 44100;
      const context = new OfflineAudioContext(1, rate, rate);
      const mixer = new Mixer(context, () => {});
      const buffers = Array.from({length: 6}, () => {
        const buffer = context.createBuffer(1, rate / 2, rate);
        for (const frame of [100, 300, 500]) buffer.getChannelData(0)[frame] = 1;
        return buffer;
      });
      mixer.load(buffers, {gains: Array(6).fill(1), mutes: [true, false, false, false, false, false], master: 1, repeat: true, loopStart: 200, loopEnd: 400});
      mixer.start();
      const output = (await context.startRendering()).getChannelData(0);
      const nonzero = Array.from(output.subarray(0, 2000).entries()).filter(([, value]) => Math.abs(value) > 1e-5);
      return nonzero.length === 3 && nonzero.every(([frame, value], i) =>
        frame === 1423 + i * 200 && Math.abs(value - 5 / 6) < 1e-5);
    }""")
    assert aligned, "Stem impulses were not aligned or mute gain was incorrect."
    assert not errors, errors
    browser.close()


def main():
    with tempfile.TemporaryDirectory() as directory:
        clip = Path(directory) / "fixture.mp3"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                        "sine=frequency=440:duration=2", "-ac", "2", str(clip)], check=True)
        server = subprocess.Popen([sys.executable, str(ROOT / "server.py"), "--port", "0"],
                                  stdout=subprocess.PIPE, text=True)
        try:
            url = server.stdout.readline().strip().removeprefix("Open ")
            if not url:
                raise RuntimeError("Local server did not start.")
            with sync_playwright() as playwright:
                verify(playwright.chromium.launch(), url, clip)
        finally:
            server.terminate()
            server.wait()


if __name__ == "__main__":
    main()
