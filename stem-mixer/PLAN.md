# Local stem separation and mixer

## User flow

1. Open `/stem-mixer/` on the existing local server. Drop one MP3 onto the import area or choose it with the file picker.
2. Show the track name, duration, and selected inference backend. Start separation on import. Show decoding, model loading, separation progress, and saving as distinct states. Provide Cancel and Retry.
3. Open the completed project in a six-channel mixer for drums, bass, other, vocals, guitar, and piano. Provide a shared play/pause button and seek bar. Give each stem a volume fader and a mute toggle, plus a master volume control.
4. Restore saved projects and their mix settings on reload. Provide a project list with open and delete actions.

## App directory and inference

Put the GUI under `stem-mixer/`. Use `index.html` and `styles.css` for the interface, `app.js` for project state and events, `projects.js` for persistence, and `mixer.js` for playback. The existing root page remains the entry point for performance and parity testing.

Use the existing `audio.js` decoder and `worker.js` separation message contract. Decode to 44.1 kHz stereo, duplicating mono input, and transfer the PCM buffers to the worker. Reuse the existing backend selection and progress reporting. On CPU, prefer Native CPU when available because it passed the synthetic “other” stem regression. Offer WASM and WebGPU explicitly and display the backend that produced each project. Keep the mixer usable when a saved project is opened without a working inference backend. Cancel separation by terminating its worker and discarding stale messages. If a native window has already reached the server, that window can finish locally while the GUI discards its result.

## Browser storage

Store stem audio as stereo float32 WAV blobs in IndexedDB, using the existing WAV encoder. Store small preferences, such as the last open project ID, in `localStorage`. A three-minute song produces about 363 MiB of six-stem audio at 44.1 kHz, so the roughly 5 MiB `localStorage` allowance is too small for the blobs. Keep the MP3 as a temporary input. [MDN storage quotas and eviction](https://developer.mozilla.org/en-US/docs/Web/API/Storage_API/Storage_quotas_and_eviction_criteria)

Use a versioned IndexedDB database with a `projects` store keyed by project ID and a `stems` store keyed by project ID and stem name. Store the display name, sample rate, frame count, duration, creation time, backend, per-stem gain and mute, and master gain with the project. Commit the project and six blobs in a single transaction. Debounce mixer-setting writes. Delete the metadata and six blobs together. Load audio only for the active project.

Check the browser’s estimated available storage after decoding reveals the duration and before starting inference. Handle quota failure at commit even when the estimate looked sufficient. Keep the current result playable in memory if the save fails, and allow retry after space is freed. Request persistent storage where supported and display whether saving succeeded. Pending and cancelled jobs should leave no visible project. Measure peak memory on real tracks before setting a supported duration limit. [MDN storage persistence](https://developer.mozilla.org/en-US/docs/Web/API/StorageManager/persist)

## Synchronized mixer

Use one `AudioContext` and a graph per stem consisting of an `AudioBufferSourceNode`, a `GainNode`, and a shared master `GainNode`. On Play, resume the context from the click and schedule all sources with the same context time and sample-aligned offset. Track position from the audio clock. Pause and seek by stopping the source set and creating a fresh set on resume. Decode the stored stems at the same rate and validate that all six have the same frame count. [MDN audio buffer source scheduling](https://developer.mozilla.org/en-US/docs/Web/API/AudioBufferSourceNode/start)

Mute by ramping the stem gain to zero over a few milliseconds. Restore the previous fader value when unmuting. Leave the source playing while muted so mute and unmute do not shift timing. Add master headroom to keep a summed mix from clipping. Disconnect old sources and release the previous project’s audio buffers when switching projects. Stop playback when the shared transport reaches the end.

## Implementation and acceptance

1. Build the drop target, file picker, backend controls, progress, and cancel/retry states. Verify MP3 decoding and six aligned stems with the existing worker.
2. Implement the shared transport, faders, and mutes against an in-memory separation. Verify synchronization with impulse fixtures at the start, middle, and end. Test rapid mute toggles, all-muted playback, and repeated seek/pause/resume.
3. Add the IndexedDB project library. Test hard refresh, reopening and playing with network access blocked except loopback, settings persistence, deletion, cancelled separation, and quota failure. Verify saved data contains six intact blobs and opening a project does not invoke inference.
4. Run browser end-to-end tests with a small MP3 fixture. Keep the existing PyTorch parity tests and run them for any inference changes. On the target Mac, measure drop-to-playable time, save and reopen latency, stuttering during mixer changes, and peak memory on a representative full song.

V1 is local import, separation, persistence, and mixing. Exporting a mixed track and editing stems are follow-up features.

## Next iteration

### Vertical mixer

- Arrange the six stems in channel strips. Each strip has the stem name, a vertical volume fader with maximum at the top, a gain readout, and a mute button. Use the same vertical treatment for the visually distinct master fader.
- Keep the native range input so arrow keys, focus, and assistive technology work. Use CSS vertical writing mode and verify the direction in the target browsers. Keep the fader value when muted. On narrow screens, scroll the strips horizontally and keep transport controls above them. [MDN vertical form controls](https://developer.mozilla.org/en-US/docs/Web/CSS/CSS_writing_modes/Vertical_controls)

### Privacy and model credits

- Put this notice directly below the title. “Your audio files, stem separation, and saved stems stay on this device. The mixer sends no audio to external servers.” WebGPU and WASM run in the browser. Native CPU uses the local server on this same device through the loopback address. Keep app assets locally hosted after setup. Model links open external pages only when clicked.
- Add a visible **Model credits** line for **HTDemucs 6s** (`htdemucs_6s`), the six-stem Hybrid Transformer Demucs model by Simon Rouard, Francisco Massa, and Alexandre Défossez at Meta AI. Link to the [official Demucs repository](https://github.com/facebookresearch/demucs), the [paper](https://arxiv.org/abs/2211.08553), the [exact official checkpoint](https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/5c90dfd2-34c22ccb.th), and the [upstream MIT license](https://github.com/facebookresearch/demucs/blob/main/LICENSE). Match the provenance in `scripts/prepare.py`.

### Inference settings

- Move the backend selector out of the import area into a **Settings** dialog opened from the header. Give the dialog a close button, Escape dismissal, and focus return to the Settings button.
- Keep **WebGPU FP32** as the default when the browser exposes a hardware adapter. Keep mixed FP16, WASM, and Native CPU as explicit choices where supported. Save the choice as a small `localStorage` preference. If the saved choice is unavailable, explain the fallback and show which backend will run. Apply changes to the next import. Keep the backend that produced a saved project in that project's details.

### Overlaid waveforms

- Place one full-track timeline above the channel strips. Overlay all six stems on the same time axis and amplitude scale, using six distinguishable colors with a labeled legend. Match the color markers on the mixer strips. Keep muted shapes visible at reduced opacity, and show the playhead in a contrasting color.
- Compute min/max envelopes across both channels from the decoded stem buffers using the shared frame count. Cache compact peak data in memory for the active project. Draw the waveforms on a Canvas when the project, viewport size, or visibility changes. Update the playhead and loop selection separately so playback does not rescan PCM or redraw all six waveforms on every frame. Show an accessible position control alongside the graphic.
- Clicking an unoccupied part of the timeline seeks. Dragging in the timeline creates or adjusts a highlighted loop region. Use separately labeled start and end handles with pointer and keyboard control, and display their timestamps. Store bounds as integer source frames, clamped to the track with the start strictly before the end. Prevent a handle drag from also firing a seek.

### Repeat behavior

- Add a **Repeat** toggle beside Play/Pause. Default it to off. Use the selected region when enabled, or the full track if no region has been selected. A selected region remains visible with Repeat off. If playback starts or seeks outside an active region, move to the loop start. Turning Repeat off continues from the currently audible position toward the end of the song.
- Configure the same `loop`, `loopStart`, and `loopEnd` on every source and schedule them at the same audio-context time. Derive position from the shared audio clock and wrap it at the selected end frame. Recompute from the current audible position when changing bounds or Repeat during playback. Keep one shared transport state through seek, pause, resume, project switching, and deletion. Muting a stem leaves its source running through every wrap. [MDN loop boundaries](https://developer.mozilla.org/en-US/docs/Web/API/AudioBufferSourceNode/loopEnd)
- Save optional loop start, end, and Repeat fields with project mixer settings in IndexedDB. Older projects open with no selected range and Repeat off.

### Delivery and acceptance

1. Ship the vertical strips, privacy notice, credits, and Settings dialog. Test keyboard navigation, fader direction and mute gain, persistence across reload, WebGPU FP32 default selection, and the unavailable-backend state.
2. Add the overlaid timeline and seeking. Check that a known impulse in every stem maps to the same horizontal position, that muted stems stay identifiable, and that resize does not move the playhead relative to the track.
3. Add loop handles and repeat transport. Use browser audio tests with impulses before, inside, and after the loop to verify which samples play across multiple wraps and that the six stems stay aligned. Cover editing the range while playing, toggling Repeat off, seeking while Repeat is on, saving and reopening a range, and loading an older project without loop settings.
4. Extend the existing browser test and verify one import, separation, save, reopen, and playback run with all outbound network requests blocked except loopback. Include any new mixer assets in the offline package.
