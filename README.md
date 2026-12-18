# Grain Crate

Licence: 0BSD (see LICENSE). Credit appreciated but not required.

A clean-room polyphonic granular synthesizer and 2D sample-map instrument, with an AI song maker.

**Bring your own sound bank.** This repo ships the code and a CC0 drum kit, but no sound bank. Build a bank from a folder of your own audio with one command (see "Build your own sound bank"). Until then the page shows a "No sound bank yet" message.

## What it sounds like

Example song renders made with the author's own sound bank (the bank itself is not included):

- [Midnight Descent - dark trance, build and drop](examples/midnight-descent.mp3)
- [Neon Sunrise - synth-pop](examples/neon-sunrise.mp3)
- [Long Way Up - uplifting vocal trance](examples/long-way-up.mp3)
- [Neon Ash - dark synth-pop](examples/neon-ash.mp3)

## What it does

- **Play by hand.** Drag up to three circles over the 2D map of your sounds; the grains for chords and the keyboard come from the sounds under the circles.
- **AI Brain.** Describe a sound ("dark airy pad in D minor") and the brain moves the circles, grain settings, FX and chords.
- **Make song.** Describe a song ("dark trance with a build and a drop"). The arranger brain writes the whole piece, a server-side neural sound tool chooses or morphs sounds for the pad, arp and bass, and the server renders the song offline to WAV + MP3. The page shows a player, download links and a plain-language summary of what the AI did. Without a brain key, Make song uses a built-in fallback plan.

## Setup from a fresh clone

    git clone https://github.com/krilantis/grain-crate.git
    cd grain-crate
    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
    sudo apt-get install -y ffmpeg      # MP3 decoding/encoding

    # optional, for the AI sound tool (otherwise songs use your map samples directly):
    python3 -m venv .venv-dac
    .venv-dac/bin/pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu
    .venv-dac/bin/pip install descript-audio-codec==1.0.0   # DAC weights (MIT) download on first use

    # optional, for the AI Brain and the arranger brain (any OpenAI-compatible endpoint):
    export SYNTHETIC_API_KEY=...        # keep it outside the repo
    export SYNTHETIC_BASE_URL=https://api.synthetic.new/openai/v1
    export SYNTHETIC_MODEL=hf:deepseek-ai/DeepSeek-V4.1-Flash-1214

    .venv/bin/python server.py          # http://127.0.0.1:8768 (change with GRAIN_CRATE_BIND / GRAIN_CRATE_PORT)

Python 3.12 is recommended. Use only audio you have the right to use for your bank.

## Build your own sound bank

One command builds the map, the DAC latents and the text tags from a folder of audio (searched recursively):

    .venv/bin/python build_bank.py /path/to/your/audio

Steps it runs:
1. **Listen and map** (analyze.py): picks sustained, pitched windows from your files, drops silent, noisy, percussive and unpitched bits, extracts timbre features, places them on a 2D grid (UMAP, or PCA for tiny banks) and writes web/data/manifest.json plus web/data/samples/*.mp3.
2. **Encode** (encode_latents.py, DAC venv): encodes every kept sound to Descript Audio Codec latents and writes a short text tag per sound (source, brightness, register, note) to latents/. Skip with --skip-latents if you don't use the AI sound tool.

Then start (or restart) the server and reload the page.

Useful options (see build_bank.py --help):
- --stems : the folder is STEMS/<genre>/<song>/<stem>.(flac|wav|mp3), with stems named other, vocals, bass (drums are skipped)
- --oneshots DIR : also add one-shots from DIR/<category>/*.wav
- --max-windows N : windows per file (default 4)
- --min-samples N : fail if fewer windows survive (default 8)
- --skip-latents : only build the map

Sustained, pitched material (pads, vocals, strings, sustained synths, basses) works best; drums and short percussive hits are filtered out of the map. The drums in songs come from the included CC0 kit.

### From Google Drive (rclone)

build_bank.py can pull a Drive folder first with rclone. It has no Google API code and stores no tokens; rclone keeps its own config.

    .venv/bin/python build_bank.py --from-drive gdrive:MyAudio
    .venv/bin/python build_bank.py --from-drive "https://drive.google.com/drive/folders/<FOLDER_ID>" --drive-remote gdrive

Set up rclone once:

    rclone config     # n = new remote, name "gdrive", type "drive", sign in to Google in the browser
    rclone lsd gdrive:

A folder link needs to know which configured Drive remote to use: pass --drive-remote NAME, or set GRAIN_CRATE_DRIVE_REMOTE, or have exactly one Drive remote. The audio is copied into .cache/drive/ and then built as usual. If rclone is missing or the remote isn't configured, the builder stops with these setup steps.

Manual route:

    rclone copy gdrive:MyAudio ./my-audio
    .venv/bin/python build_bank.py ./my-audio

    rclone mount gdrive:MyAudio ./mnt-drive --daemon
    .venv/bin/python build_bank.py ./mnt-drive

## Architecture

- **Listen & Map** (analyze.py): drops silent, noisy, percussive and unpitched segments, extracts MFCC + spectral + pitch-invariant chroma features, projects to 2D with UMAP, and snaps samples to a grid with linear sum assignment.
- **Bank builder** (build_bank.py): the user-facing path from a folder of audio (or a Drive folder via rclone) to the map, latents and tags.
- **Audio engine** (web/grain-worklet.js): real-time polyphonic AudioWorkletProcessor (up to 12 voices, 96 grains) with pitch-accurate interpolation, Hann/Tukey windows, blend/swarm/chop modes, stereo spread, ADSR, convolution reverb and damped stereo delay.
- **UI** (web/index.html, web/style.css, web/app.js): phone-first and PC-ready, up to 3 draggable circles, Breathe mode, click-to-preview tiles, multi-touch + PC keyboard, chord pads, AI Brain bar, and the Make song bar.
- **AI Brain** (server.py /api/brain): server-side proxy to an OpenAI-compatible chat endpoint. Returns validated JSON for circles, grain settings, FX and chords, with a diff banner and Undo.
- **Drum kit** (web/data/drums/): CC0 code-synthesized one-shots (kick, snare, clap, closed hat, open hat). build_drums.py can rebuild it.
- **Arranger brain** (arranger.py): asks the brain for strict JSON: title, key, BPM, sections with bar counts, a chord progression per section, arp pattern, bass line, drum patterns, FX, and a worded sound request per role (pad, arp, bass). The reply is validated and clamped server-side; invalid or missing output falls back to a built-in plan, and every fix is recorded.
- **Neural encoder** (encode_latents.py, latent_tools.py): encodes every map sound to continuous Descript Audio Codec (DAC) 44 kHz latents on CPU, with a short text tag per sound. The sound tool matches the brain's worded request against these tags, picks source latents, and for a hybrid request ("between cello and vocal") pitch-aligns the second source to the first, interpolates the two latents, and decodes with DAC. The brain only sees tags and gets back ids; there is no morph UI.
- **Song renderer** (render_song.py): renders the plan offline, independent of browser timing. Drums from the kit, pitched bass and arp notes, granular pad chords, sidechain pumping from the kick, reverb and ping-pong delay, soft-clipped master. Writes WAV, MP3, and a report with verification to renders/.
- **Song API** (server.py): POST /api/song {prompt} starts a background job; GET /api/song/<id> reports progress and results; GET /renders/<file> serves finished renders; GET /api/songs lists them. With no bank, POST /api/song returns a "no_bank" message.

## Verification

Each render report (renders/<name>.report.json) contains:
- tempo from librosa beat tracking, compared with the planned BPM (half/double tempo counts as a match);
- a chord pitch-class check per bar: chroma above 250 Hz, counting how many chord tones are among the strongest pitch classes;
- a bass-root check: bars with bass, compared with the chord root from the chord name;
- per-section loudness and onset density.

## Not in this repo

No sound bank: no map tiles, manifest, latents, AI sound blends or stem-sliced drums. Generated output (renders/, latents/, .cache/) and virtualenvs are git-ignored. The example MP3s in examples/ are renders made with the author's bank.
