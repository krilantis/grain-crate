# Grain Crate — Licences

Grain Crate code is released under the BSD Zero Clause License (0BSD), see LICENSE. Credit appreciated but not required.

Third-party components keep their own licences:

Grain Crate is a clean-room granular synthesizer built from scratch. No third-party commercial plugin binaries, code, UI art, names, or presets were inspected or used.

## Browser / Frontend
- Zero external JavaScript or CSS libraries. Built purely with standard HTML5, CSS3, Canvas 2D, Web Audio API (AudioWorklet), and Web Speech API.

## Server (server.py)
- Python 3 Standard Library — PSF License (permissive).

## Offline audio analysis, drum kit and song rendering
| Package | License | Purpose |
|---|---|---|
| numpy | BSD-3-Clause | Array math & DSP |
| scipy | BSD-3-Clause | Linear sum assignment (grid snapping), filters, FFT convolution reverb |
| librosa | ISC | Spectral flatness, HPSS, onset detection, pYIN pitch tracking, MFCC/chroma, beat tracking |
| soundfile | BSD-3-Clause | Audio file I/O (wraps libsndfile, LGPL-2.1+) |
| scikit-learn | BSD-3-Clause | Feature standardization, PCA for tiny banks |
| umap-learn | BSD-3-Clause | 2D timbral manifold projection |
| numba / llvmlite | BSD-2-Clause | JIT backend required by librosa/umap-learn |
| ffmpeg (libmp3lame) | LGPL-2.1+ / GPL (external CLI only) | Decodes input audio, encodes MP3s |
| rclone (optional) | MIT | External CLI used by build_bank.py --from-drive; not bundled |

## Neural audio codec
| Component | License | Notes |
|---|---|---|
| descript-audio-codec 1.0.0 (Descript Audio Codec, DAC) | MIT | Encoder/decoder code |
| DAC weights 44 kHz, 8 kbps (weights_44khz_8kbps_0.0.1.pth) | MIT (released with the DAC repository) | Downloaded on first use to ~/.cache/descript/dac/, not stored in git |
| descript-audiotools 0.7.2 | MIT | DAC dependency |
| torch 2.6.0+cpu / torchaudio 2.6.0+cpu | BSD-3-Clause | CPU inference only |

## Audio in this repository
- Default drum kit (web/data/drums/clean_*.wav): code-synthesized ac_code one-shots, CC0.
- Example renders (examples/*.mp3): songs rendered by Grain Crate from the author's own sound bank, provided as listening examples; the bank itself is not included.
- Users' own sound banks are not part of this repository; their licensing is up to whoever builds them.

## AI brain endpoint
- Optional. Calls an OpenAI-compatible chat endpoint server-side. Any API key stays outside git.
