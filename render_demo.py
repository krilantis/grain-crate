#!/usr/bin/env python3
"""
Grain Crate — Offline Granular Demo Renderer & Pitch Verifier
Renders a ~30-second stereo showcase of 4 distinct regions on the 2D sample map
playing musical chords (Dm7 -> Bbmaj7 -> Fmaj7 -> Csus2), using the same
pitch-shifted Hann-windowed granular algorithm as the browser AudioWorklet,
and verifies pitch accuracy via chroma/harmonic peak matching.
"""

import json
import math
import random
import subprocess
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

SR = 44100
BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
DEMO_DIR = BASE_DIR / "demo"


def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def load_sample_pcm(sample: dict) -> tuple[np.ndarray, int]:
    p = WEB_DIR / sample["file"]
    y, sr = librosa.load(str(p), sr=22050, mono=True)
    return y.astype(np.float32), sr


def samples_under_circle(manifest: dict, cx: float, cy: float, radius: float) -> list[dict]:
    cols = manifest["grid_cols"]
    rows = manifest["grid_rows"]
    out = []
    for s in manifest["samples"]:
        nx = (s["gx"] + 0.5) / cols
        ny = (s["gy"] + 0.5) / rows
        if (nx - cx) ** 2 + (ny - cy) ** 2 <= radius ** 2:
            out.append(s)
    return out


def render_chord_grains(
    pool_loaded: list[tuple[dict, np.ndarray, int]],
    notes: list[int],
    dur_s: float,
    grain_ms: float = 150.0,
    density: float = 24.0,
    jitter: float = 0.4,
    spread: float = 0.75,
    rng: random.Random = None,
) -> np.ndarray:
    rng = rng or random.Random(42)
    n_out = int(dur_s * SR)
    buf = np.zeros((n_out, 2), dtype=np.float32)
    grain_len = int((grain_ms / 1000.0) * SR)
    hann = (0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(grain_len) / grain_len))).astype(np.float32)

    # Voice envelope: smooth attack & release across the chord duration
    atk_n = int(0.35 * SR)
    rel_n = int(0.85 * SR)
    env = np.ones(n_out, dtype=np.float32)
    env[:atk_n] = np.linspace(0.0, 1.0, atk_n, dtype=np.float32)
    env[-rel_n:] = np.linspace(1.0, 0.0, rel_n, dtype=np.float32)

    step = max(1, int(SR / density))
    voice_scale = 1.0 / math.sqrt(max(1, len(notes)))

    for midi in notes:
        target_hz = midi_to_hz(midi)
        pos_out = 0
        while pos_out < n_out - grain_len:
            s_meta, pcm, s_sr = rng.choice(pool_loaded)
            detune = 2.0 ** (rng.uniform(-4.0, 4.0) / 1200.0)
            ratio = max(0.2, min(5.0, (target_hz / max(30.0, s_meta["f0"])) * detune))
            rate = ratio * (s_sr / SR)

            needed = int(grain_len * rate) + 2
            max_start = max(0, len(pcm) - min(needed, int(len(pcm) * 0.85)) - 2)
            center = max_start * 0.35
            start = int(max(0, min(max_start, center + rng.uniform(-0.5, 0.5) * max_start * jitter)))

            idx = (start + np.arange(grain_len, dtype=np.float64) * rate) % max(1, len(pcm) - 2)
            i0 = idx.astype(np.int32)
            frac = (idx - i0).astype(np.float32)
            grain = (pcm[i0] + (pcm[i0 + 1] - pcm[i0]) * frac) * hann * (0.28 * voice_scale)

            pan = rng.uniform(-1.0, 1.0) * spread
            ang = (pan + 1.0) * 0.25 * math.pi
            buf[pos_out: pos_out + grain_len, 0] += grain * math.cos(ang)
            buf[pos_out: pos_out + grain_len, 1] += grain * math.sin(ang)

            pos_out += int(step * rng.uniform(0.82, 1.18))

    buf[:, 0] *= env
    buf[:, 1] *= env
    return buf


def add_stereo_reverb(stereo: np.ndarray, wet: float = 0.32) -> np.ndarray:
    rng = np.random.default_rng(7)
    ir_len = int(2.0 * SR)
    t = np.linspace(0, 1, ir_len, dtype=np.float32)
    decay = np.power(1.0 - t, 3.0)
    ir_l = rng.standard_normal(ir_len).astype(np.float32) * decay * 0.12
    ir_r = rng.standard_normal(ir_len).astype(np.float32) * decay * 0.12
    rev_l = fftconvolve(stereo[:, 0], ir_l, mode="full")[: len(stereo)]
    rev_r = fftconvolve(stereo[:, 1], ir_r, mode="full")[: len(stereo)]
    out = np.empty_like(stereo)
    out[:, 0] = stereo[:, 0] * (1.0 - wet * 0.35) + rev_l * wet
    out[:, 1] = stereo[:, 1] * (1.0 - wet * 0.35) + rev_r * wet
    return out


def verify_chord_pitch(mono_seg: np.ndarray, expected_notes: list[int], label: str) -> dict:
    """Verify rendered chord energy aligns with expected pitch classes (chroma energy ratio)."""
    y22 = librosa.resample(mono_seg, orig_sr=SR, target_sr=22050)
    chroma = librosa.feature.chroma_cqt(y=y22, sr=22050)
    c_mean = np.mean(chroma, axis=1)
    c_mean = c_mean / (np.sum(c_mean) + 1e-9)
    expected_pcs = sorted(set(n % 12 for n in expected_notes))
    top_pcs = np.argsort(c_mean)[::-1][: len(expected_pcs) + 2].tolist()
    hits = [pc for pc in expected_pcs if pc in top_pcs]
    energy_in_chord = float(sum(c_mean[pc] for pc in expected_pcs))
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    return {
        "label": label,
        "expected_pcs": [names[p] for p in expected_pcs],
        "top_detected_pcs": [names[p] for p in top_pcs[: len(expected_pcs) + 1]],
        "matched": f"{len(hits)}/{len(expected_pcs)}",
        "chord_chroma_share": round(energy_in_chord, 3),
    }


def main():
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((WEB_DIR / "data" / "manifest.json").read_text())

    # Pick 4 contrasting regions across the 2D map
    regions = [
        ("Region 1 (Warm Low-Left)", 0.24, 0.74, 0.17, "Dm7", [50, 53, 57, 60]),
        ("Region 2 (Mid-Left)", 0.26, 0.28, 0.17, "Bbmaj7", [46, 50, 53, 57]),
        ("Region 3 (Bright Upper-Right)", 0.76, 0.26, 0.17, "Fmaj7", [48, 53, 57, 60, 64]),
        ("Region 4 (Rich Lower-Right Blend)", 0.74, 0.74, 0.19, "Csus2", [48, 50, 55, 60, 62]),
    ]

    rng = random.Random(2026)
    chord_dur = 7.5  # 4 * 7.5s = 30.0s
    segments = []
    pitch_checks = []

    for label, cx, cy, rad, chord_name, notes in regions:
        pool = samples_under_circle(manifest, cx, cy, rad)
        if len(pool) < 4:
            pool = manifest["samples"][:12]
        # Load up to 16 samples from this region
        chosen = pool[:16]
        loaded = [(s, *load_sample_pcm(s)) for s in chosen]
        seg = render_chord_grains(loaded, notes, chord_dur, grain_ms=155.0, density=26.0, jitter=0.38, spread=0.78, rng=rng)
        segments.append(seg)
        mono = 0.5 * (seg[:, 0] + seg[:, 1])
        # Analyze middle steady portion (1.0s to 6.0s)
        chk = verify_chord_pitch(mono[int(1.0 * SR): int(6.0 * SR)], notes, f"{label} · {chord_name}")
        chk["pool_size"] = len(pool)
        pitch_checks.append(chk)
        print(f"Rendered {label} ({chord_name}, pool={len(pool)}): matched={chk['matched']} chroma_share={chk['chord_chroma_share']} top={chk['top_detected_pcs']}", flush=True)

    full = np.concatenate(segments, axis=0)
    full = add_stereo_reverb(full, wet=0.32)
    full = np.tanh(full * 1.15)
    peak = float(np.max(np.abs(full)))
    if peak > 1e-6:
        full = full * (0.92 / peak)

    wav_path = DEMO_DIR / "grain-crate-demo.wav"
    mp3_path = DEMO_DIR / "grain-crate-demo.mp3"
    sf.write(str(wav_path), full, SR, subtype="PCM_16")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_path), "-b:a", "192k", str(mp3_path)],
        check=True,
    )
    report_path = DEMO_DIR / "pitch_verification.json"
    report_path.write_text(json.dumps({"duration_s": round(len(full) / SR, 2), "checks": pitch_checks}, indent=2))
    print(f"DONE! Demo saved to {wav_path} and {mp3_path} ({len(full)/SR:.1f}s)")


if __name__ == "__main__":
    main()
