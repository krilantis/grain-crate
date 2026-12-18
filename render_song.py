#!/usr/bin/env python3
"""
Grain Crate - offline song renderer and verifier.

Renders a validated arranger plan to stereo audio, independent of browser
timing: drums from the drum kit, a pitched bass line and arp from the AI-chosen
(or morphed) sounds, and granular pad chords from the same sounds. Writes WAV +
MP3 plus a JSON report under /srv/grain-crate/renders/ only.

Usage:
  .venv/bin/python render_song.py PLAN.json [--name NAME]
"""

import argparse
import json
import math
import random
import subprocess
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, sosfilt

BASE = Path(__file__).resolve().parent
WEB = BASE / "web"
RENDERS = BASE / "renders"
SR = 44100


def midi_hz(m: float) -> float:
    return 440.0 * 2.0 ** ((m - 69.0) / 12.0)


def load_mono(path: Path) -> np.ndarray:
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    return y.astype(np.float32)


def resample_ratio(y: np.ndarray, ratio: float) -> np.ndarray:
    """Play y faster by ratio (ratio > 1 = higher pitch)."""
    if len(y) < 4:
        return y
    n_out = int(len(y) / ratio)
    idx = np.arange(n_out) * ratio
    i0 = np.clip(idx.astype(np.int64), 0, len(y) - 2)
    frac = (idx - i0).astype(np.float32)
    return (y[i0] * (1 - frac) + y[i0 + 1] * frac).astype(np.float32)


def adsr(n: int, attack: float, release: float) -> np.ndarray:
    env = np.ones(n, dtype=np.float32)
    a = min(n, int(attack * SR))
    if a > 1:
        env[:a] = np.linspace(0, 1, a)
    r = min(n, int(release * SR))
    if r > 1:
        env[-r:] *= np.linspace(1, 0, r)
    return env



_STABLE_CACHE: dict = {}


def stable_offset(src: np.ndarray, f0: float) -> int:
    """Sample offset of the first window whose pitch matches the labelled f0 (within 0.7 semitone)."""
    key = (id(src), round(float(f0), 2))
    if key in _STABLE_CACHE:
        return _STABLE_CACHE[key]
    win = int(0.20 * SR)
    hop = int(0.04 * SR)
    limit = int(0.6 * len(src))
    best_off = 0
    for off in range(0, max(1, limit - win), hop):
        seg = src[off: off + win]
        if len(seg) < win:
            break
        seg = seg - seg.mean()
        if float(np.max(np.abs(seg))) < 0.02:
            continue
        ac = np.correlate(seg, seg, "full")[len(seg) - 1:]
        lo, hi = int(SR / (f0 * 2.2)), min(len(ac) - 1, int(SR / max(20.0, f0 / 2.2)))
        if hi <= lo + 2:
            continue
        k = lo + int(np.argmax(ac[lo:hi]))
        est = SR / k
        err = abs(12 * np.log2(max(est, 1e-6) / max(f0, 1e-6)))
        conf = float(ac[k] / (ac[0] + 1e-9))
        if err < 0.7 and conf > 0.5:
            best_off = off
            break
    _STABLE_CACHE[key] = best_off
    return best_off


def pitched_note(src: np.ndarray, src_f0: float, midi: int, dur: float, attack=0.004, release=0.04, loop=True) -> np.ndarray:
    ratio = midi_hz(midi) / max(30.0, src_f0)
    y = resample_ratio(src, ratio)
    # Many map sounds start with an unstable attack (pitch scoop or breath).
    # Start pitched notes at the most stable point in the first 45% of the sound.
    off = stable_offset(src, src_f0)
    if off > 0:
        off_r = int(off / ratio)
        if len(y) - off_r > int(0.15 * SR):
            y = y[off_r:]
    n = int(dur * SR)
    if len(y) < n:
        if loop and len(y) > int(0.08 * SR):
            head = y[: int(0.05 * SR)]
            body = y[int(0.05 * SR):] if len(y) > int(0.2 * SR) else y
            reps = int(math.ceil(n / max(1, len(body))))
            y = np.concatenate([head, np.tile(body, reps)])
        else:
            y = np.pad(y, (0, n - len(y)))
    y = y[:n].copy()
    return y * adsr(n, attack, release)


class Mix:
    def __init__(self, seconds: float):
        self.n = int(seconds * SR) + SR * 3
        self.buses = {k: np.zeros((self.n, 2), dtype=np.float32) for k in ("drums", "bass", "arp", "pad")}

    def add(self, bus: str, start_s: float, mono: np.ndarray, gain: float = 1.0, pan: float = 0.0):
        s = int(start_s * SR)
        if s >= self.n:
            return
        m = mono[: self.n - s] * gain
        ang = (pan + 1) * 0.25 * math.pi
        self.buses[bus][s: s + len(m), 0] += m * math.cos(ang)
        self.buses[bus][s: s + len(m), 1] += m * math.sin(ang)


def chord_sequence(section: dict) -> list[dict]:
    chords = section["chords"]
    return [chords[b % len(chords)] for b in range(section["bars"])]


def section_timeline(plan: dict) -> list[dict]:
    bar_s = 4 * 60.0 / plan["bpm"]
    t = 0.0
    out = []
    for s in plan["sections"]:
        out.append({**s, "start": t, "bar_s": bar_s, "end": t + s["bars"] * bar_s})
        t += s["bars"] * bar_s
    return out


def drum_steps(kind: str, pattern: str) -> list[tuple[float, float]]:
    """Return (step_in_16ths, velocity) within one bar."""
    if pattern == "off":
        return []
    if kind == "kick":
        if pattern == "four":
            return [(i, 1.0) for i in (0, 4, 8, 12)]
        if pattern == "half":
            return [(0, 1.0), (8, 0.9)]
        if pattern == "dnb":
            return [(0, 1.0), (10, 0.9)]
    if kind in ("clap", "snare"):
        if pattern == "backbeat":
            return [(4, 0.9), (12, 0.9)]
        if pattern == "four":
            return [(i, 0.7) for i in (0, 4, 8, 12)]
        if pattern == "roll":
            return [(i, 0.25 + 0.05 * i) for i in range(8, 16)]
    if kind == "hat_closed":
        if pattern == "8ths":
            return [(i, 0.55 if i % 4 == 0 else 0.75) for i in range(0, 16, 2)]
        if pattern == "16ths":
            return [(i, 0.7 if i % 2 == 0 else 0.45) for i in range(16)]
        if pattern == "offbeat":
            return [(i, 0.7) for i in (2, 6, 10, 14)]
    if kind == "hat_open":
        if pattern == "offbeat":
            return [(i, 0.7) for i in (2, 6, 10, 14)]
        if pattern == "8ths":
            return [(i, 0.5) for i in range(0, 16, 2)]
    return []


def render_drums(mix: Mix, timeline: list[dict], kit: dict, bank: str, kick_times: list[float]):
    rng = random.Random(3)
    samples = {}
    bank_files = kit["banks"].get(bank) or kit["banks"]["clean"]
    for k, files in bank_files.items():
        files = files or kit["banks"]["clean"].get(k, [])
        samples[k] = [load_mono(WEB / f) for f in files]
    gains = {"kick": 0.95, "clap": 0.55, "snare": 0.5, "hat_closed": 0.28, "hat_open": 0.26}
    pans = {"kick": 0.0, "clap": 0.05, "snare": -0.05, "hat_closed": 0.25, "hat_open": -0.3}
    for sec in timeline:
        step_s = sec["bar_s"] / 16
        drums = sec["drums"]
        for bar in range(sec["bars"]):
            bar_start = sec["start"] + bar * sec["bar_s"]
            last_bar = bar == sec["bars"] - 1
            for kind in ("kick", "clap", "snare", "hat_closed", "hat_open"):
                pat = drums.get(kind, "off")
                hits = drum_steps(kind, pat)
                if not samples.get(kind):
                    continue
                for st, vel in hits:
                    t = bar_start + st * step_s
                    y = samples[kind][0 if kind == "kick" else rng.randrange(len(samples[kind]))]
                    mix.add("drums", t, y, gains[kind] * vel, pans[kind])
                    if kind == "kick":
                        kick_times.append(t)
                if kind == "snare" and last_bar and sec["name"].lower() in ("build", "pre-chorus", "riser") and pat == "off":
                    for j, st in enumerate(range(8, 16)):
                        mix.add("drums", bar_start + st * step_s, samples[kind][0], 0.2 + 0.05 * j, -0.05)


CHORD_ROOT_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def chord_root_pc(chord: dict) -> int:
    name = str(chord.get("name", "")).strip()
    if name and name[0].upper() in CHORD_ROOT_PC:
        pc = CHORD_ROOT_PC[name[0].upper()]
        if len(name) > 1 and name[1] in "#\u266f":
            pc += 1
        elif len(name) > 1 and name[1] in "b\u266d":
            pc -= 1
        return pc % 12
    return chord["notes"][0] % 12


def bass_root(chord: dict, octave: int) -> int:
    root_pc = chord_root_pc(chord)
    m = 12 * (octave + 1) + root_pc
    while m > 12 * (octave + 1) + 6:
        m -= 12
    return m


def render_bass(mix: Mix, timeline: list[dict], src: np.ndarray, f0: float, gain=1.25):
    for sec in timeline:
        b = sec["bass"]
        if not b["enabled"]:
            continue
        step_s = sec["bar_s"] / 16
        for bar, chord in enumerate(chord_sequence(sec)):
            bar_start = sec["start"] + bar * sec["bar_s"]
            root = bass_root(chord, b["octave"])
            pat = b["pattern"]
            if pat == "offbeat8":
                events = [(s, root, 1.6) for s in (2, 6, 10, 14)]
            elif pat == "eighths":
                events = [(s, root, 1.7) for s in range(0, 16, 2)]
            elif pat == "16ths":
                events = [(s, root if s % 4 != 3 else root + 12, 0.85) for s in range(16)]
            elif pat == "gallop":
                events = []
                for beat in range(4):
                    events += [(beat * 4, root, 1.6), (beat * 4 + 2, root, 0.85), (beat * 4 + 3, root, 0.85)]
            else:
                events = [(0, root, 15.0)]
            for st, note, dur_steps in events:
                dur = dur_steps * step_s
                y = pitched_note(src, f0, note, dur, attack=0.004, release=min(0.05, dur * 0.4))
                mix.add("bass", bar_start + st * step_s, y, gain, 0.0)


def arp_sequence(chord: dict, pattern: str, octaves: int, base_midi=60) -> list[int]:
    pcs = sorted(set(n % 12 for n in chord["notes"]))
    notes = []
    for o in range(octaves):
        for pc in pcs:
            m = 12 * (base_midi // 12) + pc + 12 * o
            if m < base_midi - 5:
                m += 12
            notes.append(m)
    notes = sorted(notes)
    if pattern == "down":
        return notes[::-1]
    if pattern == "updown":
        return notes + notes[-2:0:-1]
    return notes


def render_arp(mix: Mix, timeline: list[dict], src: np.ndarray, f0: float, rng: random.Random):
    for sec in timeline:
        a = sec["arp"]
        if not a["enabled"]:
            continue
        div = 1 if a["rate"] == 16 else 2
        step_s = sec["bar_s"] / 16
        for bar, chord in enumerate(chord_sequence(sec)):
            bar_start = sec["start"] + bar * sec["bar_s"]
            if a["pattern"] == "chord":
                seq = sorted(n if n >= 60 else n + 12 for n in chord["notes"])
            else:
                seq = arp_sequence(chord, a["pattern"], a["octaves"])
            steps = list(range(0, 16, div))
            for i, st in enumerate(steps):
                note = rng.choice(seq) if a["pattern"] == "random" else seq[i % len(seq)]
                dur = step_s * div * a["gate"] + 0.05
                y = pitched_note(src, f0, note, dur, attack=0.003, release=min(0.08, dur * 0.5), loop=False)
                vel = 0.34 if st % 4 == 0 else 0.27
                pan = 0.35 * math.sin(i * 1.3)
                mix.add("arp", bar_start + st * step_s, y, vel, pan)


def render_pad(mix: Mix, timeline: list[dict], sources: list, rng: random.Random, grain_ms=220.0, density=18.0):
    glen = int(grain_ms / 1000 * SR)
    hann = (0.5 * (1 - np.cos(2 * np.pi * np.arange(glen) / glen))).astype(np.float32)
    for sec in timeline:
        p = sec["pad"]
        if not p["enabled"]:
            continue
        for bar, chord in enumerate(chord_sequence(sec)):
            bar_start = sec["start"] + bar * sec["bar_s"]
            notes = [n + 12 if n < 55 else n for n in chord["notes"]]
            span = sec["bar_s"] + 0.25
            n_grains = int(span * density)
            for g in range(n_grains):
                t = bar_start + g / density + rng.uniform(-0.01, 0.01)
                src, sf0 = rng.choice(sources)
                note = notes[g % len(notes)]
                if rng.random() < 0.25:
                    note -= 12
                ratio = midi_hz(note) / max(30.0, sf0) * 2 ** (rng.uniform(-6, 6) / 1200)
                need = int(glen * ratio) + 2
                if len(src) <= need + 4:
                    continue
                lo_frac = max(0.05, stable_offset(src, sf0) / max(1, len(src)))
                start = rng.uniform(min(lo_frac, 0.6), 0.9) * (len(src) - need - 2)
                idx = start + np.arange(glen) * ratio
                i0 = idx.astype(np.int64)
                frac = (idx - i0).astype(np.float32)
                grain = (src[i0] * (1 - frac) + src[i0 + 1] * frac) * hann
                mix.add("pad", max(0.0, t), grain, 0.30 * p["level"] / math.sqrt(len(notes)), rng.uniform(-0.7, 0.7))


def pad_section_envelope(mix: Mix, timeline: list[dict]):
    env = np.zeros(mix.n, dtype=np.float32)
    for sec in timeline:
        if not sec["pad"]["enabled"]:
            continue
        s, e = int(sec["start"] * SR), int(sec["end"] * SR)
        env[s:e] = 1.0
        a = int(0.35 * SR)
        r = int(0.6 * SR)
        env[s:s + a] *= np.linspace(0, 1, a)
        env[max(s, e - r):e] *= np.linspace(1, 0, min(r, e - s))
    mix.buses["pad"] *= env[:, None]


def reverb_ir(seconds=2.2, decay=3.2, seed=11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.linspace(0, 1, n)
    ir = rng.standard_normal((n, 2)).astype(np.float32) * (np.power(1 - t, decay)[:, None])
    sos = butter(2, 6000, "lowpass", fs=SR, output="sos")
    ir = sosfilt(sos, ir, axis=0).astype(np.float32)
    ir /= np.sqrt(np.sum(ir ** 2, axis=0, keepdims=True)) + 1e-9
    return ir


def apply_reverb(x: np.ndarray, ir: np.ndarray, wet: float) -> np.ndarray:
    out = x.copy()
    for ch in range(2):
        w = fftconvolve(x[:, ch], ir[:, ch])[: len(x)]
        out[:, ch] = x[:, ch] * (1 - 0.3 * wet) + w * wet
    return out


def ping_pong_delay(x: np.ndarray, delay_s: float, feedback: float, wet: float) -> np.ndarray:
    d = int(delay_s * SR)
    out = np.zeros_like(x)
    cur = x.copy()
    for k in range(6):
        shifted = np.zeros_like(x)
        if d < len(x):
            shifted[d:] = cur[:-d][:, ::-1] if k % 2 == 0 else cur[:-d]
        cur = shifted * feedback
        out += cur
    return x + out * wet


def sidechain(x: np.ndarray, kick_times: list[float], depth=0.55, release=0.22) -> np.ndarray:
    env = np.ones(len(x), dtype=np.float32)
    rl = int(release * SR)
    curve = 1 - depth * np.exp(-np.linspace(0, 5, rl))
    for t in kick_times:
        s = int(t * SR)
        e = min(len(x), s + rl)
        if s < len(x):
            env[s:e] = np.minimum(env[s:e], curve[: e - s])
    return x * env[:, None]


def highpass(x: np.ndarray, hz: float) -> np.ndarray:
    return sosfilt(butter(2, hz, "highpass", fs=SR, output="sos"), x, axis=0).astype(np.float32)


def lowpass(x: np.ndarray, hz: float) -> np.ndarray:
    return sosfilt(butter(2, hz, "lowpass", fs=SR, output="sos"), x, axis=0).astype(np.float32)


def resolve_role_sounds(plan: dict) -> dict:
    """Map roles to (audio, f0, id). Falls back to map samples by stem if the latent tool produced nothing."""
    roles = {}
    for s in plan.get("ai_sounds", []):
        p = WEB / s["file"]
        if p.exists():
            roles[s["role"]] = (load_mono(p), float(s["f0"]), s["id"])
    manifest = json.loads((WEB / "data" / "manifest.json").read_text())
    samples = manifest["samples"]
    fallback = {
        "pad": lambda s: s["stem"] in ("other", "vocals"),
        "arp": lambda s: s["stem"] in ("other", "oneshot"),
        "bass": lambda s: s["stem"] == "bass",
    }
    for role in ("pad", "arp", "bass"):
        if role not in roles:
            cands = [s for s in samples if fallback[role](s)] or samples
            cands = sorted(cands, key=lambda s: s["centroid"])
            pick = cands[len(cands) // 3]
            roles[role] = (load_mono(WEB / pick["file"]), float(pick["f0"]), pick["id"])
    return roles


def render(plan: dict, name: str) -> dict:
    RENDERS.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    timeline = section_timeline(plan)
    total = timeline[-1]["end"]
    mix = Mix(total + 2.0)
    kit = json.loads((WEB / "data" / "drums" / "kit.json").read_text())
    roles = resolve_role_sounds(plan)

    kick_times: list[float] = []
    render_drums(mix, timeline, kit, plan.get("drum_bank", "clean"), kick_times)
    bass_src, bass_f0, _ = roles["bass"]
    render_bass(mix, timeline, bass_src, bass_f0)
    arp_src, arp_f0, _ = roles["arp"]
    render_arp(mix, timeline, arp_src, arp_f0, rng)
    pad_src, pad_f0, _ = roles["pad"]
    render_pad(mix, timeline, [(pad_src, pad_f0)], rng)
    pad_section_envelope(mix, timeline)

    beat = 60.0 / plan["bpm"]
    bass = lowpass(highpass(mix.buses["bass"], 35), 1200)
    # light saturation adds harmonics so the bass reads on small phone speakers
    bass = np.tanh(bass * 2.2) / 1.6
    pad = highpass(mix.buses["pad"], 160)
    arp = highpass(mix.buses["arp"], 220)
    drums = mix.buses["drums"]

    pad = sidechain(pad, kick_times, depth=0.5, release=beat * 0.9)
    bass = sidechain(bass, kick_times, depth=0.45, release=beat * 0.6)

    ir = reverb_ir()
    wet_r = plan.get("fx", {}).get("reverb", 0.28)
    wet_d = plan.get("fx", {}).get("delay", 0.18)
    pad = apply_reverb(pad, ir, wet_r)
    arp = apply_reverb(arp, ir, wet_r * 0.8)
    arp = ping_pong_delay(arp, beat * 0.75, 0.38, wet_d)

    out = drums * 1.0 + bass * 0.9 + arp * 0.85 + pad * 0.9
    end = int((total + 2.5) * SR)
    out = out[:end]
    out = np.tanh(out * 1.1)
    peak = float(np.max(np.abs(out))) + 1e-9
    out = out * (0.89 / peak)
    fi = int(0.01 * SR)
    out[:fi] *= np.linspace(0, 1, fi)[:, None]
    fo = int(1.5 * SR)
    out[-fo:] *= np.linspace(1, 0, fo)[:, None]

    wav = RENDERS / f"{name}.wav"
    mp3 = RENDERS / f"{name}.mp3"
    sf.write(str(wav), out, SR, subtype="PCM_16")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-b:a", "192k", str(mp3)], check=True)
    return {"wav": str(wav), "mp3": str(mp3), "duration_s": round(len(out) / SR, 2),
            "roles": {k: v[2] for k, v in roles.items()}, "kick_count": len(kick_times),
            "timeline": [{"name": s["name"], "start": round(s["start"], 2), "end": round(s["end"], 2), "bars": s["bars"]} for s in timeline]}


def verify(plan: dict, wav: Path) -> dict:
    y, _ = librosa.load(str(wav), sr=22050, mono=True)
    sr = 22050
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
    tempo = float(np.atleast_1d(tempo)[0])
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, units="time")
    bpm = plan["bpm"]
    ratios = [tempo / bpm, tempo * 2 / bpm, tempo / 2 / bpm]
    tempo_ok = any(abs(r - 1) < 0.04 for r in ratios)

    timeline = section_timeline(plan)
    chord_checks = []
    section_checks = []
    # The kick fundamental sits near E1/D#1 and swamps full-band chroma, so the
    # chord check looks above 250 Hz (bass harmonics, pad, arp).
    y_hi = sosfilt(butter(6, 250, "highpass", fs=sr, output="sos"), y)
    chroma = librosa.feature.chroma_cqt(y=y_hi, sr=sr, hop_length=512, fmin=librosa.note_to_hz("C3"), n_octaves=4)
    times = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=512)
    for sec in timeline:
        hits_total, pcs_total, share_total = 0, 0, []
        for bar, chord in enumerate(chord_sequence(sec)):
            bs = sec["start"] + bar * sec["bar_s"]
            be = bs + sec["bar_s"]
            mask = (times >= bs + 0.1) & (times < be)
            if not mask.any():
                continue
            c = chroma[:, mask].mean(axis=1)
            c = c / (c.sum() + 1e-9)
            pcs = sorted(set(n % 12 for n in chord["notes"]))
            top = np.argsort(c)[::-1][: len(pcs) + 1].tolist()
            hits_total += sum(1 for p in pcs if p in top)
            pcs_total += len(pcs)
            share_total.append(float(sum(c[p] for p in pcs)))
        chord_checks.append({
            "section": sec["name"],
            "chord_tone_hits": f"{hits_total}/{pcs_total}",
            "hit_rate": round(hits_total / max(1, pcs_total), 3),
            "chord_chroma_share": round(float(np.mean(share_total)) if share_total else 0.0, 3),
        })
        s0, s1 = sec["start"], sec["end"]
        seg = y[int(s0 * sr): int(s1 * sr)]
        rms = float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
        n_on = int(np.sum((onsets >= s0) & (onsets < s1)))
        section_checks.append({"section": sec["name"], "rms_db": round(20 * math.log10(rms + 1e-9), 1),
                               "onsets_per_bar": round(n_on / max(1, sec["bars"]), 2)})

    bass_check = check_bass_roots(plan, y, sr, timeline)
    return {
        "bass_roots": bass_check,
        "chord_check_band": "above 250 Hz",
        "target_bpm": bpm,
        "detected_tempo": round(tempo, 2),
        "tempo_matches": bool(tempo_ok),
        "beat_count": int(len(beats)),
        "onset_count": int(len(onsets)),
        "chords": chord_checks,
        "sections": section_checks,
    }



def check_bass_roots(plan: dict, y: np.ndarray, sr: int, timeline: list) -> dict:
    """Template check: in offbeat windows of bass bars, correlate the low-band spectrum
    (log frequency) with harmonic templates of each pitch class; report how often the
    chord root (or its octave) wins. Template matching is robust to kick tail bleed."""
    low = sosfilt(butter(4, 400, "lowpass", fs=sr, output="sos"), y)
    grid = np.geomspace(30.0, 400.0, 240)
    templates = {}
    for pc in range(12):
        t = np.zeros_like(grid)
        for midi in range(24, 60):
            if midi % 12 != pc:
                continue
            f0 = 440.0 * 2 ** ((midi - 69) / 12)
            for h, amp in ((1, 1.0), (2, 0.6), (3, 0.4), (4, 0.25)):
                t += amp * np.exp(-0.5 * (np.log2(grid / (f0 * h)) / 0.025) ** 2)
        templates[pc] = t / (np.linalg.norm(t) + 1e-9)
    ok = total = 0
    details = []
    for sec in timeline:
        if not sec["bass"]["enabled"]:
            continue
        step = sec["bar_s"] / 16
        sec_ok = sec_n = 0
        for b, chord in enumerate(chord_sequence(sec)):
            bs = sec["start"] + b * sec["bar_s"]
            scores = np.zeros(12)
            for st in (2, 6, 10, 14):
                a = bs + st * step + 0.03
                seg = low[int(a * sr): int((a + step * 1.2) * sr)]
                if len(seg) < 512:
                    continue
                S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=len(seg) * 8))
                f = np.fft.rfftfreq(len(seg) * 8, 1 / sr)
                Sg = np.interp(grid, f, S)
                Sg = Sg / (np.linalg.norm(Sg) + 1e-9)
                for pc in range(12):
                    scores[pc] += float(np.dot(Sg, templates[pc]))
            root = chord_root_pc(chord)
            sec_ok += int(int(np.argmax(scores)) == root)
            sec_n += 1
        ok += sec_ok
        total += sec_n
        details.append({"section": sec["name"], "bars_ok": str(sec_ok) + "/" + str(sec_n)})
    return {"bars_ok": str(ok) + "/" + str(total), "sections": details}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    name = args.name or Path(args.plan).stem
    t0 = time.time()
    info = render(plan, name)
    info["render_s"] = round(time.time() - t0, 1)
    info["verification"] = verify(plan, Path(info["wav"]))
    (RENDERS / f"{name}.report.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
