#!/usr/bin/env python3
"""
Grain Crate - drum kit builder.

Builds the arranger drum kit in two banks:
  clean  - CC0 code-synthesized one-shots from /srv/samples-build/out/ac_code
           (kick / snare / clap / closed hat / open hat), the default kit.
  stems  - hits sliced at onsets from the Demucs drum stems in
           /srv/music-library/STEMS (read-only), kept only if the slice is an
           isolated hit: peak right after the slice start, decays before the
           next onset, and matches the class spectrum.

Reads the library read-only; writes only /srv/grain-crate/web/data/drums/.
"""

import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

SR = 44100
STEMS = Path(__file__).resolve().parent / "input" / "STEMS"
AC = Path(__file__).resolve().parent / "input" / "cc0-drums"
OUT = Path(__file__).resolve().parent / "web" / "data" / "drums"
CLASSES = ["kick", "snare", "clap", "hat_closed", "hat_open"]
MAX_LEN = {"kick": 0.55, "snare": 0.40, "clap": 0.40, "hat_closed": 0.12, "hat_open": 0.45}

# Curated CC0 one-shots by recipe label (two per class where available)
AC_PICKS = {
    "kick": ["trance_hard", "festival", "house_punch", "trance_mid"],
    "snare": ["snappy", "high_pop", "studio"],
    "clap": ["clap_909", "clap_tight", "clap_bright"],
    "hat_closed": ["tight_909", "crisp", "bright"],
    "hat_open": ["open_909", "open_short", "open_bright"],
}


def band_feats(y: np.ndarray) -> dict:
    n = len(y)
    spec = np.abs(np.fft.rfft(y * np.hanning(n))) ** 2
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    tot = float(spec.sum()) + 1e-12
    return {
        "low": float(spec[freqs < 150].sum()) / tot,
        "mid": float(spec[(freqs >= 150) & (freqs < 2500)].sum()) / tot,
        "high": float(spec[freqs >= 5000].sum()) / tot,
        "centroid": float((spec * freqs).sum() / tot),
    }


def classify(f: dict) -> str | None:
    if f["low"] > 0.55 and f["centroid"] < 900:
        return "kick"
    if f["high"] > 0.45 and f["centroid"] > 5000:
        return "hat"
    if f["mid"] > 0.45 and f["low"] < 0.35 and 300 < f["centroid"] < 4500:
        return "snare_clap"
    return None


def rms_env(y: np.ndarray, hop_s: float = 0.005) -> np.ndarray:
    hop = max(1, int(hop_s * SR))
    return np.array([np.sqrt(np.mean(y[i:i + hop] ** 2)) for i in range(0, max(hop, len(y)), hop)])


def isolated(seg: np.ndarray, gap_s: float) -> tuple[bool, dict]:
    env = rms_env(seg)
    if len(env) < 4:
        return False, {}
    pk = int(np.argmax(env))
    peak = float(env[pk]) + 1e-9
    attack_s = pk * 0.005
    # level just before the next onset relative to the peak
    gap_idx = min(len(env) - 1, int(max(gap_s - 0.008, 0.0) / 0.005))
    end_ratio = float(env[gap_idx]) / peak
    # second hump after the decay (another hit bleeding in)
    after = env[pk:]
    min_after = float(np.min(after[: max(1, gap_idx - pk + 1)])) / peak if gap_idx > pk else 1.0
    info = {"attack_s": round(attack_s, 3), "end_ratio": round(end_ratio, 3), "min_after": round(min_after, 3)}
    ok = attack_s <= 0.015 and gap_s >= 0.09 and (end_ratio < 0.35 or gap_s > 0.45)
    return ok, info


def fade(y: np.ndarray, cls: str) -> np.ndarray:
    y = y[: int(MAX_LEN[cls] * SR)].astype(np.float32).copy()
    peak = float(np.max(np.abs(y))) + 1e-9
    y *= 0.89 / peak
    fo = min(int(0.015 * SR), len(y) // 3)
    if fo > 1:
        y[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32) ** 0.7
    fi = min(int(0.0008 * SR), len(y) // 8)
    if fi > 1:
        y[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    return y


def slice_stem(path: Path) -> list[dict]:
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    if len(y) > 24 * SR:
        y = y[int(8 * SR): len(y) - int(4 * SR)]
    onsets = librosa.onset.onset_detect(y=y, sr=SR, hop_length=256, units="samples", delta=0.1)
    out = []
    for i, s in enumerate(onsets):
        nxt = onsets[i + 1] if i + 1 < len(onsets) else len(y)
        s0 = max(0, int(s) - int(0.002 * SR))
        gap = (nxt - s0) / SR
        seg = y[s0: min(len(y), s0 + int(0.6 * SR))]
        if len(seg) < int(0.04 * SR) or float(np.max(np.abs(seg))) < 0.08:
            continue
        ok, info = isolated(seg, gap)
        if not ok:
            continue
        win = seg[: int(min(len(seg), max(0.06, min(gap, 0.3))) * SR)]
        f = band_feats(win)
        cls = classify(f)
        if cls is None:
            continue
        if cls == "hat":
            # open vs closed by decay within 80 ms
            env = rms_env(seg)
            pk = int(np.argmax(env))
            later = env[min(len(env) - 1, pk + 16)] / (env[pk] + 1e-9)
            cls = "hat_open" if later > 0.25 and gap > 0.18 else "hat_closed"
        if cls == "snare_clap":
            cls = "snare"
        out.append({"cls": cls, "seg": seg, "gap": gap, **info, **f})
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not AC.is_dir():
        raise SystemExit(f"No CC0 drum source folder at {AC}. The repo already ships the CC0 kit in web/data/drums; "
                         "put code-synthesized one-shots in input/cc0-drums/<class>/ to rebuild it.")
    for old in OUT.glob("*.wav"):
        old.unlink()

    manifest = {"sr": SR, "banks": {"clean": {}, "stems": {}}, "stats": {}}

    # clean bank from CC0 ac_code
    for cls in CLASSES:
        files = []
        labels = {}
        for j in sorted((AC / cls).glob("*.json")):
            labels[json.loads(j.read_text()).get("label")] = j.with_suffix(".wav")
        picks = [labels[l] for l in AC_PICKS[cls] if l in labels] or sorted((AC / cls).glob("*.wav"))[:3]
        for i, w in enumerate(picks):
            y, _ = librosa.load(str(w), sr=SR, mono=True)
            name = f"clean_{cls}_{i}.wav"
            sf.write(str(OUT / name), fade(y, cls), SR, subtype="PCM_16")
            files.append(f"data/drums/{name}")
        manifest["banks"]["clean"][cls] = files

    # stems bank from onset-sliced drum stems
    stems = sorted(p for p in STEMS.glob("*/*/drums.*") if p.parent.parent.name in ("trance", "synth-pop", "vocal-trance", "synth-pop-rock"))
    step = max(1, len(stems) // 16)
    chosen = stems[::step][:16]
    buckets: dict[str, list] = {c: [] for c in CLASSES}
    counts = {}
    for p in chosen:
        hits = slice_stem(p)
        counts[p.parent.name] = len(hits)
        for h in hits:
            h["song"] = p.parent.name
            buckets[h["cls"]].append(h)
    for cls in CLASSES:
        items = sorted(buckets[cls], key=lambda h: (h["end_ratio"], h["attack_s"]))
        files = []
        used = {}
        for h in items:
            if used.get(h["song"], 0) >= 2:
                continue
            used[h["song"]] = used.get(h["song"], 0) + 1
            name = f"stems_{cls}_{len(files)}.wav"
            sf.write(str(OUT / name), fade(h["seg"], cls), SR, subtype="PCM_16")
            files.append(f"data/drums/{name}")
            manifest["stats"].setdefault("stems_sources", {}).setdefault(cls, []).append(
                {"song": h["song"], "gap": round(h["gap"], 3), "attack_s": h["attack_s"], "end_ratio": h["end_ratio"]})
            if len(files) >= 4:
                break
        manifest["banks"]["stems"][cls] = files
    manifest["stats"]["stems_scanned"] = len(chosen)
    manifest["stats"]["isolated_hits_per_stem"] = counts
    manifest["default_bank"] = "clean"
    (OUT / "kit.json").write_text(json.dumps(manifest, indent=2))
    print("clean:", {c: len(v) for c, v in manifest["banks"]["clean"].items()})
    print("stems:", {c: len(v) for c, v in manifest["banks"]["stems"].items()})
    print("isolated hits per stem:", counts)


if __name__ == "__main__":
    main()
