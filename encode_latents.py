#!/usr/bin/env python3
"""
Grain Crate - offline neural encoding of the map sounds with Descript Audio Codec.

Encodes every kept map sound (web/data/samples/*.mp3) to continuous DAC latents
(the 1024-d pre-quantizer latent z, ~86 frames/s at 44.1 kHz) and writes a short
text tag per sound from its existing metadata, so the AI side can pick sounds by
description instead of numbers.

Run with the DAC venv:  .venv-dac/bin/python encode_latents.py
Output: latents/map_latents.npz and latents/catalog.json (git-ignored, rebuilt offline)
"""

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

BASE = Path(__file__).resolve().parent
WEB = BASE / "web"
MANIFEST = WEB / "data" / "manifest.json"
OUT_DIR = BASE / "latents"
SR = 44100


def load_audio(path: Path) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def describe_sound(s: dict, bright_cuts, register_cuts) -> str:
    stem = s.get("stem", "")
    genre = s.get("genre", "")
    if stem == "oneshot" or genre.startswith("oneshot-"):
        src = "synth one-shot " + genre.replace("oneshot-", "").replace("_", " ")
    else:
        kind = {"vocals": "vocal", "bass": "bass", "other": "instrumental"}.get(stem, stem)
        src = kind + " from " + genre.replace("-", " ")
    c = float(s.get("centroid", 1000))
    bright = "dark" if c < bright_cuts[0] else ("warm" if c < bright_cuts[1] else "bright")
    m = float(s.get("midi", 60))
    reg = "low" if m < register_cuts[0] else ("mid" if m < register_cuts[1] else "high")
    return f"{src}, {bright}, {reg} register, note {s.get('note', '?')}"


def main():
    import dac

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text())
    samples = manifest["samples"]
    cents = np.array([s["centroid"] for s in samples], dtype=float)
    midis = np.array([s["midi"] for s in samples], dtype=float)
    bright_cuts = tuple(np.percentile(cents, [33, 66]))
    register_cuts = tuple(np.percentile(midis, [33, 66]))

    model = dac.DAC.load(dac.utils.download(model_type="44khz")).eval()

    ids, tags, zs, lens, f0s = [], [], [], [], []
    t0 = time.time()
    with torch.no_grad():
        for i, s in enumerate(samples):
            y = load_audio(WEB / s["file"])
            x = model.preprocess(torch.from_numpy(y)[None, None, :], SR)
            z, *_ = model.encode(x)
            z = z[0].cpu().numpy().astype(np.float16)
            ids.append(s["id"])
            tags.append(describe_sound(s, bright_cuts, register_cuts))
            zs.append(z)
            lens.append(z.shape[1])
            f0s.append(float(s["f0"]))
            if (i + 1) % 50 == 0 or i + 1 == len(samples):
                print(f"  encoded {i + 1}/{len(samples)} in {time.time() - t0:.0f}s", flush=True)

    dim = zs[0].shape[0]
    tmax = max(lens)
    Z = np.zeros((len(zs), dim, tmax), dtype=np.float16)
    for i, z in enumerate(zs):
        Z[i, :, : z.shape[1]] = z
    np.savez_compressed(
        OUT_DIR / "map_latents.npz",
        ids=np.array(ids), tags=np.array(tags), z=Z, lengths=np.array(lens),
        f0=np.array(f0s, dtype=np.float32),
        model=np.array("descript-audio-codec 44khz 8kbps (MIT)"), sr=np.array(SR),
    )
    catalog = [{"id": i, "tag": t, "f0": round(f, 2)} for i, t, f in zip(ids, tags, f0s)]
    (OUT_DIR / "catalog.json").write_text(json.dumps(catalog, indent=0))
    size_mb = (OUT_DIR / "map_latents.npz").stat().st_size / 1e6
    print(f"DONE {len(ids)} sounds, z shape {Z.shape}, {size_mb:.1f} MB, {time.time() - t0:.0f}s")
    for c in catalog[:6]:
        print(" ", c)


if __name__ == "__main__":
    main()
