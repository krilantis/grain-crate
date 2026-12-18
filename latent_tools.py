#!/usr/bin/env python3
"""
Grain Crate - server-side latent sound tool (runs in the DAC venv).

The arranger brain describes the sounds it wants in words (a role plus a
description, optionally "between X and Y"). This tool matches those words
against the short text tags of the encoded map sounds, picks source latents,
optionally interpolates two latents, decodes with Descript Audio Codec, labels
the pitch of the result, and writes the new sound plus a metadata record.

Usage (called by the server):
  .venv-dac/bin/python latent_tools.py request.json
request.json: {"job": "song-id", "sounds": [{"role": "pad", "want": "...", "morph": true|false}]}
Prints JSON: {"sounds": [...], "summary": [...]}
"""

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

BASE = Path(__file__).resolve().parent
LAT = BASE / "latents" / "map_latents.npz"
OUT = BASE / "web" / "data" / "ai-sounds"
SR = 44100

STOP = {"a", "an", "the", "with", "and", "of", "for", "in", "to", "sound", "sounds", "like", "some", "that", "between"}

# description word -> tag words that satisfy it (all matched against the tag text)
SYNONYMS = {
    "vocal": ["sung voice"], "vocals": ["sung voice"], "voice": ["sung voice"], "vox": ["sung voice"], "choir": ["sung voice"], "airy": ["sung voice", "bright"],
    "cello": ["dark cello"], "strings": ["dark cello", "instrumental"], "string": ["dark cello"],
    "bass": ["bass"], "sub": ["bass", "low"], "bassy": ["bass"],
    "pad": ["pad", "instrumental", "vocal"], "lead": ["lead", "pluck", "saw", "instrumental"],
    "pluck": ["pluck"], "plucky": ["pluck"], "keys": ["instrumental", "pluck"],
    "saw": ["saw"], "square": ["square"], "sine": ["sine"], "triangle": ["tri"], "acid": ["acid"],
    "synth": ["synth", "instrumental", "one-shot"], "instrumental": ["instrumental"],
    "trance": ["trance"], "pop": ["synth pop"], "synthpop": ["synth pop"], "cello-ish": ["dark cello"],
    "dark": ["dark"], "warm": ["warm"], "bright": ["bright"], "mellow": ["warm"], "soft": ["warm"], "cold": ["dark"],
    "low": ["low register"], "deep": ["low register"], "mid": ["mid register"], "high": ["high register"],
}


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z\-]+", text.lower()) if t not in STOP]


ROLE_PREFS = {
    "pad": [("sung voice", 0.4), ("instrumental", 0.4), ("pad", 0.8), ("bass", -0.8), ("one-shot", -0.3)],
    "arp": [("pluck", 1.2), ("saw", 0.6), ("square", 0.4), ("instrumental", 0.3), ("bright", 0.4), ("bass", -0.8)],
    "bass": [("bass", 1.5), ("low register", 0.6), ("sung voice", -0.6)],
    "lead": [("saw", 0.8), ("pluck", 0.6), ("bright", 0.3)],
}


def score(desc: str, tag: str, role: str = "") -> float:
    tag_l = tag.lower()
    s = 0.0
    toks = tokens(desc)
    for tok in toks:
        wants = SYNONYMS.get(tok, [tok])
        if any(w in tag_l for w in wants):
            s += 1.0
    if "cello" in toks and "vocal" not in toks and tag_l.startswith("instrumental from dark cello"):
        s += 0.8
    if "cello" in toks and "vocal" not in toks and tag_l.startswith("sung voice"):
        s -= 0.4
    for word, w in ROLE_PREFS.get(role, []):
        if word in tag_l:
            s += w
    return s


CAT_MIDI: list = []


def midi_of(i: int) -> float:
    return float(CAT_MIDI[i])


def pick(desc: str, tags: list[str], exclude: set[int], rng: np.random.Generator, role: str = "", near_midi=None) -> tuple[int, float]:
    scores = np.array([score(desc, t, role) for t in tags])
    if near_midi is not None and CAT_MIDI:
        # prefer partners within about an octave (after octave folding) so pitch alignment stays gentle
        for j in range(len(scores)):
            d = abs(12 * np.log2(max(CAT_MIDI[j], 1e-6) / max(near_midi, 1e-6)))
            d = abs(d - 12 * round(d / 12))
            scores[j] -= 0.08 * min(d, 6.0) + (0.6 if abs(CAT_MIDI[j] - near_midi) > 19 else 0.0)
    for i in exclude:
        scores[i] = -1
    best = scores.max()
    cands = np.where(scores >= best - 1e-9)[0]
    return int(rng.choice(cands)), float(best)


def split_between(want: str) -> tuple[str, str] | None:
    m = re.search(r"between\s+(.+?)\s+and\s+(.+)", want, flags=re.I)
    if m:
        return m.group(1), m.group(2)
    m = re.search(r"(.+?)\s+(?:meets|x|crossed with|blended with|mixed with)\s+(.+)", want, flags=re.I)
    if m:
        return m.group(1), m.group(2)
    return None


def detect_f0(y: np.ndarray, sr: int = SR) -> tuple[float, float]:
    """Autocorrelation pitch estimate on the middle of the sound; returns (f0, confidence)."""
    mid = y[len(y) // 4: len(y) // 4 + int(0.5 * sr)]
    if len(mid) < 2048:
        mid = y
    mid = mid - np.mean(mid)
    if np.max(np.abs(mid)) < 1e-4:
        return 0.0, 0.0
    ac = np.correlate(mid, mid, mode="full")[len(mid) - 1:]
    lo, hi = int(sr / 1000), int(sr / 50)
    seg = ac[lo:hi]
    if len(seg) < 3:
        return 0.0, 0.0
    k = int(np.argmax(seg)) + lo
    conf = float(ac[k] / (ac[0] + 1e-9))
    # parabolic interpolation
    if 0 < k < len(ac) - 1:
        a, b, c = ac[k - 1], ac[k], ac[k + 1]
        denom = (a - 2 * b + c)
        k = k + (0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0)
    return float(sr / k), conf



def load_map_audio(sid: str) -> np.ndarray:
    path = BASE / "web" / "data" / "samples" / f"{sid}.mp3"
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def shift_to_pitch(y: np.ndarray, f_from: float, f_to: float) -> np.ndarray:
    """Resample so a sound at f_from sounds at f_to, keeping the original length."""
    ratio = f_to / max(1e-6, f_from)
    n = len(y)
    src_idx = np.arange(n) * ratio
    src_idx = src_idx[src_idx < n - 1]
    i0 = src_idx.astype(np.int64)
    frac = (src_idx - i0).astype(np.float32)
    out = y[i0] * (1 - frac) + y[i0 + 1] * frac
    if len(out) < n:
        out = np.pad(out, (0, n - len(out)))
    return out.astype(np.float32)


def encode_audio(model, y: np.ndarray):
    x = model.preprocess(torch.from_numpy(np.ascontiguousarray(y))[None, None, :], SR)
    with torch.no_grad():
        z, *_ = model.encode(x)
    return z[0].cpu().numpy().astype(np.float32)


def main():
    req = json.loads(Path(sys.argv[1]).read_text())
    job = re.sub(r"[^a-zA-Z0-9_\-]", "", str(req.get("job", "job")))[:48] or "job"
    requests = req.get("sounds") or []
    OUT.mkdir(parents=True, exist_ok=True)

    data = np.load(LAT, allow_pickle=False)
    ids = [str(x) for x in data["ids"]]
    tags = [str(x) for x in data["tags"]]
    Z = data["z"]
    lengths = data["lengths"]
    f0s = data["f0"]
    CAT_MIDI.extend((69 + 12 * np.log2(np.maximum(f0s, 1e-6) / 440.0)).tolist())

    import dac
    model = dac.DAC.load(dac.utils.download(model_type="44khz")).eval()
    rng = np.random.default_rng(abs(hash(job)) % (2 ** 32))

    def latent(i: int) -> np.ndarray:
        return Z[i, :, : int(lengths[i])].astype(np.float32)

    results, summary = [], []
    used: set[int] = set()
    for n, r in enumerate(requests[:6]):
        role = re.sub(r"[^a-z]", "", str(r.get("role", f"sound{n}")).lower()) or f"sound{n}"
        want = str(r.get("want", "")).strip()[:200]
        morph_flag = bool(r.get("morph", False))
        pair = split_between(want)
        t0 = time.time()
        pitch_shift_semitones = 0.0
        if pair or morph_flag:
            if pair:
                ia, sa = pick(pair[0], tags, set(), rng, role)
                ib, sb = pick(pair[1], tags, {ia}, rng, role, near_midi=midi_of(ia))
                alpha = 0.5
            else:
                ia, sa = pick(want, tags, used, rng, role)
                # partner: a different sound that also matches, for a gentle variation
                ib, sb = pick(want, tags, used | {ia}, rng, role)
                alpha = 0.35
            za, zb = latent(ia), latent(ib)
            # Pitch-align B to A before morphing, otherwise the hybrid carries two
            # fundamentals and cannot be played as one pitched note.
            fa, fb = float(f0s[ia]), float(f0s[ib])
            semis = 12 * np.log2(max(fb, 1e-6) / max(fa, 1e-6))
            semis_oct = semis - 12 * round(semis / 12)
            pitch_shift_semitones = round(float(-semis_oct), 2)
            if abs(semis_oct) > 0.15:
                yb = shift_to_pitch(load_map_audio(ids[ib]), fb, fb * 2 ** (-semis_oct / 12))
                zb = encode_audio(model, yb)
            T = min(za.shape[1], zb.shape[1])
            zm = (1 - alpha) * za[:, :T] + alpha * zb[:, :T]
            with torch.no_grad():
                y = model.decode(torch.from_numpy(zm)[None])[0, 0].cpu().numpy()
            src = [
                {"id": ids[ia], "tag": tags[ia]},
                {"id": ids[ib], "tag": tags[ib]},
            ]
            kind = "morph"
            used |= {ia, ib}
            desc_line = (f"{role}: morphed \"{tags[ia]}\" ({ids[ia]}) with \"{tags[ib]}\" ({ids[ib]}) "
                         f"at {int(round(alpha * 100))}% toward the second, for \"{want}\"")
        else:
            ia, sa = pick(want, tags, used, rng, role)
            with torch.no_grad():
                y = model.decode(torch.from_numpy(latent(ia))[None])[0, 0].cpu().numpy()
            src = [{"id": ids[ia], "tag": tags[ia]}]
            kind = "pick"
            used.add(ia)
            desc_line = f"{role}: picked \"{tags[ia]}\" ({ids[ia]}) for \"{want}\""

        y = y.astype(np.float32)
        peak = float(np.max(np.abs(y))) + 1e-9
        y = y * (0.89 / peak)
        fade = int(0.01 * SR)
        y[:fade] *= np.linspace(0, 1, fade)
        y[-fade:] *= np.linspace(1, 0, fade)
        f0, conf = detect_f0(y)
        if kind == "morph":
            f0 = float(f0s[ia])
        elif conf < 0.3 or not (40 < f0 < 1200):
            # fall back to the source pitch label(s)
            f0 = float(np.mean([f0s[ids.index(s["id"])] for s in src]))
        sid = f"ai_{job}_{role}"
        wav = OUT / f"{sid}.wav"
        sf.write(str(wav), y, SR, subtype="PCM_16")
        rec = {
            "id": sid, "role": role, "want": want, "kind": kind, "sources": src,
            "f0": round(float(f0), 2), "pitch_conf": round(float(conf), 3),
            "aligned_semitones": pitch_shift_semitones if kind == "morph" else 0.0,
            "file": f"data/ai-sounds/{sid}.wav", "duration": round(len(y) / SR, 3),
            "decode_s": round(time.time() - t0, 2),
        }
        (OUT / f"{sid}.json").write_text(json.dumps(rec, indent=1))
        results.append(rec)
        summary.append(desc_line)

    print(json.dumps({"sounds": results, "summary": summary}))


if __name__ == "__main__":
    main()
