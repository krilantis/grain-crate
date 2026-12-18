#!/usr/bin/env python3
"""
Grain Crate - arranger brain.

Turns a text prompt into a validated song plan:
  1. DeepSeek V4.1 Flash 1214 (via Synthetic, key from the environment only)
     writes the structure: key, BPM, sections with bar counts, chord
     progression per section, arp pattern, bass line, drum patterns, and the
     sounds it wants for each role, described in words.
  2. The plan is validated and clamped server-side; bad or missing output
     falls back to a safe built-in plan.
  3. The latent sound tool (latent_tools.py, DAC venv) picks or morphs sounds
     for those roles and returns sound ids.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parent
CATALOG = BASE / "latents" / "catalog.json"
DAC_PY = BASE / ".venv-dac" / "bin" / "python"
LATENT_TOOL = BASE / "latent_tools.py"

SYNTHETIC_BASE = os.environ.get("SYNTHETIC_BASE_URL", "https://api.synthetic.new/openai/v1").rstrip("/")
SYNTHETIC_MODEL = os.environ.get("SYNTHETIC_MODEL", "hf:deepseek-ai/DeepSeek-V4.1-Flash-1214")

NOTE_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
SCALES = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "phrygian": [0, 1, 3, 5, 7, 8, 10],
    "harmonic minor": [0, 2, 3, 5, 7, 8, 11],
}
DRUM_PATTERNS = {
    "kick": {"off", "four", "half", "dnb"},
    "clap": {"off", "backbeat", "four"},
    "snare": {"off", "backbeat", "roll"},
    "hat_closed": {"off", "8ths", "16ths", "offbeat"},
    "hat_open": {"off", "offbeat", "8ths"},
}
BASS_PATTERNS = {"off", "offbeat8", "eighths", "16ths", "root", "gallop"}
ARP_PATTERNS = {"up", "down", "updown", "chord", "random"}
ROLES = ("pad", "arp", "bass")


def clamp(v, lo, hi, default):
    try:
        v = float(v)
        if v != v:
            return default
        return max(lo, min(hi, v))
    except Exception:
        return default


def parse_key(text: str) -> tuple[str, int, str]:
    t = str(text or "").strip()
    m = re.match(r"^\s*([A-Ga-g])\s*([#b♯♭]?)\s*(.*)$", t)
    if not m:
        return "A minor", 9, "minor"
    pc = NOTE_PC[m.group(1).upper()]
    acc = m.group(2)
    if acc in ("#", "♯"):
        pc += 1
    elif acc in ("b", "♭"):
        pc -= 1
    pc %= 12
    rest = m.group(3).lower()
    mode = "minor" if ("min" in rest or rest.strip() == "m") else "major"
    for name in ("dorian", "phrygian", "harmonic minor"):
        if name in rest:
            mode = name
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    return f"{names[pc]} {mode}", pc, mode


def parse_chord(ch) -> dict | None:
    """Accept {name, notes:[midi]} or a chord name with notes."""
    if isinstance(ch, str):
        ch = {"name": ch}
    if not isinstance(ch, dict):
        return None
    notes = []
    for n in (ch.get("notes") or [])[:6]:
        try:
            ni = int(round(float(n)))
            if 36 <= ni <= 88:
                notes.append(ni)
        except Exception:
            pass
    name = str(ch.get("name", "chord"))[:14]
    if not notes:
        return None
    return {"name": name, "notes": sorted(set(notes))}


def diatonic_fallback_chords(tonic: int, mode: str) -> list[dict]:
    scale = SCALES.get(mode, SCALES["minor"])
    base = 48 + tonic  # around C3
    degs = [0, 5, 2, 6] if mode != "major" else [0, 4, 5, 3]
    out = []
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    for d in degs:
        root = base + scale[d % 7] + 12 * (d // 7)
        third = base + scale[(d + 2) % 7] + 12 * ((d + 2) // 7)
        fifth = base + scale[(d + 4) % 7] + 12 * ((d + 4) // 7)
        out.append({"name": names[root % 12] + ("m" if (third - root) % 12 == 3 else ""), "notes": [root, third, fifth]})
    return out


def fallback_plan(prompt: str) -> dict:
    p = (prompt or "").lower()
    pop = "pop" in p and "trance" not in p
    if pop:
        key, bpm = "C major", 112
        sections = [
            ("intro", 4, "off", "off", "8ths", "off", False, False),
            ("verse", 8, "four", "off", "8ths", "off", True, False),
            ("chorus", 8, "four", "backbeat", "16ths", "offbeat", True, True),
            ("verse", 4, "four", "off", "8ths", "off", True, True),
            ("chorus", 8, "four", "backbeat", "16ths", "offbeat", True, True),
            ("outro", 4, "off", "off", "8ths", "off", False, False),
        ]
        sounds = [
            {"role": "pad", "want": "warm bright synth pop keys or pad", "morph": False},
            {"role": "arp", "want": "bright pluck", "morph": False},
            {"role": "bass", "want": "warm bass", "morph": False},
        ]
        title = "Fallback Synth-Pop"
    else:
        key, bpm = "A minor", 136
        sections = [
            ("intro", 8, "off", "off", "offbeat", "off", False, False),
            ("build", 8, "four", "off", "16ths", "off", True, False),
            ("drop", 16, "four", "backbeat", "16ths", "offbeat", True, True),
            ("break", 8, "off", "off", "off", "off", False, False),
            ("drop", 8, "four", "backbeat", "16ths", "offbeat", True, True),
            ("outro", 4, "off", "off", "8ths", "off", False, False),
        ]
        sounds = [
            {"role": "pad", "want": "dark pad between cello and vocal", "morph": True},
            {"role": "arp", "want": "bright pluck trance", "morph": False},
            {"role": "bass", "want": "dark bass", "morph": False},
        ]
        title = "Fallback Dark Trance"
    _, tonic, mode = parse_key(key)
    chords = diatonic_fallback_chords(tonic, mode)
    secs = []
    for name, bars, kick, clap, hat, oh, bass_on, arp_on in sections:
        secs.append({
            "name": name, "bars": bars, "chords": chords,
            "arp": {"enabled": arp_on, "pattern": "up", "rate": 16, "octaves": 2, "gate": 0.6},
            "bass": {"enabled": bass_on, "pattern": "offbeat8" if not pop else "eighths", "octave": 2},
            "drums": {"kick": kick, "clap": clap, "snare": "off",
                      "hat_closed": hat if hat != "offbeat" else "off", "hat_open": "offbeat" if hat == "offbeat" else "off"},
            "pad": {"enabled": True, "level": 0.7 if name in ("drop", "chorus") else 0.85},
        })
    return {"title": title, "key": key, "bpm": bpm, "sections": secs, "sounds": sounds,
            "drum_bank": "clean", "fx": {"reverb": 0.28, "delay": 0.18}}


def sanitize_plan(raw: dict, prompt: str) -> tuple[dict, list[str]]:
    """Validate the brain's plan. Returns (plan, list of fixes applied)."""
    fixes = []
    if not isinstance(raw, dict):
        return fallback_plan(prompt), ["brain output was not an object; used fallback plan"]
    fb = fallback_plan(prompt)
    key, tonic, mode = parse_key(raw.get("key", fb["key"]))
    bpm = int(round(clamp(raw.get("bpm"), 70, 175, fb["bpm"])))
    fb_chords = diatonic_fallback_chords(tonic, mode)

    secs_in = raw.get("sections") if isinstance(raw.get("sections"), list) else []
    sections = []
    for s in secs_in[:10]:
        if not isinstance(s, dict):
            continue
        bars = int(round(clamp(s.get("bars"), 1, 32, 8)))
        chords = [c for c in (parse_chord(c) for c in (s.get("chords") or [])) if c]
        if not chords:
            chords = fb_chords
            fixes.append(f"section {s.get('name', '?')}: no valid chords, used diatonic fallback")
        arp_in = s.get("arp") if isinstance(s.get("arp"), dict) else {}
        pat = str(arp_in.get("pattern", "up")).lower()
        bass_in = s.get("bass") if isinstance(s.get("bass"), dict) else {}
        bpat = str(bass_in.get("pattern", "offbeat8")).lower()
        d_in = s.get("drums") if isinstance(s.get("drums"), dict) else {}
        drums = {}
        for k, allowed in DRUM_PATTERNS.items():
            v = str(d_in.get(k, "off")).lower().replace(" ", "")
            v = {"16": "16ths", "8": "8ths", "sixteenths": "16ths", "eighths": "8ths", "on": "backbeat" if k in ("clap", "snare") else "four"}.get(v, v)
            drums[k] = v if v in allowed else "off"
        pad_in = s.get("pad") if isinstance(s.get("pad"), dict) else {}
        sections.append({
            "name": str(s.get("name", f"section{len(sections) + 1}"))[:20],
            "bars": bars,
            "chords": chords[:8],
            "arp": {
                "enabled": bool(arp_in.get("enabled", False)),
                "pattern": pat if pat in ARP_PATTERNS else "up",
                "rate": 16 if int(clamp(arp_in.get("rate"), 8, 16, 16)) >= 12 else 8,
                "octaves": int(round(clamp(arp_in.get("octaves"), 1, 3, 2))),
                "gate": round(clamp(arp_in.get("gate"), 0.2, 1.0, 0.6), 2),
            },
            "bass": {
                "enabled": bool(bass_in.get("enabled", False)),
                "pattern": bpat if bpat in BASS_PATTERNS and bpat != "off" else "offbeat8",
                "octave": int(round(clamp(bass_in.get("octave"), 2, 3, 2))),
            },
            "drums": drums,
            "pad": {"enabled": bool(pad_in.get("enabled", True)), "level": round(clamp(pad_in.get("level"), 0.0, 1.0, 0.75), 2)},
        })
    if not sections:
        return fallback_plan(prompt), ["brain returned no sections; used fallback plan"]

    # keep total length between ~60 and ~120 s
    def total_seconds(secs, tempo):
        return sum(s["bars"] for s in secs) * 4 * 60.0 / tempo

    guard = 0
    while total_seconds(sections, bpm) > 122 and guard < 40:
        longest = max(sections, key=lambda s: s["bars"])
        if longest["bars"] <= 2:
            break
        longest["bars"] -= 1
        guard += 1
    if guard:
        fixes.append("shortened sections to fit under 120 s")
    while total_seconds(sections, bpm) < 60 and guard < 80:
        target = max(sections, key=lambda s: s["bars"])
        target["bars"] += 2
        guard += 1
    if total_seconds(sections, bpm) < 60:
        fixes.append("song still short")

    sounds_in = raw.get("sounds") if isinstance(raw.get("sounds"), list) else []
    sounds = []
    for role in ROLES:
        found = next((x for x in sounds_in if isinstance(x, dict) and str(x.get("role", "")).lower() == role), None)
        if found and str(found.get("want", "")).strip():
            want = str(found["want"]).strip()[:200]
            sounds.append({"role": role, "want": want, "morph": bool(found.get("morph", False)) or ("between" in want.lower())})
        else:
            d = next(x for x in fb["sounds"] if x["role"] == role)
            sounds.append(dict(d))
            fixes.append(f"no sound request for {role}; used default description")

    fx_in = raw.get("fx") if isinstance(raw.get("fx"), dict) else {}
    bank = str(raw.get("drum_bank", "clean")).lower()
    plan = {
        "title": str(raw.get("title", "Untitled"))[:60],
        "key": key,
        "bpm": bpm,
        "sections": sections,
        "sounds": sounds,
        "drum_bank": bank if bank in ("clean", "stems") else "clean",
        "fx": {"reverb": round(clamp(fx_in.get("reverb"), 0.0, 0.6, 0.28), 2),
               "delay": round(clamp(fx_in.get("delay"), 0.0, 0.45, 0.18), 2)},
        "duration_s": round(total_seconds(sections, bpm), 1),
    }
    return plan, fixes


SYSTEM_PROMPT = """You are the arranger brain of Grain Crate, a granular sample instrument.
Write a complete short song (60 to 120 seconds) from the user's description.
Return ONLY JSON with this schema:
{
 "title": "short title",
 "key": "A minor",
 "bpm": 136,
 "drum_bank": "clean" | "stems",
 "sections": [
  {"name": "intro|build|drop|break|verse|chorus|outro",
   "bars": 4-16,
   "chords": [{"name": "Am", "notes": [57,60,64]}, ...],   // one chord per bar, cycles through the section; MIDI 45..76, 3-4 notes
   "pad": {"enabled": true, "level": 0.0-1.0},
   "arp": {"enabled": true|false, "pattern": "up|down|updown|chord|random", "rate": 8|16, "octaves": 1-3, "gate": 0.3-0.9},
   "bass": {"enabled": true|false, "pattern": "offbeat8|eighths|16ths|root|gallop", "octave": 1-3},
   "drums": {"kick": "off|four|half|dnb", "clap": "off|backbeat", "snare": "off|backbeat|roll",
             "hat_closed": "off|8ths|16ths", "hat_open": "off|offbeat|8ths"}}
 ],
 "sounds": [
  {"role": "pad",  "want": "description in words, e.g. 'dark warm pad between cello and vocal'", "morph": true},
  {"role": "arp",  "want": "e.g. 'bright pluck'", "morph": false},
  {"role": "bass", "want": "e.g. 'dark deep bass'", "morph": false}
 ],
 "fx": {"reverb": 0.0-0.6, "delay": 0.0-0.45}
}
Rules: chord notes must belong to the key. Use contrast between sections (e.g. no drums in intro/break, full drums and bass in drop/chorus).
Available sound palette (counts of tagged map sounds): {palette}
For sounds you may ask for a morph with "between X and Y" (e.g. "warm pad between cello and vocal"); set morph true when you want a hybrid sound."""


def palette_summary() -> str:
    try:
        cat = json.loads(CATALOG.read_text())
    except Exception:
        return "vocals, bass, instrumental, cello, synth one-shots"
    from collections import Counter
    c = Counter(x["tag"].split(",")[0] for x in cat)
    return ", ".join(f"{k} ({v})" for k, v in c.most_common(14))


def call_brain(prompt: str) -> tuple[dict | None, dict]:
    api_key = os.environ.get("SYNTHETIC_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("KEY_MISSING")
    payload = {
        "model": SYNTHETIC_MODEL,
        "temperature": 0.7,
        "max_tokens": 6000,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT.replace("{palette}", palette_summary())},
            {"role": "user", "content": f"Song request: {prompt}"},
        ],
    }
    req = urllib.request.Request(
        f"{SYNTHETIC_BASE}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}", "User-Agent": "GrainCrate/1.1"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=150) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    choice = body["choices"][0]
    text = (choice["message"].get("content") or "").strip()
    meta = {"elapsed_s": round(time.time() - t0, 2), "finish_reason": choice.get("finish_reason"), "model": SYNTHETIC_MODEL}
    i0, i1 = text.find("{"), text.rfind("}")
    if i0 == -1 or i1 <= i0:
        return None, meta
    try:
        return json.loads(text[i0:i1 + 1]), meta
    except json.JSONDecodeError:
        return None, meta


def design_sounds(plan: dict, job: str) -> dict:
    """Ask the latent tool to pick/morph sounds for the plan's roles."""
    if not CATALOG.exists() or not DAC_PY.exists():
        return {"sounds": [], "summary": ["latent sound tool unavailable; using map samples directly"], "available": False}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"job": job, "sounds": plan["sounds"]}, f)
        req_path = f.name
    try:
        r = subprocess.run([str(DAC_PY), str(LATENT_TOOL), req_path], capture_output=True, text=True, timeout=600)
    finally:
        os.unlink(req_path)
    if r.returncode != 0:
        return {"sounds": [], "summary": ["latent sound tool failed; using map samples directly"], "available": False}
    line = [l for l in r.stdout.splitlines() if l.startswith("{")]
    out = json.loads(line[-1]) if line else {"sounds": [], "summary": []}
    out["available"] = True
    return out


def make_plan(prompt: str, job: str) -> dict:
    fixes: list[str] = []
    meta: dict = {}
    raw = None
    try:
        raw, meta = call_brain(prompt)
        if raw is None:
            fixes.append("brain reply was not valid JSON; used fallback plan")
    except RuntimeError as e:
        if str(e) != "KEY_MISSING":
            raise
        fixes.append("no brain key configured; used fallback plan")
    except Exception as e:
        fixes.append(f"brain call failed ({type(e).__name__}); used fallback plan")
    if raw is None:
        plan = fallback_plan(prompt)
        plan["duration_s"] = round(sum(s["bars"] for s in plan["sections"]) * 4 * 60.0 / plan["bpm"], 1)
    else:
        plan, f2 = sanitize_plan(raw, prompt)
        fixes += f2
    sounds = design_sounds(plan, job)
    plan["ai_sounds"] = sounds.get("sounds", [])
    plan["sound_summary"] = sounds.get("summary", [])
    plan["fixes"] = fixes
    plan["brain"] = meta
    plan["prompt"] = prompt
    return plan


if __name__ == "__main__":
    prompt = " ".join(sys.argv[1:]) or "dark trance build and drop"
    print(json.dumps(make_plan(prompt, "cli"), indent=1))
