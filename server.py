#!/usr/bin/env python3
"""
Grain Crate — Static Web Server + DeepSeek 1214 AI Brain Proxy
Serves /srv/grain-crate/web on 127.0.0.1:8768 and proxies POST /api/brain
to Synthetic (OpenAI-compatible) using SYNTHETIC_API_KEY from environment.
"""

import json
import re
import subprocess
import threading
import uuid
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
MANIFEST_PATH = WEB_DIR / "data" / "manifest.json"

SYNTHETIC_BASE = os.environ.get("SYNTHETIC_BASE_URL", "https://api.synthetic.new/openai/v1").rstrip("/")
SYNTHETIC_MODEL = os.environ.get("SYNTHETIC_MODEL", "hf:deepseek-ai/DeepSeek-V4.1-Flash-1214")
PORT = int(os.environ.get("GRAIN_CRATE_PORT", "8768"))
BIND = os.environ.get("GRAIN_CRATE_BIND", "127.0.0.1")

_MANIFEST_CACHE = {"mtime": 0.0, "summary": None}


def get_map_summary() -> dict:
    """Summarize the 2D sample map into a compact 4x4 spatial zone grid for the LLM."""
    try:
        st = MANIFEST_PATH.stat()
    except OSError:
        return {"zones": [], "total_samples": 0}

    if _MANIFEST_CACHE["summary"] is not None and _MANIFEST_CACHE["mtime"] == st.st_mtime:
        return _MANIFEST_CACHE["summary"]

    m = json.loads(MANIFEST_PATH.read_text())
    cols = max(1, m.get("grid_cols", 1))
    rows = max(1, m.get("grid_rows", 1))
    samples = m.get("samples", [])

    zones_bins = {(zx, zy): [] for zy in range(4) for zx in range(4)}
    for s in samples:
        nx = (s["gx"] + 0.5) / cols
        ny = (s["gy"] + 0.5) / rows
        zx = min(3, max(0, int(nx * 4)))
        zy = min(3, max(0, int(ny * 4)))
        zones_bins[(zx, zy)].append(s)

    zones = []
    for zy in range(4):
        for zx in range(4):
            items = zones_bins[(zx, zy)]
            if not items:
                continue
            genres = Counter(s["genre"] for s in items).most_common(3)
            stems = Counter(s["stem"] for s in items).most_common(3)
            avg_cent = sum(s["centroid"] for s in items) / len(items)
            avg_midi = sum(s["midi"] for s in items) / len(items)
            brightness = "dark" if avg_cent < 900 else ("warm" if avg_cent < 1800 else "bright")
            zones.append({
                "cx": round((zx + 0.5) / 4.0, 2),
                "cy": round((zy + 0.5) / 4.0, 2),
                "count": len(items),
                "brightness": brightness,
                "avg_centroid_hz": round(avg_cent),
                "avg_midi": round(avg_midi, 1),
                "top_genres": [g for g, _ in genres],
                "top_stems": [st for st, _ in stems],
            })

    summary = {
        "total_samples": len(samples),
        "grid_cols": cols,
        "grid_rows": rows,
        "zones": zones,
    }
    _MANIFEST_CACHE["mtime"] = st.st_mtime
    _MANIFEST_CACHE["summary"] = summary
    return summary


def clamp(val, lo, hi, default):
    try:
        v = float(val)
        if v != v:
            return default
        return max(lo, min(hi, v))
    except Exception:
        return default


def sanitize_brain_patch(raw: dict) -> dict:
    """Validate and clamp LLM JSON output so it is always musically and numerically safe."""
    circles_in = raw.get("circles") if isinstance(raw.get("circles"), list) else []
    circles = []
    for idx in range(3):
        c = circles_in[idx] if idx < len(circles_in) and isinstance(circles_in[idx], dict) else {}
        circles.append({
            "id": idx,
            "enabled": bool(c.get("enabled", idx == 0)),
            "x": round(clamp(c.get("x"), 0.06, 0.94, 0.35 + idx * 0.15), 3),
            "y": round(clamp(c.get("y"), 0.06, 0.94, 0.50), 3),
            "radius": round(clamp(c.get("radius"), 0.07, 0.34, 0.16), 3),
        })
    if not any(c["enabled"] for c in circles):
        circles[0]["enabled"] = True

    g_in = raw.get("grain") if isinstance(raw.get("grain"), dict) else {}
    mode = str(g_in.get("mode", "blend")).lower()
    if mode not in ("blend", "swarm", "chop"):
        mode = "blend"
    grain = {
        "mode": mode,
        "size_ms": round(clamp(g_in.get("size_ms"), 25, 340, 140)),
        "density": round(clamp(g_in.get("density"), 5, 55, 22)),
        "jitter": round(clamp(g_in.get("jitter"), 0.0, 1.0, 0.35), 2),
        "spread": round(clamp(g_in.get("spread"), 0.0, 1.0, 0.7), 2),
        "attack_ms": round(clamp(g_in.get("attack_ms"), 8, 1500, 180)),
        "release_ms": round(clamp(g_in.get("release_ms"), 40, 3000, 900)),
    }

    fx_in = raw.get("fx") if isinstance(raw.get("fx"), dict) else {}
    fx = {
        "reverb": round(clamp(fx_in.get("reverb"), 0.0, 0.90, 0.40), 2),
        "delay_mix": round(clamp(fx_in.get("delay_mix"), 0.0, 0.75, 0.25), 2),
        "delay_time": round(clamp(fx_in.get("delay_time"), 0.08, 0.85, 0.36), 2),
        "delay_feedback": round(clamp(fx_in.get("delay_feedback"), 0.0, 0.75, 0.38), 2),
    }

    prog_in = raw.get("progression") if isinstance(raw.get("progression"), dict) else {}
    chords_out = []
    for ch in (prog_in.get("chords") or [])[:8]:
        if not isinstance(ch, dict):
            continue
        notes = []
        for n in (ch.get("notes") or [])[:6]:
            try:
                ni = int(round(float(n)))
                if 36 <= ni <= 84:
                    notes.append(ni)
            except Exception:
                pass
        if notes:
            chords_out.append({
                "name": str(ch.get("name", "Chord"))[:16],
                "notes": sorted(set(notes)),
            })
    if not chords_out:
        chords_out = [
            {"name": "Dm9", "notes": [50, 53, 57, 60, 64]},
            {"name": "Bbmaj7", "notes": [46, 50, 53, 57, 62]},
            {"name": "Gm7", "notes": [43, 50, 53, 55, 62]},
            {"name": "A7sus4", "notes": [45, 50, 52, 55, 64]},
        ]

    progression = {
        "bpm": round(clamp(prog_in.get("bpm"), 50, 150, 82)),
        "beats_per_chord": round(clamp(prog_in.get("beats_per_chord"), 2, 8, 4)),
        "chords": chords_out,
    }

    return {
        "title": str(raw.get("title", "AI Patch"))[:48],
        "explanation": str(raw.get("explanation", "Applied AI-generated granular patch."))[:220],
        "breathe": bool(raw.get("breathe", False)),
        "circles": circles,
        "grain": grain,
        "fx": fx,
        "progression": progression,
    }


def call_brain_llm(prompt: str, mode: str, current_state: dict) -> dict:
    api_key = os.environ.get("SYNTHETIC_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("KEY_MISSING")

    map_summary = get_map_summary()

    sys_prompt = (
        "You are the sound-design AI brain inside Grain Crate, a polyphonic granular synthesizer "
        "with a 2D map of pitched audio samples (coordinates x,y in [0.06, 0.94]). "
        "You choose up to 3 circular sample pools on the 2D map based on the zone summary provided, "
        "plus granular engine settings, reverb/delay FX, and a 4-chord musical progression in MIDI notes (40..76). "
        "Return ONLY valid JSON with this exact schema:\n"
        "{\n"
        '  "title": "short 2-4 word patch name",\n'
        '  "explanation": "1 concise sentence describing the sonic choice",\n'
        '  "breathe": true|false,\n'
        '  "circles": [\n'
        '    {"id": 0, "enabled": true, "x": 0.06..0.94, "y": 0.06..0.94, "radius": 0.08..0.30},\n'
        '    {"id": 1, "enabled": true|false, "x": 0.06..0.94, "y": 0.06..0.94, "radius": 0.08..0.30},\n'
        '    {"id": 2, "enabled": true|false, "x": 0.06..0.94, "y": 0.06..0.94, "radius": 0.08..0.30}\n'
        "  ],\n"
        '  "grain": {"mode": "blend"|"swarm"|"chop", "size_ms": 25..340, "density": 5..55, '
        '"jitter": 0.0..1.0, "spread": 0.0..1.0, "attack_ms": 8..1500, "release_ms": 40..3000},\n'
        '  "fx": {"reverb": 0.0..0.85, "delay_mix": 0.0..0.65, "delay_time": 0.1..0.75, "delay_feedback": 0.0..0.68},\n'
        '  "progression": {"bpm": 55..140, "beats_per_chord": 2|4|8, "chords": [{"name": "Dm9", "notes": [50,53,57,60,64]}, ...]}\n'
        "}\n"
        "Pick circle (x,y) coordinates that land on zones whose brightness, genres, and stems match the request."
    )

    if mode == "evolve":
        user_msg = (
            f"Mode: EVOLVE. Subtly nudge and mutate the current patch into a fresh variation while keeping it musical.\n"
            f"User note: {prompt or 'evolve the texture organically'}\n"
            f"Current state: {json.dumps(current_state, separators=(',', ':'))}\n"
            f"Map zones: {json.dumps(map_summary['zones'], separators=(',', ':'))}"
        )
    elif mode == "surprise":
        user_msg = (
            f"Mode: SURPRISE ME. Invent an unexpected, inspiring, musical granular instrument patch "
            f"combining interesting zones on the map with a compelling 4-chord progression.\n"
            f"Seed hint: {int(time.time()) % 997}\n"
            f"Map zones: {json.dumps(map_summary['zones'], separators=(',', ':'))}"
        )
    else:
        user_msg = (
            f"User prompt: {prompt}\n"
            f"Map zones: {json.dumps(map_summary['zones'], separators=(',', ':'))}"
        )

    payload = {
        "model": SYNTHETIC_MODEL,
        "temperature": 0.85 if mode in ("surprise", "evolve") else 0.65,
        "max_tokens": 2048,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
        ],
    }

    req = urllib.request.Request(
        f"{SYNTHETIC_BASE}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "GrainCrate/1.0",
        },
        method="POST",
    )

    t0 = time.time()
    with urllib.request.urlopen(req, timeout=45) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed = round(time.time() - t0, 2)

    content = body["choices"][0]["message"]["content"]
    text = content.strip()
    fence = chr(96) * 3
    if text.startswith(fence):
        lines = text.splitlines()
        if lines and lines[0].startswith(fence):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith(fence):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    i0 = text.find("{")
    i1 = text.rfind("}")
    if i0 != -1 and i1 != -1 and i1 > i0:
        text = text[i0:i1 + 1]
    parsed = json.loads(text)
    patch = sanitize_brain_patch(parsed)
    patch["_meta"] = {"model": SYNTHETIC_MODEL, "elapsed_s": elapsed}
    return patch


RENDERS_DIR = BASE_DIR / "renders"
VENV_PY = BASE_DIR / ".venv" / "bin" / "python"
JOBS: dict = {}
JOBS_LOCK = threading.Lock()
RENDER_LOCK = threading.Lock()  # one song render at a time on the CPU


def plain_summary(plan: dict, report: dict) -> str:
    """Plain-language description of what the AI arranged and which sounds it chose."""
    def words(tag: str) -> str:
        parts = [x.strip() for x in tag.split(",")]
        kind = parts[0]
        rest = parts[1:]
        if kind.startswith("synth one-shot"):
            desc = kind.replace("synth one-shot", "synth").strip() + " one-shot"
        else:
            genre = rest[0].replace(" genre", "") if rest and rest[0].endswith("genre") else ""
            rest = rest[1:] if genre else rest
            desc = (genre + " " + kind).strip()
        return ", ".join([desc] + rest)

    secs = plan["sections"]
    lines = [
        f"The brain wrote \"{plan['title']}\" in {plan['key']} at {plan['bpm']} BPM: "
        + ", ".join(f"{x['name']} ({x['bars']} bars)" for x in secs) + "."
    ]
    prog = []
    for x in secs:
        names = " - ".join(c["name"] for c in x["chords"][:8])
        if not prog or prog[-1][1] != names:
            prog.append((x["name"], names))
    lines.append("Chords: " + "; ".join(f"{n} {c}" for n, c in prog[:4]) + ".")
    by_role = {a.get("role"): a for a in plan.get("ai_sounds", [])}
    for role in ("pad", "arp", "bass"):
        a = by_role.get(role)
        if not a:
            continue
        want = a.get("want", "")
        srcs = a.get("sources", [])
        if a.get("kind") == "morph" and len(srcs) >= 2:
            pct = 50
            m = re.search(r"at (\d+)% toward", " ".join(plan.get("sound_summary", [])))
            lines.append(
                f"For the {role}, it asked for \"{want}\", so it blended the {words(srcs[0]['tag'])} "
                f"with the {words(srcs[1]['tag'])} halfway in the neural codec's latent space to make a new hybrid sound."
            )
        elif srcs:
            lines.append(f"For the {role}, it asked for \"{want}\" and chose the {words(srcs[0]['tag'])}.")
    if not by_role:
        lines.append("The neural sound tool was unavailable, so the song used sounds from the map directly.")
    if plan.get("fixes"):
        lines.append("The server corrected the brain's plan: " + "; ".join(plan["fixes"]) + ".")
    v = report.get("verification", {})
    if v:
        hits = sum(int(c["chord_tone_hits"].split("/")[0]) for c in v["chords"])
        tot = sum(int(c["chord_tone_hits"].split("/")[1]) for c in v["chords"])
        tempo_txt = "matches" if v.get("tempo_matches") else "does not match"
        lines.append(
            f"Checks on the render: tempo detected at {v['detected_tempo']} BPM, which {tempo_txt} the {v['target_bpm']} BPM plan; "
            f"chord tones were among the strongest pitch classes {hits} of {tot} times; "
            f"the bass played the chord root in {v.get('bass_roots', {}).get('bars_ok', 'n/a')} bars with bass."
        )
    return " ".join(lines)


def run_song_job(job_id: str, prompt: str):
    import arranger

    def update(**kw):
        with JOBS_LOCK:
            JOBS[job_id].update(kw)

    try:
        update(stage="arranging", message="The brain is writing the arrangement...")
        plan = arranger.make_plan(prompt, job_id)
        update(stage="rendering", message="Rendering the song on the server...", title=plan["title"])
        plan_path = RENDERS_DIR / f"{job_id}.plan.json"
        RENDERS_DIR.mkdir(parents=True, exist_ok=True)
        plan_path.write_text(json.dumps(plan, indent=1))
        with RENDER_LOCK:
            r = subprocess.run(
                [str(VENV_PY), str(BASE_DIR / "render_song.py"), str(plan_path), "--name", job_id],
                capture_output=True, text=True, timeout=900, cwd=str(BASE_DIR),
            )
        if r.returncode != 0:
            raise RuntimeError("render_failed")
        report = json.loads((RENDERS_DIR / f"{job_id}.report.json").read_text())
        update(
            stage="done",
            message="Done",
            title=plan["title"],
            key=plan["key"],
            bpm=plan["bpm"],
            duration_s=report["duration_s"],
            summary=plain_summary(plan, report),
            sections=[{"name": s["name"], "bars": s["bars"], "chords": [c["name"] for c in s["chords"]]} for s in plan["sections"]],
            sounds=plan.get("sound_summary", []),
            verification=report["verification"],
            mp3=f"/renders/{job_id}.mp3",
            wav=f"/renders/{job_id}.wav",
        )
        print(f"[song] {job_id} done dur={report['duration_s']}s", flush=True)
    except RuntimeError as e:
        msg = "AI Brain key missing on server." if str(e) == "KEY_MISSING" else "Song render failed."
        update(stage="error", message=msg)
        print(f"[song] {job_id} error {e}", flush=True)
    except Exception as e:
        update(stage="error", message=f"Song failed: {type(e).__name__}")
        print(f"[song] {job_id} error {type(e).__name__}", flush=True)


def safe_render_name(name: str) -> bool:
    return bool(re.fullmatch(r"[a-zA-Z0-9_\-]+\.(mp3|wav|json)", name))


class GrainCrateHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def end_headers(self):
        if self.path.startswith("/data/samples/"):
            self.send_header("Cache-Control", "public, max-age=86400")
        else:
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def send_json(self, code: int, data: dict):
        raw = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path.split("?")[0] == "/data/manifest.json" and not (WEB_DIR / "data" / "manifest.json").is_file():
            # No sound bank built yet: return an empty map (200) so the page shows its empty state without a 404.
            self.send_json(200, {"version": 1, "name": "Grain Crate", "grid_cols": 1, "grid_rows": 1,
                                 "samples": [], "empty": True})
            return
        if self.path == "/api/brain/status":
            configured = bool(os.environ.get("SYNTHETIC_API_KEY", "").strip())
            self.send_json(200, {
                "configured": configured,
                "model": SYNTHETIC_MODEL,
                "provider": "Synthetic",
            })
            return
        if self.path == "/api/map/zones":
            self.send_json(200, get_map_summary())
            return
        if self.path.startswith("/api/song/"):
            job_id = self.path[len("/api/song/"):]
            with JOBS_LOCK:
                job = dict(JOBS.get(job_id, {}))
            if not job:
                self.send_json(404, {"error": "unknown_job"})
                return
            self.send_json(200, job)
            return
        if self.path == "/api/songs":
            items = []
            if RENDERS_DIR.is_dir():
                for rep in sorted(RENDERS_DIR.glob("*.report.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:20]:
                    jid = rep.name[: -len(".report.json")]
                    plan_p = RENDERS_DIR / f"{jid}.plan.json"
                    plan = json.loads(plan_p.read_text()) if plan_p.exists() else {}
                    items.append({"id": jid, "title": plan.get("title", jid), "prompt": plan.get("prompt", ""),
                                  "mp3": f"/renders/{jid}.mp3", "wav": f"/renders/{jid}.wav"})
            self.send_json(200, {"songs": items})
            return
        if self.path.startswith("/renders/"):
            name = self.path[len("/renders/"):].split("?")[0]
            if not safe_render_name(name) or not (RENDERS_DIR / name).is_file():
                self.send_json(404, {"error": "not_found"})
                return
            data = (RENDERS_DIR / name).read_bytes()
            ctype = "audio/mpeg" if name.endswith(".mp3") else ("audio/wav" if name.endswith(".wav") else "application/json")
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Accept-Ranges", "none")
            self.end_headers()
            self.wfile.write(data)
            return
        super().do_GET()

    def do_POST(self):
        if self.path == "/api/song":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(min(length, 65536)).decode("utf-8") or "{}")
            except Exception:
                self.send_json(400, {"error": "invalid_json"})
                return
            prompt = str(body.get("prompt", "")).strip()[:400]
            if not (WEB_DIR / "data" / "manifest.json").is_file():
                self.send_json(409, {"error": "no_bank",
                                     "message": "No sound bank yet. Build one from your own audio: python build_bank.py /path/to/your/audio"})
                return
            if not prompt:
                self.send_json(400, {"error": "empty_prompt", "message": "Describe the song first."})
                return
            # Without a brain key the arranger uses its built-in fallback plan.
            job_id = "song-" + time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
            with JOBS_LOCK:
                JOBS[job_id] = {"id": job_id, "stage": "queued", "message": "Queued", "prompt": prompt}
            threading.Thread(target=run_song_job, args=(job_id, prompt), daemon=True).start()
            self.send_json(202, {"id": job_id, "stage": "queued"})
            return
        if self.path != "/api/brain":
            self.send_json(404, {"error": "not_found"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 65536:
                self.send_json(413, {"error": "payload_too_large"})
                return
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        except Exception:
            self.send_json(400, {"error": "invalid_json"})
            return

        prompt = str(body.get("prompt", "")).strip()[:400]
        mode = str(body.get("mode", "prompt")).strip().lower()
        if mode not in ("prompt", "evolve", "surprise"):
            mode = "prompt"
        if mode == "prompt" and not prompt:
            self.send_json(400, {"error": "empty_prompt", "message": "Enter a sound description first."})
            return
        current_state = body.get("current_state") if isinstance(body.get("current_state"), dict) else {}

        try:
            patch = call_brain_llm(prompt, mode, current_state)
            print(f"[brain] mode={mode} prompt_len={len(prompt)} ok elapsed={patch['_meta']['elapsed_s']}s title={patch['title']!r}", flush=True)
            self.send_json(200, patch)
        except RuntimeError as e:
            if str(e) == "KEY_MISSING":
                self.send_json(503, {
                    "error": "key_missing",
                    "message": "AI Brain key missing on server. Add SYNTHETIC_API_KEY to /etc/grain-crate/brain.env (chmod 600) and restart grain-crate-web.service.",
                })
            else:
                self.send_json(500, {"error": "brain_error", "message": str(e)})
        except urllib.error.HTTPError as e:
            print(f"[brain] upstream HTTP {e.code}", file=sys.stderr, flush=True)
            self.send_json(502, {"error": "upstream_error", "message": f"Upstream model returned HTTP {e.code}."})
        except Exception as e:
            print(f"[brain] error: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            self.send_json(502, {"error": "brain_failed", "message": f"Brain call failed: {type(e).__name__}"})


def main():
    mimetypes.add_type("application/javascript", ".js")
    mimetypes.add_type("audio/mpeg", ".mp3")
    server = ThreadingHTTPServer((BIND, PORT), GrainCrateHandler)
    print(f"Grain Crate server listening on http://{BIND}:{PORT} (web={WEB_DIR})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
