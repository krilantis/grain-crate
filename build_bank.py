#!/usr/bin/env python3
"""
Grain Crate - build your own sound bank.

Takes a folder of your own audio and builds everything the instrument needs:
  1. the 2D map: sustained, pitched windows are picked, analysed and placed on
     the grid (web/data/manifest.json + web/data/samples/*.mp3)
  2. DAC latents and a short text tag per sound (latents/map_latents.npz,
     latents/catalog.json), used by the AI sound tool in Make song

Usage:
  .venv/bin/python build_bank.py /path/to/your/audio [options]
  .venv/bin/python build_bank.py --from-drive remote:MyAudio [options]
  .venv/bin/python build_bank.py --from-drive "https://drive.google.com/drive/folders/<id>" --drive-remote gdrive

Options:
  --from-drive SRC   Copy audio from a Google Drive folder into a local cache
                     (.cache/drive/<name>) with rclone, then build from that copy.
                     SRC is an rclone remote path (remote:folder/sub) or a Google
                     Drive folder link. A link needs a configured Drive remote:
                     pass --drive-remote NAME, or set GRAIN_CRATE_DRIVE_REMOTE,
                     or have exactly one Drive remote in rclone.
                     Needs rclone installed and configured (rclone config).
  --drive-remote N   Name of the configured rclone Google Drive remote to use with a folder link.
  --stems            Treat the folder as STEMS/<genre>/<song>/<stem>.(flac|wav|mp3).
  --oneshots DIR     Also add one-shots from DIR/<category>/*.wav.
  --max-windows N    Windows per file (default 4).
  --min-samples N    Fail if fewer than N windows survive (default 8).
  --skip-latents     Only build the map (no DAC needed).
  --workers N        Parallel workers.

Manual Drive route, if you prefer to copy first:
  rclone copy remote:MyAudio ./my-audio
  .venv/bin/python build_bank.py ./my-audio
or mount Drive and point the builder at the mounted folder:
  rclone mount remote:MyAudio ./mnt-drive --daemon

The DAC step runs with .venv-dac/bin/python if that venv exists, otherwise with
the current interpreter (which then needs descript-audio-codec installed).
Set GRAIN_CRATE_DAC_PYTHON to use a DAC interpreter elsewhere.
Your input audio is only read, never modified.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
CACHE = BASE / ".cache" / "drive"
AUDIO_EXTS = (".flac", ".wav", ".mp3", ".ogg", ".m4a", ".aiff", ".aif", ".opus")

RCLONE_HELP = """
rclone is {problem}. Grain Crate uses rclone to read Google Drive folders and does not ship any Google API code or tokens.
Set it up once:
  1. Install rclone: https://rclone.org/install/  (Linux: sudo apt install rclone, or curl https://rclone.org/install.sh | sudo bash)
  2. Run: rclone config
     n) new remote, name it e.g. "gdrive", storage type "drive", accept the defaults, and sign in to Google in the browser.
  3. Check: rclone lsd gdrive:
Then retry, e.g.:
  .venv/bin/python build_bank.py --from-drive gdrive:MyAudio
  .venv/bin/python build_bank.py --from-drive "https://drive.google.com/drive/folders/<id>" --drive-remote gdrive
Or copy the folder yourself and build from the local copy:
  rclone copy gdrive:MyAudio ./my-audio && .venv/bin/python build_bank.py ./my-audio
"""


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=str(BASE))
    if r.returncode != 0:
        sys.exit(r.returncode)


def drive_folder_id(link: str) -> str | None:
    m = re.search(r"/folders/([A-Za-z0-9_-]+)", link)
    if m:
        return m.group(1)
    m = re.search(r"[?&]id=([A-Za-z0-9_-]+)", link)
    return m.group(1) if m else None


def rclone_remotes() -> dict[str, str]:
    r = subprocess.run(["rclone", "listremotes", "--long"], capture_output=True, text=True)
    remotes = {}
    for line in r.stdout.splitlines():
        parts = line.split()
        if parts:
            remotes[parts[0].rstrip(":")] = parts[1] if len(parts) > 1 else ""
    return remotes


def fetch_from_drive(src: str, drive_remote: str | None) -> Path:
    if shutil.which("rclone") is None:
        sys.exit(RCLONE_HELP.format(problem="not installed"))

    remotes = rclone_remotes()
    if src.startswith("http://") or src.startswith("https://"):
        fid = drive_folder_id(src)
        if not fid:
            sys.exit(f"Could not find a folder id in the link: {src}")
        name = drive_remote or os.environ.get("GRAIN_CRATE_DRIVE_REMOTE")
        if not name:
            drives = [n for n, t in remotes.items() if t == "drive"]
            if len(drives) == 1:
                name = drives[0]
            else:
                sys.exit("A Drive folder link needs the name of your configured rclone Drive remote. "
                         "Pass --drive-remote NAME (configured Drive remotes found: "
                         + (", ".join(drives) if drives else "none") + ")." + RCLONE_HELP.format(problem="not configured for Google Drive"))
        if name not in remotes:
            sys.exit(f"rclone remote '{name}' is not configured." + RCLONE_HELP.format(problem="not configured for this remote"))
        remote_src = f"{name},root_folder_id={fid}:"
        cache_name = f"{name}-{fid}"
    else:
        remote_src = src
        if ":" in src and not src.startswith(("/", ".", "~")):
            rname = src.split(":", 1)[0]
            if rname not in remotes and len(rname) > 1:
                sys.exit(f"rclone remote '{rname}' is not configured." + RCLONE_HELP.format(problem="not configured for this remote"))
        elif not Path(src).expanduser().exists():
            sys.exit(f"Not a folder and not an rclone remote path: {src}")
        cache_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", src).strip("_")[-60:] or hashlib.sha1(src.encode()).hexdigest()[:10]

    dest = CACHE / cache_name
    dest.mkdir(parents=True, exist_ok=True)
    includes = []
    for ext in AUDIO_EXTS:
        includes += ["--include", f"*{ext}", "--include", f"*{ext.upper()}"]
    cmd = ["rclone", "copy", remote_src, str(dest), "--create-empty-src-dirs"] + includes
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        msg = (r.stderr or r.stdout).strip()
        hint = ""
        if re.search(r"config|token|oauth|didn't find section|not found|unauthorized|empty token", msg, re.I):
            hint = RCLONE_HELP.format(problem="not configured correctly")
        sys.exit(f"rclone copy failed:\n{msg}{hint}")
    n = sum(1 for f in dest.rglob("*") if f.is_file() and f.suffix.lower() in AUDIO_EXTS)
    if n == 0:
        sys.exit(f"No audio files found in {src} (looked for {', '.join(AUDIO_EXTS)}).")
    print(f"Copied {n} audio files from {src} to {dest}")
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build a Grain Crate sound bank from a folder of your own audio (local, or a Google Drive folder via rclone).",
        epilog="Drive examples:\n"
               "  build_bank.py --from-drive gdrive:MyAudio\n"
               "  build_bank.py --from-drive 'https://drive.google.com/drive/folders/<id>' --drive-remote gdrive\n"
               "Manual: rclone copy gdrive:MyAudio ./my-audio && build_bank.py ./my-audio\n"
               "        rclone mount gdrive:MyAudio ./mnt-drive --daemon && build_bank.py ./mnt-drive",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("audio_dir", nargs="?", help="Local folder of audio")
    ap.add_argument("--from-drive", default=None, metavar="SRC",
                    help="Google Drive folder link or rclone remote:path; copied with rclone into .cache/drive/ first")
    ap.add_argument("--drive-remote", default=None, metavar="NAME",
                    help="Configured rclone Google Drive remote to use with a Drive folder link")
    ap.add_argument("--stems", action="store_true")
    ap.add_argument("--oneshots", default=None)
    ap.add_argument("--max-windows", type=int, default=4)
    ap.add_argument("--min-samples", type=int, default=8)
    ap.add_argument("--skip-latents", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    if bool(args.audio_dir) == bool(args.from_drive):
        ap.error("give either a local audio folder or --from-drive SRC")

    if args.from_drive:
        audio = fetch_from_drive(args.from_drive, args.drive_remote)
    else:
        audio = Path(args.audio_dir).expanduser().resolve()
        if not audio.is_dir():
            sys.exit(f"Not a folder: {audio}")

    cmd = [sys.executable, str(BASE / "analyze.py"), "--out-dir", str(BASE / "web" / "data"),
           "--max-windows", str(args.max_windows), "--min-samples", str(args.min_samples)]
    if args.stems:
        cmd += ["--stems-dir", str(audio), "--max-songs-per-genre", "10000"]
    else:
        cmd += ["--audio-dir", str(audio), "--stems-dir", str(BASE / "input" / "__none__")]
    cmd += ["--oneshots-dir", str(Path(args.oneshots).expanduser().resolve()) if args.oneshots
            else str(BASE / "input" / "__none__")]
    if args.workers:
        cmd += ["--workers", str(args.workers)]
    run(cmd)

    if not args.skip_latents:
        dac_py = Path(os.environ.get("GRAIN_CRATE_DAC_PYTHON", str(BASE / ".venv-dac" / "bin" / "python")))
        run([str(dac_py) if dac_py.exists() else sys.executable, str(BASE / "encode_latents.py")])

    print("Sound bank ready. Restart the server if it is running, then reload the page.")


if __name__ == "__main__":
    main()
