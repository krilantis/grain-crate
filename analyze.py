#!/usr/bin/env python3
"""
Grain Crate — Offline Audio Analysis Pipeline (Listen + Map)
Clean-room implementation: scans stems and one-shots, filters out percussive/noisy/
unpitched audio, detects stable pitched segments with pYIN, embeds timbral features
with UMAP, and snaps samples onto a 2D grid.
"""

import argparse
import concurrent.futures
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler
import multiprocessing

SR = 22050
HOP = 256
FRAME_LEN = 2048
MIN_F0 = librosa.note_to_hz("C2")   # ~65.4 Hz
MAX_F0 = librosa.note_to_hz("C6")   # ~1046.5 Hz


def fade_and_normalize(y: np.ndarray, sr: int = SR) -> np.ndarray:
    y = y.astype(np.float32, copy=True)
    y -= np.mean(y)
    peak = float(np.max(np.abs(y)))
    if peak > 1e-6:
        y = y * (0.90 / peak)
    fade_n = min(int(0.012 * sr), len(y) // 6)
    if fade_n > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
        y[:fade_n] *= ramp
        y[-fade_n:] *= ramp[::-1]
    return y


def extract_features(y: np.ndarray, f0_hz: float, sr: int = SR) -> tuple[list[float], float]:
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, hop_length=HOP)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=HOP)[0]
    bw = librosa.feature.spectral_bandwidth(y=y, sr=sr, hop_length=HOP)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, hop_length=HOP)[0]
    flat = librosa.feature.spectral_flatness(y=y, hop_length=HOP)[0]
    zcr = librosa.feature.zero_crossing_rate(y=y, hop_length=HOP)[0]
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=HOP, tuning=0.0)
    chroma_mean = np.mean(chroma, axis=1)
    midi_round = int(round(librosa.hz_to_midi(f0_hz)))
    chroma_rel = np.roll(chroma_mean, -(midi_round % 12))
    c_norm = float(np.linalg.norm(chroma_rel))
    if c_norm > 1e-6:
        chroma_rel = chroma_rel / c_norm

    feat = []
    feat.extend(np.mean(mfcc, axis=1).tolist())
    feat.extend(np.std(mfcc, axis=1).tolist())
    for arr in (centroid / 5000.0, bw / 5000.0, rolloff / 8000.0, flat, zcr):
        feat.append(float(np.mean(arr)))
        feat.append(float(np.std(arr)))
    feat.extend((chroma_rel * 0.6).tolist())
    feat.append(float(math.log2(max(f0_hz, 30.0) / 261.6256) * 0.35))
    return feat, float(np.mean(centroid))


def analyze_segment(
    y: np.ndarray,
    is_oneshot: bool,
    sr: int = SR,
) -> tuple[str | None, dict | None, np.ndarray | None]:
    """
    Run the Listen filter on a single audio window.
    Returns (drop_reason, info_dict, cut_audio).
    """
    dur = len(y) / sr
    if dur < 0.30:
        return "too_short", None, None

    rms = float(np.sqrt(np.mean(y * y)))
    if rms < 0.015:
        return "silent", None, None

    flat_frames = librosa.feature.spectral_flatness(y=y, hop_length=HOP)[0]
    med_flat = float(np.median(flat_frames))
    if med_flat > 0.085:
        return "noisy_flatness", None, None

    # Harmonic-percussive separation to reject drums / percussive transients
    y_harm, y_perc = librosa.effects.hpss(y, margin=1.5)
    e_tot = float(np.sum(y * y)) + 1e-12
    harm_ratio = float(np.sum(y_harm * y_harm)) / e_tot
    if harm_ratio < 0.60:
        return "percussive_hpss", None, None

    # Onset density check (reject busy rhythmic/percussive or dense full-mix passages)
    onsets = librosa.onset.onset_detect(y=y, sr=sr, hop_length=HOP, units="time", delta=0.12)
    onset_rate = len(onsets) / max(dur, 0.25)
    if onset_rate > 6.8:
        return "high_onset_density", None, None

    # pYIN pitch tracking on harmonic signal
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y_harm,
        fmin=MIN_F0,
        fmax=MAX_F0,
        sr=sr,
        frame_length=FRAME_LEN,
        hop_length=HOP,
    )
    if f0 is None or len(f0) < 10:
        return "unpitched", None, None

    # Pick best stable sustained sub-segment
    target_dur = min(1.25, dur) if not is_oneshot else min(1.25, max(0.35, dur * 0.9))
    win_frames = max(12, int(round(target_dur * sr / HOP)))
    if win_frames > len(f0):
        win_frames = len(f0)

    best_score = -1.0
    best_span = None
    best_stats = None

    step = max(2, win_frames // 8)
    for start_f in range(0, max(1, len(f0) - win_frames + 1), step):
        end_f = start_f + win_frames
        sub_f0 = f0[start_f:end_f]
        sub_vp = voiced_probs[start_f:end_f]
        valid = np.isfinite(sub_f0) & (sub_vp >= 0.35)
        v_frac = float(np.mean(valid))
        if v_frac < 0.62:
            continue

        valid_f0 = sub_f0[valid]
        valid_midi = librosa.hz_to_midi(valid_f0)
        q25, q50, q75 = np.percentile(valid_midi, [25, 50, 75])
        iqr = float(q75 - q25)
        std_semi = float(np.std(valid_midi))
        med_vp = float(np.median(sub_vp[valid]))

        if iqr > 0.85 or std_semi > 1.35 or med_vp < 0.45:
            continue

        s0 = int(start_f * HOP)
        s1 = min(len(y), int(end_f * HOP))
        sub_y = y[s0:s1]
        sub_rms = float(np.sqrt(np.mean(sub_y * sub_y)))
        if sub_rms < 0.018:
            continue

        # Score favors high confidence, stability, and harmonic purity
        score = med_vp * 1.5 + v_frac - 0.5 * iqr - 0.25 * std_semi + 0.3 * harm_ratio
        if score > best_score:
            best_score = score
            best_span = (s0, s1)
            best_stats = {
                "f0": float(librosa.midi_to_hz(q50)),
                "midi": float(q50),
                "note": librosa.midi_to_note(int(round(q50)), unicode=False),
                "confidence": round(med_vp, 3),
                "voiced_frac": round(v_frac, 3),
                "pitch_iqr": round(iqr, 3),
                "flatness": round(med_flat, 4),
                "harm_ratio": round(harm_ratio, 3),
                "onset_rate": round(onset_rate, 2),
                "score": round(score, 3),
            }

    if best_span is None or best_stats is None:
        return "unstable_or_unpitched", None, None

    cut = fade_and_normalize(y[best_span[0]:best_span[1]], sr)
    feat, centroid = extract_features(cut, best_stats["f0"], sr)
    best_stats["duration"] = round(len(cut) / sr, 3)
    best_stats["centroid"] = round(centroid, 1)
    best_stats["features"] = feat
    return None, best_stats, cut


def process_stem_file(task: tuple) -> dict:
    """Process one stem file (or one-shot file) in a worker process."""
    path_str, genre, song, stem, is_oneshot, out_tmp_dir, max_windows = task
    result = {
        "file": path_str,
        "candidates": 0,
        "kept": [],
        "drops": Counter(),
    }
    try:
        y, _ = librosa.load(path_str, sr=SR, mono=True)
    except Exception:
        result["candidates"] = 1
        result["drops"]["load_error"] += 1
        return result

    if is_oneshot:
        result["candidates"] = 1
        # Trim leading/trailing silence for one-shots
        y_trim, _ = librosa.effects.trim(y, top_db=35)
        if len(y_trim) > int(0.30 * SR):
            y = y_trim[: int(2.5 * SR)]
        drop, info, cut = analyze_segment(y, is_oneshot=True)
        if drop:
            result["drops"][drop] += 1
        else:
            uid = f"os_{genre}_{Path(path_str).stem}"
            wav_path = os.path.join(out_tmp_dir, f"{uid}.wav")
            sf.write(wav_path, cut, SR, subtype="PCM_16")
            info.update({
                "uid": uid,
                "genre": genre,
                "song": song,
                "stem": stem,
                "source_type": "oneshot",
                "wav_path": wav_path,
            })
            result["kept"].append(info)
        return result

    # Stem file: pick up to max_windows energetic non-overlapping 2.2s windows
    dur = len(y) / SR
    if dur < 4.0:
        windows = [(0, len(y))]
    else:
        win_len = int(2.2 * SR)
        start_lim = int(0.08 * len(y))
        end_lim = int(0.92 * len(y)) - win_len
        if end_lim <= start_lim:
            windows = [(0, min(len(y), win_len))]
        else:
            # Evaluate RMS across candidate offsets every 2.2s
            candidates_rms = []
            for pos in range(start_lim, end_lim, win_len):
                seg = y[pos: pos + win_len]
                r = float(np.sqrt(np.mean(seg * seg)))
                if r >= 0.015:
                    candidates_rms.append((r, pos))
            # Pick diverse high-energy windows spaced across the track
            candidates_rms.sort(key=lambda x: x[0], reverse=True)
            chosen_pos = []
            min_gap = int(8.0 * SR)
            for r, pos in candidates_rms:
                if all(abs(pos - cp) >= min_gap for cp in chosen_pos):
                    chosen_pos.append(pos)
                    if len(chosen_pos) >= max_windows:
                        break
            windows = [(p, p + win_len) for p in sorted(chosen_pos)]
            if not windows:
                result["candidates"] = 1
                result["drops"]["silent"] += 1
                return result

    for idx, (s0, s1) in enumerate(windows):
        result["candidates"] += 1
        drop, info, cut = analyze_segment(y[s0:s1], is_oneshot=False)
        if drop:
            result["drops"][drop] += 1
        else:
            safe_song = "".join(c if c.isalnum() or c in "-_" else "_" for c in song)[:36]
            uid = f"st_{genre}_{safe_song}_{stem}_{idx}"
            wav_path = os.path.join(out_tmp_dir, f"{uid}.wav")
            sf.write(wav_path, cut, SR, subtype="PCM_16")
            info.update({
                "uid": uid,
                "genre": genre,
                "song": song,
                "stem": stem,
                "source_type": "stem",
                "wav_path": wav_path,
            })
            result["kept"].append(info)

    return result


def encode_mp3(args: tuple[str, str]) -> bool:
    wav_path, mp3_path = args
    r = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", wav_path, "-ac", "1", "-ar", "22050", "-b:a", "96k", mp3_path],
        check=False,
    )
    return r.returncode == 0


def color_for_sample(centroid: float, stem: str) -> str:
    # Map spectral centroid (200..4500 Hz) to rich studio palette hue
    norm = max(0.0, min(1.0, (math.log2(max(centroid, 150.0)) - math.log2(180.0)) / (math.log2(4500.0) - math.log2(180.0))))
    # Warm coral/amber for dark/low -> emerald/teal for mid -> cyan/violet for bright
    hue = int(round((22 + norm * 235) % 360))
    sat = 74 if stem != "vocals" else 82
    light = 52 if stem != "bass" else 44
    return f"hsl({hue}, {sat}%, {light}%)"


BASE_DIR = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Grain Crate offline audio analyzer")
    parser.add_argument("--stems-dir", default=str(BASE_DIR / "input" / "STEMS"))
    parser.add_argument("--oneshots-dir", default=str(BASE_DIR / "input" / "oneshots"))
    parser.add_argument("--out-dir", default=str(BASE_DIR / "web" / "data"))
    parser.add_argument("--max-songs-per-genre", type=int, default=26)
    parser.add_argument("--max-windows", type=int, default=3)
    parser.add_argument("--target-max", type=int, default=625)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--audio-dir", default=None,
                        help="Any folder of audio (searched recursively). Files are treated like stems: "
                             "sustained, pitched windows are kept. Use this for your own sound bank.")
    parser.add_argument("--min-samples", type=int, default=30,
                        help="Stop if fewer windows pass the Listen filter (default 30).")
    args = parser.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)

    out_dir = Path(args.out_dir)
    samples_dir = out_dir / "samples"
    tmp_dir = Path("/tmp/grain_crate_wavs")
    samples_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Clear old temp wavs; old samples are only replaced after the new bank passes its checks
    for old in tmp_dir.glob("*.wav"):
        old.unlink()

    tasks = []
    skipped_drums = 0

    # 1. Gather stem files (stratified by genre)
    stems_root = Path(args.stems_dir)
    if stems_root.is_dir():
        for genre_dir in sorted(stems_root.iterdir()):
            if not genre_dir.is_dir():
                continue
            genre = genre_dir.name
            songs = sorted([d for d in genre_dir.iterdir() if d.is_dir()])
            if len(songs) > args.max_songs_per_genre:
                rng.shuffle(songs)
                songs = sorted(songs[: args.max_songs_per_genre])
            for song_dir in songs:
                for f in sorted(song_dir.iterdir()):
                    if not f.is_file() or f.suffix.lower() not in (".flac", ".wav", ".mp3", ".ogg"):
                        continue
                    stem = f.stem.lower()
                    if stem == "drums":
                        skipped_drums += 1
                        continue
                    if stem not in ("other", "vocals", "bass"):
                        continue
                    tasks.append((str(f), genre, song_dir.name, stem, False, str(tmp_dir), args.max_windows))

    # 2. Gather one-shots from /srv/samples-build/out/ac_code (including percussive ones so Listen filters them!)
    os_root = Path(args.oneshots_dir)
    if os_root.is_dir():
        for cat_dir in sorted(os_root.iterdir()):
            if not cat_dir.is_dir():
                continue
            cat = cat_dir.name
            wavs = sorted(cat_dir.glob("*.wav"))
            if len(wavs) > 12:
                wavs = wavs[:12]
            for f in wavs:
                tasks.append((str(f), f"oneshot-{cat}", f.stem, "oneshot", True, str(tmp_dir), 1))

    # 3. Any folder of audio: every audio file, treated like a stem (Listen filter keeps sustained pitched windows)
    if args.audio_dir:
        audio_root = Path(args.audio_dir)
        exts = (".flac", ".wav", ".mp3", ".ogg", ".m4a", ".aiff", ".aif", ".opus")
        for f in sorted(audio_root.rglob("*")):
            if f.is_file() and f.suffix.lower() in exts:
                rel = f.relative_to(audio_root)
                genre = rel.parts[0] if len(rel.parts) > 1 else "audio"
                stem = f.stem.lower() if f.stem.lower() in ("other", "vocals", "bass") else "audio"
                tasks.append((str(f), genre, f.stem, stem, False, str(tmp_dir), args.max_windows))

    print(f"Scanning {len(tasks)} audio files ({skipped_drums} drum stems skipped up front) using {args.workers} workers...", flush=True)

    total_candidates = 0
    drop_counts = Counter()
    kept_all = []

    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        for i, res in enumerate(ex.map(process_stem_file, tasks), 1):
            total_candidates += res["candidates"]
            drop_counts.update(res["drops"])
            kept_all.extend(res["kept"])
            if i % 60 == 0 or i == len(tasks):
                print(f"  [{i}/{len(tasks)}] candidates={total_candidates} kept={len(kept_all)}", flush=True)

    print(f"Listen complete in {time.time() - t0:.1f}s: {len(kept_all)} kept / {total_candidates} candidates", flush=True)
    print(f"Drop breakdown: {dict(drop_counts)}", flush=True)

    if len(kept_all) < max(4, args.min_samples):
        print(f"ERROR: Too few samples kept ({len(kept_all)}). Add more sustained, pitched audio, "
              "raise --max-windows, or lower --min-samples.", file=sys.stderr)
        sys.exit(1)

    # Clear old samples now that the rebuild is going ahead
    for old in samples_dir.glob("*.mp3"):
        old.unlink()

    # Cap to target_max while preserving genre diversity
    if len(kept_all) > args.target_max:
        by_genre = defaultdict(list)
        for item in kept_all:
            by_genre[item["genre"]].append(item)
        for g in by_genre:
            by_genre[g].sort(key=lambda x: x["score"], reverse=True)
        selected = []
        idx_map = {g: 0 for g in by_genre}
        genres_cycle = sorted(by_genre.keys())
        while len(selected) < args.target_max:
            progressed = False
            for g in genres_cycle:
                if idx_map[g] < len(by_genre[g]) and len(selected) < args.target_max:
                    selected.append(by_genre[g][idx_map[g]])
                    idx_map[g] += 1
                    progressed = True
            if not progressed:
                break
        kept = selected
    else:
        kept = kept_all

    n = len(kept)
    # Choose a tight grid (slightly wider than tall for landscape/phone balance)
    grid_cols = int(math.ceil(math.sqrt(n * 1.15)))
    grid_rows = int(math.ceil(n / grid_cols))
    # Shrink cols if rows*cols has excess empty slots
    while (grid_cols - 1) * grid_rows >= n and grid_cols > grid_rows:
        grid_cols -= 1

    print(f"Mapping {n} samples with UMAP onto a {grid_cols}x{grid_rows} grid ({grid_cols*grid_rows} cells)...", flush=True)

    X = np.array([item["features"] for item in kept], dtype=np.float32)
    X_scaled = StandardScaler().fit_transform(X)

    if n >= 12:
        import umap
        reducer = umap.UMAP(
            n_neighbors=min(18, max(5, n // 15)),
            min_dist=0.08,
            metric="cosine",
            random_state=args.seed,
        )
        emb = reducer.fit_transform(X_scaled)
    else:
        # UMAP needs more neighbours than a tiny bank has; use PCA for small banks
        from sklearn.decomposition import PCA
        emb = PCA(n_components=2, random_state=args.seed).fit_transform(X_scaled)

    # Normalize embedding to [0, 1] x [0, 1]
    e_min = emb.min(axis=0)
    e_max = emb.max(axis=0)
    e_span = np.where((e_max - e_min) > 1e-6, e_max - e_min, 1.0)
    emb_norm = (emb - e_min) / e_span

    # Grid cell centers normalized to [0, 1] x [0, 1]
    grid_pts = []
    for gy in range(grid_rows):
        for gx in range(grid_cols):
            grid_pts.append((
                (gx + 0.5) / grid_cols,
                (gy + 0.5) / grid_rows,
                gx,
                gy,
            ))
    G = np.array([[p[0], p[1]] for p in grid_pts], dtype=np.float64)
    # Squared Euclidean distance matrix (N x M)
    diff = emb_norm[:, None, :] - G[None, :, :]
    cost = np.sum(diff * diff, axis=2)
    row_ind, col_ind = linear_sum_assignment(cost)

    # Encode MP3s in parallel
    encode_jobs = []
    manifest_samples = []
    for i, item in enumerate(kept):
        sid = f"s{i:04d}"
        mp3_rel = f"data/samples/{sid}.mp3"
        mp3_abs = str(samples_dir / f"{sid}.mp3")
        encode_jobs.append((item["wav_path"], mp3_abs))
        cell = grid_pts[col_ind[i]]
        manifest_samples.append({
            "id": sid,
            "gx": int(cell[2]),
            "gy": int(cell[3]),
            "f0": round(item["f0"], 2),
            "midi": round(item["midi"], 2),
            "note": item["note"],
            "genre": item["genre"],
            "song": item["song"],
            "stem": item["stem"],
            "source_type": item["source_type"],
            "duration": item["duration"],
            "centroid": item["centroid"],
            "flatness": item["flatness"],
            "confidence": item["confidence"],
            "color": color_for_sample(item["centroid"], item["stem"]),
            "file": mp3_rel,
        })

    print(f"Encoding {len(encode_jobs)} MP3 chunks...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        ok_list = list(ex.map(encode_mp3, encode_jobs))
    if not all(ok_list):
        print(f"WARNING: {ok_list.count(False)} MP3 encodes failed", file=sys.stderr)

    # Clean up temp wavs
    for wav_p, _ in encode_jobs:
        try:
            os.remove(wav_p)
        except OSError:
            pass

    genre_counts = Counter(s["genre"] for s in manifest_samples)
    stem_counts = Counter(s["stem"] for s in manifest_samples)

    manifest = {
        "version": 1,
        "name": "Grain Crate",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "grid_cols": grid_cols,
        "grid_rows": grid_rows,
        "stats": {
            "files_scanned": len(tasks),
            "drum_stems_skipped": skipped_drums,
            "candidates_analyzed": total_candidates,
            "passed_listen": len(kept_all),
            "kept_in_map": len(manifest_samples),
            "dropped_by_listen": total_candidates - len(kept_all),
            "drop_reasons": dict(drop_counts),
            "by_genre": dict(sorted(genre_counts.items())),
            "by_stem": dict(sorted(stem_counts.items())),
        },
        "samples": manifest_samples,
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, separators=(",", ":")))
    total_mp3_mb = sum(p.stat().st_size for p in samples_dir.glob("*.mp3")) / (1024 * 1024)
    print(
        f"DONE in {time.time() - t0:.1f}s! "
        f"Map: {len(manifest_samples)} samples on {grid_cols}x{grid_rows} grid. "
        f"Total MP3 size: {total_mp3_mb:.2f} MB. Manifest: {manifest_path}",
        flush=True,
    )
    print("By genre:", dict(sorted(genre_counts.items())))
    print("By stem:", dict(sorted(stem_counts.items())))


if __name__ == "__main__":
    main()
