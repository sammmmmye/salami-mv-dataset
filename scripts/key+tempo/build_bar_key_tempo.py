#!/usr/bin/env python3
"""
Bar-level key & tempo-class labeling for the SALAMI audio corpus.

Pipeline (task 1 -> task 2 -> task 3):
  1. Beat tracking (librosa.beat.beat_track) + downbeat/meter inference
     -> bar boundaries (k beats per bar, k in {2..6} chosen by accent score).
     Note: madmom was unavailable on this machine (needs MSVC build tools);
     librosa's beat tracker is used instead (equivalent public algorithm).
  2. For every bar: key via the Krumhansl-Schmuckler key-finding algorithm
     (the classic public method used by essentia's KeyExtractor) applied to a
     CONTEXT WINDOW centered on the bar (default: +-4 bars, i.e. a 9-bar
     window) so that the key estimate is stable across bars; tempo class by
     binning the bar's BPM into the 7-class scheme: 1=40-60, 2=60-76,
     3=76-90, 4=90-110, 5=110-130, 6=130-160, 7=160-200.
  3. Every bar becomes a row in the output spreadsheet.

Output:  D:\\DPhil\\3rd Year\\project 3\\key+tempo.xlsx
"""
import csv
import os
import sys
import time
from collections import Counter

import librosa
import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = r"D:\DPhil\3rd Year\project 3"
AUDIO_DIR = os.path.join(PROJECT_ROOT, "data", "audio")
LOG_CSV = os.path.join(AUDIO_DIR, "salami_download_log.csv")
OUT_XLSX = os.path.join(PROJECT_ROOT, "key+tempo.xlsx")

# key context window: number of bars on each side of the target bar
KEY_CONTEXT_BARS = 4

SR = 22050

# Krumhansl-Kessler key profiles (12 pitch classes: C C# D D# E F F# G G# A A# B)
KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# tempo class boundaries: (lo, hi] -> class id
TEMPO_CLASSES = [(40, 60), (60, 76), (76, 90), (90, 110), (110, 130), (130, 160), (160, 200)]


def tempo_class_of(bpm: float) -> int:
    if bpm is None or not np.isfinite(bpm):
        return -1
    for i, (lo, hi) in enumerate(TEMPO_CLASSES, start=1):
        if lo <= bpm < hi:
            return i
    return -1  # out of range


def detect_key(chroma_mean: np.ndarray) -> tuple[str, str, float]:
    """Krumhansl-Schmuckler: correlate the chroma vector against all 24 keys."""
    x = chroma_mean
    x = x - x.mean()
    if np.linalg.norm(x) < 1e-9:
        return "Unknown", "", 0.0
    best_corr = -np.inf
    best_name = "Unknown"
    for tonic in range(12):
        for mode, profile in (("major", KK_MAJOR), ("minor", KK_MINOR)):
            p = np.roll(profile, tonic)
            p = p - p.mean()
            corr = float(np.dot(x, p) / (np.linalg.norm(x) * np.linalg.norm(p) + 1e-12))
            if corr > best_corr:
                best_corr = corr
                suffix = "" if mode == "major" else "m"
                best_name = NOTE_NAMES[tonic] + suffix
    mode = "major" if not best_name.endswith("m") else "minor"
    return best_name, mode, best_corr


def bar_boundaries(beat_times: np.ndarray, onset_env: np.ndarray,
                   beat_frames: np.ndarray, sr: int) -> tuple[list[tuple[int, int]], int]:
    """Group beats into bars.

    Meter k (beats per bar) is inferred by maximizing the mean accent strength
    at candidate downbeat positions (k in {2,3,4,5,6}). Returns a list of
    (start_frame, end_frame) bar boundaries and the chosen k.
    """
    if len(beat_times) < 4:
        return [], 4
    best_k, best_score = 4, -np.inf
    for k in (2, 3, 4, 5, 6):
        idx = beat_frames[::k]
        idx = np.clip(idx, 0, len(onset_env) - 1)
        score = float(np.mean(onset_env[idx])) if len(idx) else 0.0
        if score > best_score:
            best_k, best_score = k, score

    # bar i spans beats [i*k, (i+1)*k)
    boundaries = []
    n_beats = len(beat_frames)
    for i in range(0, n_beats - best_k + 1, best_k):
        start = int(beat_frames[i])
        end = int(beat_frames[i + best_k]) if i + best_k < n_beats else int(beat_frames[-1])
        boundaries.append((start, end))
    return boundaries, best_k


def process_track(path: str) -> tuple[list[dict], str]:
    """Return (rows, error-or-empty)."""
    try:
        y, sr = librosa.load(path, sr=SR, mono=True)
    except Exception as e:  # noqa: BLE001
        return [], f"load error: {type(e).__name__}: {e}"

    if len(y) < SR:  # < 1s
        return [], "too short"

    # -- beats + global tempo
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    if isinstance(tempo, np.ndarray):
        tempo = float(tempo[0]) if tempo.size else 0.0
    tempo = float(tempo)
    beat_frames = np.asarray(beat_frames, dtype=int)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)

    # -- onset strength for meter inference
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)

    # -- bars
    boundaries, k = bar_boundaries(beat_times, onset_env, beat_frames, sr)
    if not boundaries:
        return [], "no bars detected"

    # -- full-track chroma (compute once, slice per bar)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)

    rows = []
    for bar_idx, (f0, f1) in enumerate(boundaries, start=1):
        # key: mean chroma over a CONTEXT WINDOW centered on the bar
        # (bars [bar_idx-KC, bar_idx+KC] clipped to the track) so the key
        # estimate is stable across adjacent bars.
        lo = max(0, bar_idx - 1 - KEY_CONTEXT_BARS)
        hi = min(len(boundaries), bar_idx - 1 + KEY_CONTEXT_BARS + 1)
        win_f0 = boundaries[lo][0]
        win_f1 = boundaries[hi - 1][1]
        seg = chroma[:, win_f0:max(win_f1, win_f0 + 1)]
        chroma_mean = seg.mean(axis=1)
        key_name, key_mode, key_corr = detect_key(chroma_mean)

        # tempo class: median inter-beat interval inside the bar
        bpm = tempo
        beats_in_bar = beat_times[(beat_times >= librosa.frames_to_time(f0, sr=sr)) &
                                  (beat_times < librosa.frames_to_time(f1, sr=sr))]
        if len(beats_in_bar) >= 2:
            ibi = np.median(np.diff(beats_in_bar))
            if ibi > 0:
                bpm = 60.0 / ibi
        tclass = tempo_class_of(bpm)

        rows.append({
            "bar": bar_idx,
            "key": key_name,
            "key_mode": key_mode,
            "key_corr": round(key_corr, 4),
            "tempo_class": tclass,
            "bpm": round(bpm, 1),
            "start_sec": round(float(librosa.frames_to_time(f0, sr=sr)), 2),
            "end_sec": round(float(librosa.frames_to_time(f1, sr=sr)), 2),
        })
    return rows, ""


def main() -> None:
    # title/artist + saved file name from the download log
    tracks = []
    with open(LOG_CSV, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if row["status"] == "downloaded":
                tracks.append((row["salami_id"], row["title"], row["artist"], row["saved_as"]))

    print(f"[info] {len(tracks)} tracks to process", flush=True)

    out_rows = []
    errors = []
    t0 = time.time()
    for n, (sid, title, artist, fname) in enumerate(tracks, start=1):
        path = os.path.join(AUDIO_DIR, fname)
        if not os.path.exists(path):
            errors.append((sid, title, "file missing"))
            continue
        rows, err = process_track(path)
        if err:
            errors.append((sid, title, err))
        for r in rows:
            out_rows.append([sid, title, artist, r["bar"], r["key"], r["key_mode"],
                             r["tempo_class"], r["bpm"], r["start_sec"], r["end_sec"]])
        if n % 25 == 0 or n == len(tracks):
            print(f"[{n}/{len(tracks)}] bars so far: {len(out_rows)} "
                  f"({round(time.time()-t0, 0)}s)", flush=True)

    # ---- write Excel ----
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Bar Key & Tempo"
    header = ["salami_id", "title", "artist", "bar", "key", "key_mode",
              "tempo_class", "bpm", "start_sec", "end_sec"]
    ws.append(header)
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill(start_color="D9D9D9", end_color="D9D9D9", fill_type="solid")

    for r in out_rows:
        ws.append(r)

    for idx, w in enumerate([10, 32, 24, 6, 8, 8, 12, 8, 10, 10], start=1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(idx)].width = w

    # Summary sheet
    ws2 = wb.create_sheet("Summary")
    ws2.append(["Tracks processed", len(tracks)])
    ws2.append(["Total bars", len(out_rows)])
    ws2.append(["Errors", len(errors)])
    ws2.append([""])
    keys = Counter(r[4] for r in out_rows)
    ws2.append(["Key distribution (top 15):"])
    for k_, c_ in keys.most_common(15):
        ws2.append([f"  {k_}", c_])
    ws2.append([""])
    tcls = Counter(r[6] for r in out_rows)
    ws2.append(["Tempo class distribution:"])
    for tc, c_ in sorted(tcls.items()):
        ws2.append([f"  class {tc}", c_])
    for cell in ws2["A"]:
        cell.font = Font(bold=True)

    wb.save(OUT_XLSX)
    print(f"[done] rows={len(out_rows)} errors={len(errors)}")
    print(f"[done] saved: {OUT_XLSX}")
    if errors:
        print("[errors] first 10:")
        for e in errors[:10]:
            print("   ", e)


if __name__ == "__main__":
    main()
