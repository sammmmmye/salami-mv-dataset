#!/usr/bin/env python3
"""
Beat-level chord root / chord quality / TSDT labeling for the SALAMI corpus.

Pipeline:
  1. Beat tracking (librosa.beat.beat_track) -> beat-level segmentation.
     (madmom was unavailable on this machine - needs MSVC build tools;
     librosa's public beat tracker is used instead.)
  2. For every beat: chord root + quality via chroma template matching
     (Fujishima-style, the classic public chord detection approach) on the
     beat's mean chroma vector (chroma_cqt).
  3. TSDT function derived deterministically from root + quality + key,
     where the key comes from the bar-level key+tempo.xlsx spreadsheet
     (mapped to each beat via its timestamp).

Output:  D:\\DPhil\\3rd Year\\project 3\\chord+tsdt.xlsx
"""
import csv
import os
import time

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
KEY_TEMPO_XLSX = os.path.join(PROJECT_ROOT, "key+tempo.xlsx")
OUT_XLSX = os.path.join(PROJECT_ROOT, "chord+tsdt.xlsx")

SR = 22050
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# ---------------------------------------------------------------------------
# Chord templates (12 pitch classes, root = index 0)
# ---------------------------------------------------------------------------
TEMPLATES = {
    "major":    np.array([1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0], dtype=float),
    "minor":    np.array([1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0], dtype=float),
    "dim":      np.array([1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0], dtype=float),
    "aug":      np.array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], dtype=float),
    "maj7":     np.array([1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1], dtype=float),
    "min7":     np.array([1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0], dtype=float),
    "dom7":     np.array([1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0], dtype=float),
    "sus4":     np.array([1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0], dtype=float),
    "sus2":     np.array([1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0], dtype=float),
}

# scale degree -> semitone offset from tonic
MAJOR_SCALE = [0, 2, 4, 5, 7, 9, 11]
MINOR_SCALE = [0, 2, 3, 5, 7, 8, 10]


def detect_chord(chroma_mean: np.ndarray) -> tuple[str, str, float]:
    """Template matching: return (root_name, quality, best_score)."""
    x = chroma_mean
    if np.linalg.norm(x) < 1e-9:
        return "Unknown", "", 0.0
    x = x / (np.linalg.norm(x) + 1e-12)
    best_score = -np.inf
    best_root, best_q = "Unknown", ""
    for q, tmpl in TEMPLATES.items():
        t = tmpl / (np.linalg.norm(tmpl) + 1e-12)
        for root in range(12):
            rotated = np.roll(t, root)
            score = float(np.dot(x, rotated))
            if score > best_score:
                best_score = score
                best_root = NOTE_NAMES[root]
                best_q = q
    return best_root, best_q, best_score


def scale_degree(root_pc: int, tonic_pc: int, mode: str) -> int:
    """Return the scale degree (1..7) of root_pc in the given key, or -1."""
    scale = MAJOR_SCALE if mode == "major" else MINOR_SCALE
    rel = (root_pc - tonic_pc) % 12
    for i, off in enumerate(scale, start=1):
        if rel == off:
            return i
    return -1


def tsdt_of(root_pc: int, quality: str, tonic_pc: int, mode: str) -> str:
    """Derive TSDT function from root + quality + key.

    Tonic: scale degrees 1, 3, 6.  Subdominant: 2, 4.  Dominant: 5, 7.
    Special case (functional ambiguity): a minor chord on degree 3 of a
    major key (e.g. Em in C major) can serve as both Tonic and Dominant.
    """
    deg = scale_degree(root_pc, tonic_pc, mode)
    if deg < 0:
        return "Other"
    if deg in (1, 6):
        return "T"
    if deg == 3:
        if mode == "major" and quality == "minor":
            return "T+D"  # ambiguous: Em in C major
        return "T"
    if deg in (2, 4):
        return "S"
    if deg in (5, 7):
        return "D"
    return "Other"


def parse_key(key_str: str) -> tuple[int, str] | None:
    """Parse 'D' / 'Bm' style key labels into (tonic_pc, mode)."""
    s = (key_str or "").strip()
    if not s:
        return None
    if s.endswith("m") and not s.endswith("maj"):
        note = s[:-1]
        mode = "minor"
    else:
        note = s.replace("maj", "").strip()
        mode = "major"
    if note not in NOTE_NAMES:
        return None
    return NOTE_NAMES.index(note), mode


def load_key_map() -> dict[str, list[tuple[float, float, str]]]:
    """Load bar-level keys from key+tempo.xlsx.

    Returns {salami_id: [(start_sec, end_sec, key_label), ...]}.
    """
    wb = openpyxl.load_workbook(KEY_TEMPO_XLSX, read_only=True)
    ws = wb["Bar Key & Tempo"]
    header = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    idx = {h: i for i, h in enumerate(header)}
    key_map: dict[str, list[tuple[float, float, str]]] = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        sid = str(row[idx["salami_id"]])
        start = float(row[idx["start_sec"]])
        end = float(row[idx["end_sec"]])
        key = str(row[idx["key"]])
        key_map.setdefault(sid, []).append((start, end, key))
    wb.close()
    return key_map


def key_at(key_map: dict, sid: str, t: float) -> str:
    bars = key_map.get(sid, [])
    for start, end, key in bars:
        if start <= t < end:
            return key
    return bars[-1][2] if bars else ""


def process_track(path: str, key_map: dict, sid: str) -> tuple[list[dict], str]:
    try:
        y, sr = librosa.load(path, sr=SR, mono=True)
    except Exception as e:  # noqa: BLE001
        return [], f"load error: {type(e).__name__}: {e}"

    if len(y) < SR:
        return [], "too short"

    # -- beats
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    beat_frames = np.asarray(beat_frames, dtype=int)
    if len(beat_frames) < 2:
        return [], "no beats"
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)

    # -- full-track chroma (cqt), slice per beat
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)

    rows = []
    for i in range(len(beat_frames) - 1):
        f0, f1 = int(beat_frames[i]), int(beat_frames[i + 1])
        seg = chroma[:, f0:max(f1, f0 + 1)]
        chroma_mean = seg.mean(axis=1)
        root, quality, score = detect_chord(chroma_mean)

        t0 = float(beat_times[i])
        t1 = float(beat_times[i + 1])

        # TSDT from root + quality + key (bar-level key mapped by time)
        key_label = key_at(key_map, sid, t0)
        parsed = parse_key(key_label)
        root_pc = NOTE_NAMES.index(root) if root in NOTE_NAMES else -1
        if parsed is not None and root_pc >= 0:
            tonic, mode = parsed
            tsdt = tsdt_of(root_pc, quality, tonic, mode)
        else:
            tsdt = ""

        rows.append({
            "beat": i + 1,
            "chord_root": root,
            "chord_quality": quality,
            "chord_score": round(float(score), 4),
            "key": key_label,
            "tsdt": tsdt,
            "start_sec": round(t0, 2),
            "end_sec": round(t1, 2),
        })
    return rows, ""


def main() -> None:
    # tracks from the download log
    tracks = []
    with open(LOG_CSV, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if row["status"] == "downloaded":
                tracks.append((row["salami_id"], row["title"], row["artist"], row["saved_as"]))

    print(f"[info] {len(tracks)} tracks; loading bar-level keys ...", flush=True)
    key_map = load_key_map()
    print(f"[info] key map loaded for {len(key_map)} tracks", flush=True)

    out_rows = []
    errors = []
    t0 = time.time()
    for n, (sid, title, artist, fname) in enumerate(tracks, start=1):
        path = os.path.join(AUDIO_DIR, fname)
        if not os.path.exists(path):
            errors.append((sid, title, "file missing"))
            continue
        rows, err = process_track(path, key_map, sid)
        if err:
            errors.append((sid, title, err))
        for r in rows:
            out_rows.append([sid, title, artist, r["beat"], r["chord_root"],
                             r["chord_quality"], r["tsdt"], r["key"],
                             r["chord_score"], r["start_sec"], r["end_sec"]])
        if n % 25 == 0 or n == len(tracks):
            print(f"[{n}/{len(tracks)}] beats so far: {len(out_rows)} "
                  f"({round(time.time()-t0, 0)}s)", flush=True)

    # ---- Excel ----
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Chord & TSDT"
    header = ["salami_id", "title", "artist", "beat", "chord_root", "chord_quality",
              "tsdt", "key", "chord_score", "start_sec", "end_sec"]
    ws.append(header)
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill(start_color="D9D9D9", end_color="D9D9D9", fill_type="solid")
    for r in out_rows:
        ws.append(r)
    for idx, w in enumerate([10, 32, 24, 6, 10, 12, 6, 10, 12, 10, 10], start=1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(idx)].width = w

    # Summary
    ws2 = wb.create_sheet("Summary")
    ws2.append(["Tracks processed", len(tracks)])
    ws2.append(["Total beats", len(out_rows)])
    ws2.append(["Errors", len(errors)])
    from collections import Counter
    roots = Counter(r[4] for r in out_rows)
    ws2.append([""])
    ws2.append(["Chord root distribution (top 12):"])
    for k_, c_ in roots.most_common(12):
        ws2.append([f"  {k_}", c_])
    quals = Counter(r[5] for r in out_rows)
    ws2.append([""])
    ws2.append(["Chord quality distribution:"])
    for q_, c_ in quals.most_common():
        ws2.append([f"  {q_}", c_])
    tsdts = Counter(r[6] for r in out_rows)
    ws2.append([""])
    ws2.append(["TSDT distribution:"])
    for t_, c_ in tsdts.most_common():
        ws2.append([f"  {t_}", c_])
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
