#!/usr/bin/env python3
"""
Bar-level vocal presence + instrument-family detection for the SALAMI corpus.

Pipeline:
  1. Beat tracking (librosa.beat.beat_track) + downbeat/meter inference
     -> bar boundaries (same approach as the key+tempo pipeline).
  2. For every bar: run the pretrained PANNs CNN14 audio-tagging model
     (qiuqiangkong/audioset_tagging_cnn, AudioSet-trained, 527 classes) on
     the bar's audio; map the relevant AudioSet labels onto coarse
     instrument families + vocal presence via binary decomposition:
       h_vocal, h_speech, h_strings, h_brass, h_woodwinds, h_percussion,
       h_keyboards, h_plucked, h_electronic
     (thresholded at PANNS_THRESHOLD on the top family-relevant probability).
  3. Every bar becomes a row; the 1/0 columns are the binary decomposition
     exactly as in the framework (P3 checkbox).

Output:  D:\\DPhil\\3rd Year\\project 3\\vocal+instrument.xlsx
"""
import csv
import os
import time
import warnings

import librosa
import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = r"D:\DPhil\3rd Year\project 3"
AUDIO_DIR = os.path.join(PROJECT_ROOT, "data", "audio")
LOG_CSV = os.path.join(AUDIO_DIR, "salami_download_log.csv")
OUT_XLSX = os.path.join(PROJECT_ROOT, "vocal+instrument.xlsx")

SR = 22050          # librosa loading rate (beat tracking)
PANNS_SR = 32000    # PANNs expected sample rate

# binary-decomposition threshold on PANNs clipwise probabilities
PANNS_THRESHOLD = 0.1

# context window: PANNs CNN14 was trained on ~10s clips; a single bar is
# often 2-3s, which is out-of-distribution. Each bar is therefore labelled
# from a window of CONTEXT_BARS bars centered on it (clipped at track ends).
CONTEXT_BARS = 3

# AudioSet label indices -> coarse families (from panns_inference.labels)
VOCAL_LABELS = {27: "singing", 28: "choir", 32: "male_singing", 33: "female_singing",
                34: "child_singing", 35: "synthetic_singing", 254: "vocal_music"}
SPEECH_LABELS = {0: "speech", 1: "male_speech", 2: "female_speech", 3: "child_speech",
                 70: "speech_babble"}

FAMILY_LABELS = {
    "strings":   {189: "bowed_string", 190: "string_section", 191: "violin",
                  193: "cello", 194: "double_bass", 199: "harp"},
    "brass":     {185: "brass_instrument", 186: "french_horn", 187: "trumpet",
                  188: "trombone"},
    "woodwinds": {196: "flute", 197: "saxophone", 198: "clarinet"},
    "percussion":{162: "drum_kit", 163: "drum_machine", 164: "drum", 165: "snare_drum",
                  167: "drum_roll", 168: "bass_drum"},
    "keyboards": {152: "keyboard", 153: "piano", 154: "electric_piano", 155: "organ",
                  156: "electronic_organ", 157: "hammond_organ", 160: "harpsichord"},
    "plucked":   {139: "plucked_string", 140: "guitar", 141: "electric_guitar",
                  142: "bass_guitar", 143: "acoustic_guitar", 144: "steel_guitar",
                  147: "banjo", 149: "mandolin"},
    "electronic":{158: "synthesizer", 163: "drum_machine", 239: "electronic_music",
                  241: "techno", 244: "electronica", 245: "electronic_dance_music"},
}


def bar_boundaries(beat_times, onset_env, beat_frames, sr):
    """Group beats into bars (meter k in {2..6} by accent score)."""
    if len(beat_frames) < 4:
        return [], 4
    best_k, best_score = 4, -np.inf
    for k in (2, 3, 4, 5, 6):
        idx = np.clip(beat_frames[::k], 0, len(onset_env) - 1)
        score = float(np.mean(onset_env[idx])) if len(idx) else 0.0
        if score > best_score:
            best_k, best_score = k, score
    boundaries = []
    n = len(beat_frames)
    for i in range(0, n - best_k + 1, best_k):
        start = int(beat_frames[i])
        end = int(beat_frames[i + best_k]) if i + best_k < n else int(beat_frames[-1])
        boundaries.append((start, end))
    return boundaries, best_k


def process_track(path: str, model, label_idx: dict[int, int]) -> tuple[list[dict], str]:
    try:
        y, sr = librosa.load(path, sr=SR, mono=True)
    except Exception as e:  # noqa: BLE001
        return [], f"load error: {type(e).__name__}: {e}"
    if len(y) < SR:
        return [], "too short"

    # beat tracking + bars
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    beat_frames = np.asarray(beat_frames, dtype=int)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    boundaries, _ = bar_boundaries(beat_times, onset_env, beat_frames, sr)
    if not boundaries:
        return [], "no bars"

    # PANNs inference on a context window centered on each bar
    rows = []
    n_bars = len(boundaries)
    for bar_idx, (f0, f1) in enumerate(boundaries, start=1):
        lo = max(0, bar_idx - 1 - CONTEXT_BARS)
        hi = min(n_bars, bar_idx - 1 + CONTEXT_BARS + 1)
        win_f0 = boundaries[lo][0]
        win_f1 = boundaries[hi - 1][1]
        t0 = librosa.frames_to_time(win_f0, sr=sr)
        t1 = librosa.frames_to_time(win_f1, sr=sr)
        seg = y[int(t0 * sr):int(t1 * sr)]
        if len(seg) < 1000:
            # fall back to a minimal clip
            seg = y[int(t0 * sr):int(t0 * sr) + 1000] if int(t0 * sr) + 1000 < len(y) else y

        # resample to PANNs rate
        seg32 = librosa.resample(seg, orig_sr=sr, target_sr=PANNS_SR)
        if len(seg32) < PANNS_SR // 10:  # < 0.1s: pad
            seg32 = np.pad(seg32, (0, max(0, PANNS_SR // 10 - len(seg32))))

        try:
            clipwise, _ = model.inference(seg32[np.newaxis, :])
            probs = clipwise[0]
        except Exception as e:  # noqa: BLE001
            return [], f"panns error on bar {bar_idx}: {type(e).__name__}"

        def family_present(family_labels: dict) -> int:
            return int(max([probs[label_idx[i]] for i in family_labels]) >= PANNS_THRESHOLD)

        row = {
            "bar": bar_idx,
            "h_vocal":   int(max([probs[label_idx[i]] for i in VOCAL_LABELS]) >= PANNS_THRESHOLD),
            "h_speech":  int(max([probs[label_idx[i]] for i in SPEECH_LABELS]) >= PANNS_THRESHOLD),
            "h_strings":   family_present(FAMILY_LABELS["strings"]),
            "h_brass":     family_present(FAMILY_LABELS["brass"]),
            "h_woodwinds": family_present(FAMILY_LABELS["woodwinds"]),
            "h_percussion": family_present(FAMILY_LABELS["percussion"]),
            "h_keyboards": family_present(FAMILY_LABELS["keyboards"]),
            "h_plucked":   family_present(FAMILY_LABELS["plucked"]),
            "h_electronic": family_present(FAMILY_LABELS["electronic"]),
            "start_sec": round(float(t0), 2),
            "end_sec": round(float(t1), 2),
        }
        rows.append(row)

    return rows, ""


def main() -> None:
    from panns_inference import AudioTagging, labels
    label_idx = {i: i for i in range(len(labels))}  # labels list already ordered by index

    print("[info] loading PANNs CNN14 ...", flush=True)
    model = AudioTagging(device="cpu")
    print("[info] model ready", flush=True)

    tracks = []
    with open(LOG_CSV, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if row["status"] == "downloaded":
                tracks.append((row["salami_id"], row["title"], row["artist"], row["saved_as"]))

    print(f"[info] {len(tracks)} tracks", flush=True)

    out_rows = []
    errors = []
    t0 = time.time()
    for n, (sid, title, artist, fname) in enumerate(tracks, start=1):
        path = os.path.join(AUDIO_DIR, fname)
        if not os.path.exists(path):
            errors.append((sid, title, "file missing"))
            continue
        rows, err = process_track(path, model, label_idx)
        if err:
            errors.append((sid, title, err))
        for r in rows:
            out_rows.append([sid, title, artist, r["bar"], r["h_vocal"], r["h_speech"],
                             r["h_strings"], r["h_brass"], r["h_woodwinds"],
                             r["h_percussion"], r["h_keyboards"], r["h_plucked"],
                             r["h_electronic"], r["start_sec"], r["end_sec"]])
        if n % 25 == 0 or n == len(tracks):
            print(f"[{n}/{len(tracks)}] bars so far: {len(out_rows)} "
                  f"({round(time.time()-t0, 0)}s)", flush=True)

    # ---- Excel ----
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Vocal & Instrument"
    header = ["salami_id", "title", "artist", "bar", "h_vocal", "h_speech",
              "h_strings", "h_brass", "h_woodwinds", "h_percussion",
              "h_keyboards", "h_plucked", "h_electronic", "start_sec", "end_sec"]
    ws.append(header)
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill(start_color="D9D9D9", end_color="D9D9D9", fill_type="solid")
    for r in out_rows:
        ws.append(r)
    for idx, w in enumerate([10, 30, 24, 6, 8, 8, 8, 8, 8, 8, 8, 8, 8, 10, 10], start=1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(idx)].width = w

    # Summary
    ws2 = wb.create_sheet("Summary")
    ws2.append(["Tracks processed", len(tracks)])
    ws2.append(["Total bars", len(out_rows)])
    ws2.append(["Errors", len(errors)])
    from collections import Counter
    cols = ["h_vocal", "h_speech", "h_strings", "h_brass", "h_woodwinds",
            "h_percussion", "h_keyboards", "h_plucked", "h_electronic"]
    ws2.append([""])
    ws2.append(["Binary indicator -> % bars where present:"])
    for ci, col in enumerate(cols, start=5):
        present = sum(1 for r in out_rows if r[ci] == 1)
        ws2.append([f"  {col}", f"{present} ({present/len(out_rows)*100:.1f}%)"])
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
