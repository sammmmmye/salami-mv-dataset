"""
Tempo variation (变奏) segmentation for key+tempo.xlsx.

Problem: the per-bar bpm (60/median inter-beat interval in the bar) jumps
bar-to-bar by +/-3-7 BPM because the beat grid is quantized to ~11.6 ms
(half of the 23.2 ms frame hop) - pure measurement noise, not music.
A single track-level tempo, however, would miss genuine tempo changes
(变奏: slow intros, jam sections speeding up, ballads in the middle...).

Solution: piecewise-constant tempo with changepoint detection.
  * Per track, the per-bar bpm series is segmented by recursive binary
    segmentation on the MEDIAN difference: a split at bar i is declared when
    |median(bpm[0:i]) - median(bpm[i:])| >= DELTA_BPM, with every segment
    at least MIN_BARS bars long.  DELTA=8 BPM is safely above the
    quantization step (1-8 BPM depending on tempo), so noise never splits;
    genuine tempo changes (>= 8 BPM sustained over >= 8 bars) always do.
  * Each bar's bpm/tempo_class then comes from ITS SEGMENT's beats:
    bpm_seg = 60 / median(inter-beat interval over all beats in the segment)
    -> stable within a section, adapts across 变奏 boundaries.
  * New columns: tempo_seg (1-based segment id per track) and
    tempo_change (1 at the first bar of every segment after the first).

Inputs : chord+tsdt_v2.xlsx (beat grid; same tracker as the bars) +
         key+tempo.xlsx (bars + keys)
Output : key+tempo.xlsx rewritten (backup in key+tempo_raw_bars.bak.xlsx)
         + Summary sheet (per-track: bars, segments, dominant bpm)
         + TempoSegments sheet (one row per tempo segment)
"""
import os

import numpy as np
import pandas as pd

ROOT = r"D:\DPhil\3rd Year\project 3"
CHORD_FILE = os.path.join(ROOT, "chord+tsdt_v2.xlsx")
KT_FILE = os.path.join(ROOT, "key+tempo.xlsx")
OUT_FILE = KT_FILE

MIN_BARS = 8        # smallest tempo section we will report
DELTA_BPM = 8.0     # min median-tempo difference to declare a change


def tempo_class_of(bpm):
    for i, (lo, hi) in enumerate([(40, 60), (60, 76), (76, 90), (90, 110),
                                  (110, 130), (130, 160), (160, 200)], start=1):
        if lo <= bpm < hi:
            return i
    return -1


def segment_series(bpm, min_bars=MIN_BARS, delta=DELTA_BPM):
    """Recursive binary segmentation of a 1-D series.

    Returns a list of (start_idx, end_idx) segments (end exclusive).
    """
    n = len(bpm)
    if n < 2 * min_bars:
        return [(0, n)]
    best_i, best_d = -1, 0.0
    bpm = np.asarray(bpm, dtype=np.float64)
    for i in range(min_bars, n - min_bars + 1):
        d = abs(float(np.median(bpm[:i])) - float(np.median(bpm[i:])))
        if d > best_d:
            best_d, best_i = d, i
    if best_i < 0 or best_d < delta:
        return [(0, n)]
    left = segment_series(bpm[:best_i], min_bars, delta)
    right = segment_series(bpm[best_i:], min_bars, delta)
    return [(a, b) for a, b in left] + [(best_i + a, best_i + b) for a, b in right]


def merge_small_differences(segs, bpm, delta=DELTA_BPM):
    """Merge adjacent segments whose median tempo differs by < delta."""
    bpm = np.asarray(bpm, dtype=np.float64)
    out = [segs[0]]
    for s in segs[1:]:
        a0, a1 = out[-1]
        if abs(float(np.median(bpm[a0:a1])) - float(np.median(bpm[s[0]:s[1]]))) < delta:
            out[-1] = (a0, s[1])
        else:
            out.append(s)
    return out


def main():
    kt = pd.read_excel(KT_FILE)
    kt["salami_id"] = kt["salami_id"].astype(int)
    ch = pd.read_excel(CHORD_FILE, usecols=["salami_id", "start_sec"])
    ch["salami_id"] = ch["salami_id"].astype(int)
    print(f"bars: {len(kt)}, beats: {len(ch)}", flush=True)

    ch_g = ch.groupby("salami_id", sort=False)
    kt_sorted = kt.sort_values(["salami_id", "start_sec"])

    out_rows, seg_rows, summary_rows = [], [], []
    n_multi = 0
    n_segs = 0
    for tid, bars in kt_sorted.groupby("salami_id", sort=False):
        bars = bars.reset_index(drop=True)
        beats = ch_g.get_group(tid)["start_sec"].values

        # per-bar raw bpm (60/median IBI in the bar) - used ONLY for segmentation
        bar_bpm = np.full(len(bars), np.nan)
        for j, r in enumerate(bars.itertuples(index=False)):
            sel = beats[(beats >= r.start_sec) & (beats < r.end_sec)]
            if len(sel) >= 2:
                ibi = float(np.median(np.diff(sel)))
                if ibi > 0:
                    bar_bpm[j] = 60.0 / ibi
        med = float(np.nanmedian(bar_bpm)) if np.isfinite(bar_bpm).any() else 120.0
        bar_bpm = np.where(np.isfinite(bar_bpm), bar_bpm, med)

        segs = merge_small_differences(segment_series(bar_bpm), bar_bpm)
        if len(segs) > 1:
            n_multi += 1
        n_segs += len(segs)

        for seg_id, (a, b) in enumerate(segs, start=1):
            t0 = bars["start_sec"].iloc[a]
            t1 = bars["end_sec"].iloc[b - 1]
            sbeats = beats[(beats >= t0) & (beats < t1)]
            seg_bpm = (60.0 / float(np.median(np.diff(sbeats)))
                       if len(sbeats) >= 2 else med)
            cls = tempo_class_of(seg_bpm)
            for j in range(a, b):
                row = bars.iloc[j]
                out_rows.append({
                    "salami_id": tid, "title": row["title"], "artist": row["artist"],
                    "bar": row["bar"], "key": row["key"], "key_mode": row["key_mode"],
                    "tempo_class": cls, "bpm": round(seg_bpm, 1),
                    "tempo_seg": seg_id,
                    "tempo_change": int(seg_id > 1 and j == a),
                    "start_sec": row["start_sec"], "end_sec": row["end_sec"],
                })
            seg_rows.append({
                "salami_id": tid, "title": bars["title"].iloc[0],
                "artist": bars["artist"].iloc[0],
                "tempo_seg": seg_id, "bar_start": bars["bar"].iloc[a],
                "bar_end": bars["bar"].iloc[b - 1], "n_bars": b - a,
                "bpm": round(seg_bpm, 1), "tempo_class": cls,
                "start_sec": round(float(t0), 2), "end_sec": round(float(t1), 2),
            })
        all_ibi = np.diff(beats)
        dom = (60.0 / float(np.median(all_ibi)) if len(all_ibi) >= 2 else np.nan)
        summary_rows.append({
            "salami_id": tid, "title": bars["title"].iloc[0],
            "artist": bars["artist"].iloc[0],
            "n_bars": len(bars), "n_segments": len(segs),
            "dominant_bpm": round(dom, 1) if np.isfinite(dom) else "",
        })

    df = pd.DataFrame(out_rows)
    df.to_excel(OUT_FILE, index=False, sheet_name="Bar Key & Tempo")
    with pd.ExcelWriter(OUT_FILE, engine="openpyxl", mode="a") as w:
        pd.DataFrame(summary_rows).to_excel(w, sheet_name="Summary", index=False)
        pd.DataFrame(seg_rows).to_excel(w, sheet_name="TempoSegments", index=False)

    print(f"wrote {OUT_FILE}: {len(df)} rows")
    print(f"tracks with >1 tempo segment: {n_multi}/{len(summary_rows)}")
    print(f"total segments: {n_segs}")

    # stability check: within-track bpm std now (segment-constant within segs)
    stds = df.groupby("salami_id")["bpm"].std()
    print(f"within-track bpm std after segmentation: mean {stds.mean():.2f}, "
          f"max {stds.max():.2f} (was mean 4.46, max 11.65)")
    print("\ntracks with >=2 segments (first 15):")
    multi = pd.DataFrame(summary_rows)
    multi = multi[multi["n_segments"] > 1].sort_values("n_segments", ascending=False)
    print(multi.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
