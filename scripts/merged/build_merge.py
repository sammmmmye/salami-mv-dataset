"""
Merge the five label spreadsheets into one beat-level master table.

Sources (finest -> coarsest):
    chord+tsdt_v2.xlsx     per beat  (307,380 rows)   -> base grid
    key+tempo.xlsx         per bar   (80,909 rows)
    mood.xlsx              per bar   (80,909 rows)
    vocal+instrument.xlsx  per bar   (80,909 rows)
    genre+era.xlsx         per track (464 rows)

Alignment:
    1. salami_id (track) — all files share the same 464 tracks.
    2. time — beats are the finest grid; every beat is mapped to the bar that
       contains its start_sec (bars and beats come from the same librosa beat
       tracker, so bar boundaries coincide with beat boundaries).  Bar-level
       and track-level rows are duplicated down to each beat.

Column order (detailed first, coarse last):
    salami_id, title, artist, beat, bar, start_sec, end_sec,
    chord_root, chord_quality, tsdt, chord_score,        # beat-level
    dominant_mood, p_calm, p_delighted, p_sad, p_angry, mixed,  # bar-level
    key, key_mode, tempo_class, bpm,                     # bar-level
    h_vocal, ..., h_electronic,                          # bar-level
    year, era, genre                                     # track-level

The chord file's own per-beat `key` column is dropped: it is identical to the
per-bar key from key+tempo.xlsx (verified per track) and the bar-level key is
the context-window-smoothed one used as the project's official key.

Beats that fall after the last complete bar of a track (track tail, typically
a few beats) are clamped to the last bar; the count is reported.
"""
import os

import numpy as np
import pandas as pd

ROOT = r"D:\DPhil\3rd Year\project 3"
OUT = os.path.join(ROOT, "merged.xlsx")

BEAT_FILE = os.path.join(ROOT, "chord+tsdt_v2.xlsx")
BAR_FILES = {
    "key+tempo": (os.path.join(ROOT, "key+tempo.xlsx"),
                  ["key", "key_mode", "tempo_class", "bpm", "tempo_seg", "tempo_change"]),
    "mood": (os.path.join(ROOT, "mood.xlsx"),
             ["dominant_mood", "p_calm", "p_delighted", "p_sad", "p_angry", "mixed"]),
    "vocal+instrument": (os.path.join(ROOT, "vocal+instrument.xlsx"),
                         ["h_vocal", "h_speech", "h_strings", "h_brass", "h_woodwinds",
                          "h_percussion", "h_keyboards", "h_plucked", "h_electronic"]),
}
TRACK_FILE = os.path.join(ROOT, "genre+era.xlsx")
TRACK_COLS = ["year", "era", "genre"]

COLUMN_ORDER = (["salami_id", "title", "artist", "beat", "bar", "start_sec", "end_sec"]
                + ["chord_root", "chord_quality", "tsdt", "chord_score"]
                + BAR_FILES["mood"][1]
                + BAR_FILES["key+tempo"][1]
                + BAR_FILES["vocal+instrument"][1]
                + TRACK_COLS)

def main():
    beats = pd.read_excel(BEAT_FILE)
    beats["salami_id"] = beats["salami_id"].astype(int)
    print(f"beats: {len(beats)} rows, {beats['salami_id'].nunique()} tracks", flush=True)

    bar_tables = {}
    for name, (path, cols) in BAR_FILES.items():
        df = pd.read_excel(path, usecols=["salami_id", "bar", "start_sec", "end_sec"] + cols)
        df["salami_id"] = df["salami_id"].astype(int)
        bar_tables[name] = df
        print(f"{name}: {len(df)} rows", flush=True)

    # drop the chord file's own per-beat key (redundant with the bar-level key)
    beats = beats.drop(columns=["key"])

    # --- map every beat to its bar (searchsorted per track) ---
    kt = bar_tables["key+tempo"].sort_values(["salami_id", "start_sec"])
    bar_of = np.empty(len(beats), dtype=np.int64)
    n_tail = 0
    for tid, g in kt.groupby("salami_id", sort=False):
        m = beats["salami_id"].values == tid
        starts = g["start_sec"].values
        ends = g["end_sec"].values
        b = beats.loc[m, "start_sec"].values
        idx = np.searchsorted(starts, b, side="right") - 1
        n_tail += int((b >= ends[-1]).sum())   # beats after the last bar
        n_tail += int((idx < 0).sum())         # beats before the first bar
        idx = np.clip(idx, 0, len(starts) - 1)
        bar_of[m] = g["bar"].values[idx]
    beats["bar"] = bar_of
    print(f"beats mapped to bars: {len(beats)}; tail beats clamped to last bar: {n_tail}",
          flush=True)

    # --- join bar-level tables ---
    for name, (path, cols) in BAR_FILES.items():
        df = bar_tables[name].drop(columns=["start_sec", "end_sec"])
        beats = beats.merge(df, on=["salami_id", "bar"], how="left")
        n_miss = beats[cols[0]].isna().sum()
        if n_miss:
            print(f"WARN {name}: {n_miss} beats without bar row", flush=True)

    # --- join track-level table ---
    ge = pd.read_excel(TRACK_FILE, usecols=["salami_id"] + TRACK_COLS)
    ge["salami_id"] = ge["salami_id"].astype(int)
    beats = beats.merge(ge, on="salami_id", how="left")
    print(f"genre missing for {beats['genre'].isna().sum()} beats", flush=True)

    # --- consistency checks ---
    # chord-file key vs bar key agreement (should be ~100%)
    ch_key = pd.read_excel(BEAT_FILE, usecols=["salami_id", "beat", "key"])
    ch_key["salami_id"] = ch_key["salami_id"].astype(int)
    ch_key = ch_key.rename(columns={"key": "key_beat"})
    cmp = beats.merge(ch_key, on=["salami_id", "beat"], how="left")
    agree = (cmp["key_beat"].fillna("") == cmp["key"].fillna("")).mean()
    print(f"chord-file key == bar key agreement: {agree:.4f}", flush=True)

    # --- assemble in the requested column order ---
    beats = beats[COLUMN_ORDER].sort_values(["salami_id", "beat"], kind="stable")
    beats.to_excel(OUT, index=False)
    print(f"wrote {OUT}: {len(beats)} rows x {len(beats.columns)} cols", flush=True)

    # --- spot checks ---
    tid = 1000
    sub = beats[beats["salami_id"] == tid]
    print(f"\n--- spot check track {tid}: first 12 beats ---")
    print(sub.head(12).to_string(index=False))
    print("\nNaN per column:")
    print(beats.isna().sum()[beats.isna().sum() > 0].to_string() or "none")
    print("\nrows per track: min", beats.groupby("salami_id").size().min(),
          "max", beats.groupby("salami_id").size().max())
    g = beats.groupby("salami_id")["genre"].nunique()
    print("tracks with a single genre (should be 464):", (g == 1).sum())


if __name__ == "__main__":
    main()
