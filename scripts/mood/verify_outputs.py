"""Sanity-check mood.xlsx (bar-level) + model_scores.csv once the pipeline has run."""
import os
import sys

import numpy as np
import pandas as pd

ROOT = r"D:\DPhil\3rd Year\project 3"
MOOD_XLSX = os.path.join(ROOT, "mood.xlsx")
SCORES = os.path.join(ROOT, "mood", "model_scores.csv")

print("== model_scores.csv ==")
sc = pd.read_csv(SCORES)
print(f"rows: {len(sc)} (expect 210 = 7 algos x 30 L)")
print("algos:", sorted(sc["algo"].unique()))
print("L range:", sc["L"].min(), "-", sc["L"].max())
print("\nmean val_acc per algo:")
print(sc.groupby("algo")["val_acc"].mean().sort_values(ascending=False).round(3).to_string())
print("\nval_acc by L (mean over algos):")
print(sc.groupby("L")["val_acc"].mean().round(3).to_string())

print("\n== mood.xlsx ==")
if not os.path.exists(MOOD_XLSX):
    print("mood.xlsx not found yet")
    sys.exit(0)
df = pd.read_excel(MOOD_XLSX)
print("columns:", list(df.columns))
print("rows:", len(df))
print("unique tracks:", df["salami_id"].nunique())
print("\ndominant_mood counts:")
print(df["dominant_mood"].value_counts().to_string())
print("\nmean shares:")
print(df[["p_calm", "p_delighted", "p_sad", "p_angry"]].mean().round(3).to_string())
print("\nshare rows sum to 1? max abs deviation:",
      (df[["p_calm", "p_delighted", "p_sad", "p_angry"]].sum(axis=1) - 1).abs().max())
print("mixed rate:", df["mixed"].mean().round(4))

# bar continuity within a track
g = df.groupby("salami_id")["bar"]
diffs = g.diff().dropna()
print("bar continuity ok (all diffs==1)?", (diffs == 1).all())

# cross-check against key+tempo.xlsx (same bar ids, same start/end times)
kt = pd.read_excel(os.path.join(ROOT, "key+tempo.xlsx"),
                   usecols=["salami_id", "bar", "start_sec", "end_sec"])
kt["salami_id"] = kt["salami_id"].astype(int)
m = df.merge(kt, on=["salami_id", "bar"], how="inner")
print(f"bars matched to key+tempo: {len(m)} / {len(kt)}")
print("start_sec max diff:", (m["start_sec_x"] - m["start_sec_y"]).abs().max().round(6),
      "| end_sec max diff:", (m["end_sec_x"] - m["end_sec_y"]).abs().max().round(6))

# sample track
tid = df["salami_id"].iloc[0]
sub = df[df["salami_id"] == tid]
print(f"\nsample track {tid} ({sub['title'].iloc[0]}): {len(sub)} bars")
print(sub.head(8).to_string(index=False))
