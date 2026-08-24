"""
Build the 4Q training set for the mood classifier.

1) Extract frame caches for all 900 clips (parallel, resume-aware).
2) Build per-length window matrices  mood/windows/Lnn.npz
   (X: (n_windows, 174) float32, clip_id, t0, y = mood index).
   Windows start at every integer second; a window of length L is [t0, t0+L).
3) Clip-level stratified split (80/20 train/val, per quadrant, seed 42)
   -> mood/windows/split.npz, mood/windows/manifest.csv
"""
import os
import sys
import glob

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feat_lib as fl
from extract_caches import extract_all

ROOT = r"D:\DPhil\3rd Year\project 3"
SRC = os.path.join(ROOT, "data", "4Q", "MER Audio")
CACHE = os.path.join(ROOT, "mood", "cache_4q")
WINDOWS = os.path.join(ROOT, "mood", "windows")
SPLIT_SEED = 42
VAL_FRAC = 0.2
N_WORKERS = 10


def main():
    fails = extract_all(SRC, CACHE, n_workers=N_WORKERS)
    if fails:
        print("ABORT: extraction failures", flush=True)
        sys.exit(1)

    os.makedirs(WINDOWS, exist_ok=True)

    ann = pd.read_csv(os.path.join(SRC, "panda_dataset_taffc_annotations.csv"))
    ann["mood"] = ann["Quadrant"].map(fl.QUADRANT_TO_MOOD)
    ann["y"] = ann["mood"].map(fl.MOOD_TO_INDEX)
    label = dict(zip(ann["Song"], ann["y"]))

    # clip-level stratified split (per quadrant)
    rng = np.random.RandomState(SPLIT_SEED)
    train_ids, val_ids = [], []
    for q in ["Q1", "Q2", "Q3", "Q4"]:
        ids = ann.loc[ann["Quadrant"] == q, "Song"].tolist()
        rng.shuffle(ids)
        n_val = int(round(len(ids) * VAL_FRAC))
        val_ids += ids[:n_val]
        train_ids += ids[n_val:]

    # manifest
    caches = {}
    rows = []
    for p in sorted(glob.glob(os.path.join(CACHE, "*.npz"))):
        clip = os.path.basename(p)[:-4]
        c = np.load(p)
        caches[clip] = c
        sub = ann.loc[ann["Song"] == clip]
        rows.append({
            "clip_id": clip,
            "quadrant": sub["Quadrant"].iloc[0] if len(sub) else "",
            "mood": sub["mood"].iloc[0] if len(sub) else "",
            "dur_s": float(c["dur"]),
        })
    manifest = pd.DataFrame(rows)
    manifest.to_csv(os.path.join(WINDOWS, "manifest.csv"), index=False)
    print(f"manifest: {len(manifest)} clips", flush=True)

    np.savez_compressed(
        os.path.join(WINDOWS, "split.npz"),
        train_clip_ids=np.array(sorted(train_ids), dtype=object),
        val_clip_ids=np.array(sorted(val_ids), dtype=object),
    )
    print(f"split: {len(train_ids)} train / {len(val_ids)} val clips", flush=True)

    # per-length window matrices
    pd.DataFrame({"feature": fl.feature_names()}).to_csv(
        os.path.join(WINDOWS, "feature_names.csv"), index=False)

    total = 0
    for L in range(1, 31):
        Xs, ids, t0s, ys = [], [], [], []
        for clip, c in caches.items():
            if clip not in label:
                continue
            n = int(c["dur"]) - L + 1
            if n <= 0:
                continue
            y = label[clip]
            for t0 in range(n):
                v = fl.window_vector(c, t0, L)
                if v is None:
                    continue
                Xs.append(v)
                ids.append(clip)
                t0s.append(t0)
                ys.append(y)
        if not Xs:
            print(f"L={L}: NO windows", flush=True)
            continue
        X = np.asarray(Xs, dtype=np.float32)
        np.savez_compressed(
            os.path.join(WINDOWS, f"L{L:02d}.npz"),
            X=X,
            clip_id=np.array(ids, dtype=object),
            t0=np.array(t0s, dtype=np.int32),
            y=np.array(ys, dtype=np.int8),
        )
        total += len(Xs)
        print(f"L={L:02d}: {len(Xs):6d} windows  X={X.shape}", flush=True)
    print(f"total windows: {total}", flush=True)


if __name__ == "__main__":
    main()
