"""
Apply the 210 mood models to the 464 SALAMI tracks at BAR level -> mood.xlsx.

Mood is a slow-varying label, so per-bar granularity matches key+tempo.xlsx and
vocal+instrument.xlsx (both per-bar): one row per bar, joinable on
(salami_id, bar).

For every bar of every track, each of the 210 models (7 algorithms x 30 window
lengths L) predicts the mood of window [t_bar, t_bar+L) (clipped to track end),
where t_bar is the bar's start_sec from key+tempo.xlsx.  Each bar receives 210
votes (30 window lengths x 7 algorithms).

Columns: salami_id, title, artist, bar, start_sec, end_sec, dominant_mood,
p_calm, p_delighted, p_sad, p_angry, mixed
dominant_mood = argmax of the 4 vote shares; "Mixed" when the top-2 share gap
is < 10% (strictly: (v1 - v2) / 210 < 0.10).  p_* are vote shares.

Memory design: this box has only ~16 GB RAM and no pagefile.  The models of
one length (~700 MB of trees) are loaded ONCE in the main process and shared
by a thread pool (no per-worker duplication, no loky subprocesses).  Models
are forced to n_jobs=1 so predict never spawns nested parallel workers.
Votes are checkpointed after every length (mood/votes_bars_checkpoint.npz),
so an interrupted run resumes where it left off.
"""
import os
import sys
import glob
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feat_lib as fl
from extract_caches import extract_all

ROOT = r"D:\DPhil\3rd Year\project 3"
AUDIO_DIR = os.path.join(ROOT, "data", "audio")
CACHE = os.path.join(ROOT, "mood", "cache_salami")
MODELS_DIR = os.path.join(ROOT, "mood", "models")
CKPT = os.path.join(ROOT, "mood", "votes_bars_checkpoint.npz")
OUT_XLSX = os.path.join(ROOT, "mood.xlsx")
MIXED_GAP = 0.10
N_THREADS = 8

ALGOS = ["decision_tree", "random_forest", "adaboost", "bagging",
         "xgboost", "gbdt_lightgbm", "extra_trees"]


def _load_models(L):
    models = {}
    for name in ALGOS:
        m = joblib.load(os.path.join(MODELS_DIR, f"{name}_L{L:02d}.joblib"))
        try:
            m.set_params(n_jobs=1)
        except Exception:  # noqa: BLE001 - some models have no n_jobs
            pass
        models[name] = m
    return models


def _predict_track_L(arg):
    """Predict one window per bar of one track with the 7 models of length L.

    arg = (cache_path, start_secs float array, L)
    Returns (clip, votes) with votes: (n_bars, 4) int16, max 7 per bar.
    """
    cache_path, starts, L = arg
    c = np.load(cache_path)
    dur = float(c["dur"])
    n = len(starts)
    X = np.zeros((n, fl.FEAT_DIM), dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    for i, t in enumerate(starts):
        if t >= dur:
            continue
        v = fl.window_vector(c, float(t), L)
        if v is not None:
            X[i] = v
            valid[i] = True
    votes = np.zeros((n, 4), dtype=np.int16)
    if valid.any():
        for name in ALGOS:
            pred = models_lookup[name].predict(X)
            for i in np.flatnonzero(valid):
                votes[i, pred[i]] += 1
    return (os.path.basename(cache_path)[:-4], votes)


# module-level handle shared by the worker threads (set per L before submit)
models_lookup = {}


def main():
    extract_all(AUDIO_DIR, CACHE, n_workers=6, pattern="*.mp3")

    kt = pd.read_excel(os.path.join(ROOT, "key+tempo.xlsx"),
                       usecols=["salami_id", "title", "artist", "bar",
                                "start_sec", "end_sec"])
    kt["salami_id"] = kt["salami_id"].astype(int)
    print(f"bar rows in key+tempo.xlsx: {len(kt)}, "
          f"tracks: {kt['salami_id'].nunique()}", flush=True)
    bar_tables = {tid: g for tid, g in kt.groupby("salami_id")}

    cache_files = sorted(glob.glob(os.path.join(CACHE, "*.npz")))
    print(f"{len(cache_files)} caches", flush=True)

    # resume from checkpoint if a previous run was interrupted
    total_votes = {}
    L_done = set()
    if os.path.exists(CKPT):
        ck = np.load(CKPT, allow_pickle=True)
        L_done = set(int(x) for x in ck["L_done"])
        for k in ck.files:
            if k != "L_done":
                total_votes[k] = ck[k].astype(np.int16)
        print(f"resume: {len(total_votes)} tracks, L_done={sorted(L_done)}", flush=True)

    for L in range(1, 31):
        if L in L_done:
            continue
        models_lookup.clear()
        models_lookup.update(_load_models(L))
        tasks = []
        for p in cache_files:
            tid = int(os.path.basename(p).split("_")[0])
            sub = bar_tables.get(tid)
            if sub is None or len(sub) == 0:
                continue
            starts = sub["start_sec"].values.astype(np.float64)
            tasks.append((p, starts, L))
        with ThreadPoolExecutor(N_THREADS) as ex:
            futs = [ex.submit(_predict_track_L, t) for t in tasks]
            for f in as_completed(futs):
                clip, votes = f.result()
                tv = total_votes.get(clip)
                if tv is None:
                    total_votes[clip] = votes
                else:
                    total_votes[clip] = tv + votes
        L_done.add(L)
        np.savez_compressed(CKPT, L_done=np.array(sorted(L_done)),
                            **{k: v for k, v in total_votes.items()})
        print(f"L={L:02d} done ({len(tasks)} tracks, checkpoint saved)", flush=True)

    # assemble one row per bar (bar order from key+tempo.xlsx)
    rows = []
    n_skip = 0
    for clip, votes in sorted(total_votes.items()):
        tid = int(clip.split("_")[0])
        sub = bar_tables.get(tid)
        if sub is None:
            continue
        if len(sub) != votes.shape[0]:
            print(f"WARN {clip}: {len(sub)} bars vs {votes.shape[0]} votes", flush=True)
        for j, r in enumerate(sub.itertuples(index=False)):
            v = votes[j]
            tot = int(v.sum())
            if tot == 0:
                n_skip += 1
                continue
            share = v.astype(np.float64) / 210.0
            order = np.argsort(-share)
            top1, top2 = share[order[0]], share[order[1]]
            mixed = (top1 - top2) < MIXED_GAP
            rows.append({
                "salami_id": r.salami_id,
                "title": r.title,
                "artist": r.artist,
                "bar": r.bar,
                "start_sec": float(r.start_sec),
                "end_sec": float(r.end_sec),
                "dominant_mood": "Mixed" if mixed else fl.MOODS[order[0]],
                "p_calm": share[fl.MOOD_TO_INDEX["Calm"]],
                "p_delighted": share[fl.MOOD_TO_INDEX["Delighted"]],
                "p_sad": share[fl.MOOD_TO_INDEX["Sad"]],
                "p_angry": share[fl.MOOD_TO_INDEX["Angry"]],
                "mixed": int(mixed),
            })
    if n_skip:
        print(f"bars skipped (no votes): {n_skip}", flush=True)

    df = pd.DataFrame(rows)
    print(f"rows: {len(df)}  (bars in key+tempo: {len(kt)})", flush=True)
    df.to_excel(OUT_XLSX, index=False)
    print(f"wrote {OUT_XLSX} ({len(df)} rows)", flush=True)

    if len(df) == 0:
        return

    print("\n--- dominant mood counts (incl. Mixed) ---")
    print(df["dominant_mood"].value_counts().to_string())
    print("--- p_* means ---")
    print(df[["p_calm", "p_delighted", "p_sad", "p_angry"]].mean().to_string())


if __name__ == "__main__":
    main()
