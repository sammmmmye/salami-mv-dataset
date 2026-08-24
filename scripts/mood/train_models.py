"""
Train the 4-class mood classifier: 7 algorithms x 30 segment lengths = 210 models.

Algorithms (all scikit-learn unless noted):
    decision_tree, random_forest, adaboost, bagging,
    xgboost (XGBoost), gbdt_lightgbm (LightGBM = GBDT), extra_trees
gcForest (deep-forest package) was the intended 7th algorithm but is not
installable on Python 3.14 (no PyPI wheel, no git on this machine, and its
cascade training cost is prohibitive for 30 lengths) -> replaced by
ExtraTrees per project instruction "find another easy, good algorithm".

Per length L in [1, 30] s:
    - rows are windows of length L from the 900 4Q clips (stride 1 s)
    - clip-level stratified split (train 720 / val 180 clips, seed 42)
    - each algorithm is fit on train windows, scored on val windows
      (accuracy, macro-F1, per-class F1), saved to mood/models/{algo}_L{L:02d}.joblib

Outputs:
    mood/models/*.joblib        (210 models)
    mood/model_scores.csv       (scores per L x algo)
    mood/model_params.json      (exact hyper-parameters)
"""
import os
import sys
import json
import time

import numpy as np
import pandas as pd
import joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier, AdaBoostClassifier, BaggingClassifier)
from sklearn.metrics import accuracy_score, f1_score
import xgboost as xgb
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feat_lib as fl

ROOT = r"D:\DPhil\3rd Year\project 3"
WINDOWS = os.path.join(ROOT, "mood", "windows")
MODELS_DIR = os.path.join(ROOT, "mood", "models")
SCORES_CSV = os.path.join(ROOT, "mood", "model_scores.csv")
PARAMS_JSON = os.path.join(ROOT, "mood", "model_params.json")
SEED = 42


def make_algos():
    return {
        "decision_tree": lambda: DecisionTreeClassifier(random_state=SEED),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=200, n_jobs=-1, random_state=SEED),
        "adaboost": lambda: AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=3, random_state=SEED),
            n_estimators=200, random_state=SEED),
        "bagging": lambda: BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=SEED),
            n_estimators=100, n_jobs=-1, random_state=SEED),
        "xgboost": lambda: xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            subsample=0.9, colsample_bytree=0.9,
            n_jobs=-1, random_state=SEED, verbosity=0,
            early_stopping_rounds=25),
        "gbdt_lightgbm": lambda: lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.1, num_leaves=31,
            n_jobs=-1, random_state=SEED, verbosity=-1),
        "extra_trees": lambda: ExtraTreesClassifier(
            n_estimators=200, n_jobs=-1, random_state=SEED),
    }


def fit_model(name, model, Xtr, ytr, Xval, yval):
    if name == "xgboost":
        model.fit(Xtr, ytr, eval_set=[(Xval, yval)], verbose=False)
    elif name == "gbdt_lightgbm":
        model.fit(Xtr, ytr, eval_set=[(Xval, yval)],
                  callbacks=[lgb.early_stopping(25, verbose=False)])
    else:
        model.fit(Xtr, ytr)
    return model


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    split = np.load(os.path.join(WINDOWS, "split.npz"), allow_pickle=True)
    train_ids = set(split["train_clip_ids"])
    val_ids = set(split["val_clip_ids"])
    algos = make_algos()

    json.dump({name: repr(fn()) for name, fn in algos.items()},
              open(PARAMS_JSON, "w"), indent=2)

    scores = []
    t_start = time.time()
    done = set()
    if os.path.exists(SCORES_CSV):
        prev = pd.read_csv(SCORES_CSV)
        scores = prev.to_dict("records")
        done = {(int(r["L"]), r["algo"]) for r in scores}
        print(f"resume: {len(done)} models already scored", flush=True)
    for L in range(1, 31):
        t_L = time.time()
        d = np.load(os.path.join(WINDOWS, f"L{L:02d}.npz"), allow_pickle=True)
        X, y = d["X"], d["y"]
        ids = d["clip_id"]
        tr = np.array([i in train_ids for i in ids])
        va = np.array([i in val_ids for i in ids])
        Xtr, ytr, Xval, yval = X[tr], y[tr], X[va], y[va]

        # majority-class baseline
        maj = np.bincount(yval).argmax()
        base_acc = (yval == maj).mean()

        for name, fn in algos.items():
            if (L, name) in done:
                print(f"L={L:02d} {name:15s} (skipped, already done)", flush=True)
                continue
            t0 = time.time()
            model = fit_model(name, fn(), Xtr, ytr, Xval, yval)
            pred = model.predict(Xval)
            f1s = f1_score(yval, pred, average=None)
            row = {
                "L": L,
                "algo": name,
                "n_train": len(Xtr),
                "n_val": len(Xval),
                "val_acc": accuracy_score(yval, pred),
                "val_macro_f1": f1_score(yval, pred, average="macro"),
            }
            for mood, f in zip(fl.MOODS, f1s):
                row[f"f1_{mood}"] = f
            row["majority_acc"] = base_acc
            row["fit_time_s"] = round(time.time() - t0, 1)
            scores.append(row)
            joblib.dump(model, os.path.join(MODELS_DIR, f"{name}_L{L:02d}.joblib"))
            print(
                f"L={L:02d} {name:15s} acc={row['val_acc']:.3f} "
                f"macroF1={row['val_macro_f1']:.3f} "
                f"({row['fit_time_s']}s, {len(Xtr)} train)",
                flush=True)
        el = time.time() - t_L
        eta = (time.time() - t_start) / L * (30 - L)
        print(f"  L={L:02d} done in {el:.0f}s | ETA {eta/60:.1f} min", flush=True)
        pd.DataFrame(scores).to_csv(SCORES_CSV, index=False)

    pd.DataFrame(scores).to_csv(SCORES_CSV, index=False)
    print(f"\nall done. total {(time.time()-t_start)/60:.1f} min -> {SCORES_CSV}", flush=True)


if __name__ == "__main__":
    main()
