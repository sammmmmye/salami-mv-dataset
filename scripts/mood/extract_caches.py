"""
Parallel, resume-aware frame-cache extraction for the mood pipeline.

Usage:
    python extract_caches.py <src_dir> <cache_dir> [n_workers] [pattern]

Writes one .npz per audio file into cache_dir (skips existing files, so an
interrupted run can simply be re-launched).
"""
import os
import sys
import glob
import multiprocessing as mp

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feat_lib as fl


def _extract_one(arg):
    path, out = arg
    if os.path.exists(out):
        return (os.path.basename(path), "skip")
    try:
        c = fl.extract_cache(path)
        np.savez_compressed(
            out,
            frames=c["frames"],
            tg=c["tg"],
            bpm=c["bpm"],
            dur=np.float32(c["dur"]),
        )
        return (os.path.basename(path), "ok")
    except Exception as e:  # noqa: BLE001 - record and keep going
        return (os.path.basename(path), f"FAIL {type(e).__name__}: {e}")


def extract_all(src_dir, cache_dir, n_workers=8, pattern="*.mp3"):
    os.makedirs(cache_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(src_dir, pattern)))
    if not files:
        files = sorted(glob.glob(os.path.join(src_dir, "**", pattern), recursive=True))
    tasks = [
        (f, os.path.join(cache_dir, os.path.splitext(os.path.basename(f))[0] + ".npz"))
        for f in files
    ]
    todo = [t for t in tasks if not os.path.exists(t[1])]
    print(f"[extract] {len(tasks)} files, {len(todo)} to do", flush=True)
    n_ok = n_skip = n_fail = 0
    fails = []
    if todo:
        with mp.Pool(n_workers) as pool:
            for name, status in pool.imap_unordered(_extract_one, todo, chunksize=4):
                if status == "ok":
                    n_ok += 1
                elif status == "skip":
                    n_skip += 1
                else:
                    n_fail += 1
                    fails.append((name, status))
    n_skip += sum(1 for t in tasks if os.path.exists(t[1])) - n_ok
    print(f"[extract] done: ok={n_ok} skip={n_skip} fail={n_fail}", flush=True)
    for name, status in fails:
        print(f"  FAIL {name}: {status}", flush=True)
    return fails


def main():
    src = sys.argv[1]
    cache = sys.argv[2]
    n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    pattern = sys.argv[4] if len(sys.argv) > 4 else "*.mp3"
    extract_all(src, cache, n_workers=n_workers, pattern=pattern)


if __name__ == "__main__":
    main()
