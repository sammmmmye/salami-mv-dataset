import os

import numpy as np
import librosa
from librosa.feature.rhythm import tempo_frequencies

SR = 22050
HOP = 1024
ENV_HOP = 512
TG_DOWNSAMPLE = 5
TG_WIN = 384
N_MFCC = 20
TG_MIN_BPM, TG_MAX_BPM = 20.0, 300.0

N_FRAME_FEAT = N_MFCC + 6                    # 26
N_TG_CROP = None                             # set at import time
FEAT_DIM = None                              # set at import time

QUADRANT_TO_MOOD = {"Q1": "Delighted", "Q2": "Angry", "Q3": "Sad", "Q4": "Calm"}
MOODS = ["Calm", "Delighted", "Sad", "Angry"]
MOOD_TO_INDEX = {m: i for i, m in enumerate(MOODS)}

_BPM_AXIS = None
_BPM_IDX = None


def _init():
    global N_TG_CROP, FEAT_DIM, _BPM_AXIS, _BPM_IDX
    _BPM_AXIS = tempo_frequencies(
        n_bins=TG_WIN, hop_length=ENV_HOP, sr=SR)
    _BPM_IDX = np.where((_BPM_AXIS >= TG_MIN_BPM) & (_BPM_AXIS <= TG_MAX_BPM))[0]
    N_TG_CROP = len(_BPM_IDX)
    FEAT_DIM = 2 * N_FRAME_FEAT + N_TG_CROP + 1


_init()


def feature_names():
    names = []
    for stat in ("mean", "std"):
        for i in range(N_MFCC):
            names.append(f"mfcc{i}_{stat}")
        for f in ("rms", "centroid", "bandwidth", "rolloff", "flatness", "zcr"):
            names.append(f"{f}_{stat}")
    for i in range(N_TG_CROP):
        names.append(f"tempogram_bin{i}")
    names.append("tempo_bpm")
    return names


def extract_cache(path):
    y, sr = librosa.load(path, sr=SR, mono=True)
    y = np.ascontiguousarray(y, dtype=np.float32)
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=HOP)).astype(np.float32)
    Sp = (S ** 2).astype(np.float32)
    mfcc = librosa.feature.mfcc(S=Sp, sr=sr, n_mfcc=N_MFCC, hop_length=HOP)
    rms = librosa.feature.rms(S=S, hop_length=HOP)
    cent = librosa.feature.spectral_centroid(S=Sp, sr=sr, hop_length=HOP)
    bw = librosa.feature.spectral_bandwidth(S=Sp, sr=sr, hop_length=HOP)
    roll = librosa.feature.spectral_rolloff(S=Sp, sr=sr, hop_length=HOP)
    flat = librosa.feature.spectral_flatness(S=Sp, hop_length=HOP)
    zcr = librosa.feature.zero_crossing_rate(y=y, hop_length=HOP)
    frames = np.vstack([mfcc, rms, cent, bw, roll, flat, zcr]).T.astype(np.float32)

    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=ENV_HOP)
    tg_full = librosa.feature.tempogram(onset_envelope=env, sr=sr,
                                        hop_length=ENV_HOP, win_length=TG_WIN)
    tg_full = np.asarray(tg_full, dtype=np.float32)
    tg = tg_full[_BPM_IDX, ::TG_DOWNSAMPLE].T                    # (T_tg, 121)
    return {"frames": frames, "tg": tg, "bpm": _BPM_AXIS[_BPM_IDX].astype(np.float32),
            "dur": float(len(y) / sr)}


def window_vector(cache, t0, L):
    i0 = int(round(t0 * SR / HOP))
    i1 = int(round((t0 + L) * SR / HOP))
    nf = cache["frames"].shape[0]
    if i1 <= i0 or i0 >= nf:
        return None
    i1 = min(i1, nf)
    fr = cache["frames"][i0:i1]
    mean = fr.mean(axis=0)
    std = fr.std(axis=0)

    j0 = int(round(t0 * SR / ENV_HOP)) // TG_DOWNSAMPLE
    j1 = int(round((t0 + L) * SR / ENV_HOP)) // TG_DOWNSAMPLE
    nt = cache["tg"].shape[0]
    if j1 <= j0 or j0 >= nt:
        tg_mean = np.zeros(N_TG_CROP, dtype=np.float32)
    else:
        tg_mean = cache["tg"][j0:min(j1, nt)].mean(axis=0)
    tempo = float(cache["bpm"][int(np.argmax(tg_mean))])
    return np.concatenate([mean, std, tg_mean, np.array([tempo], dtype=np.float32)])
