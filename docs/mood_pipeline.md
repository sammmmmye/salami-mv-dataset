# Mood dimension — 4-class mood classifier (Calm / Delighted / Sad / Angry)

Builds `mood.xlsx` (**one row per bar**, synchronized with `key+tempo.xlsx` and
`vocal+instrument.xlsx` — also per-bar) by applying a 210-model ensemble
(7 algorithms × 30 segment lengths) trained on the **4Q / Panda TAFFC** dataset.

## Data

| Set | Source | Content |
| --- | --- | --- |
| Training | `data\4Q\MER Audio` | 900 × ~30 s clips, 225 per Russell quadrant (Q1–Q4), mp3 |
| Labels | `panda_dataset_taffc_annotations.csv` + `_metadata.csv` | Song → Quadrant (100% consistent); mood tags per clip |
| Target | `data\audio` (SALAMI 2.0 IA subset) | 464 tracks → 80,909 bars (bar grid from `key+tempo.xlsx`) |

Quadrant → mood mapping (verified against the clips' own mood tags):

| Quadrant | Russell | Mood |
| --- | --- | --- |
| Q1 | high valence / high arousal | Delighted (Cheerful, Happy, Joyous, Lively…) |
| Q2 | low valence / high arousal | Angry (Hostile, Menacing, Fierce…) |
| Q3 | low valence / low arousal | Sad (Bleak, Melancholy, Angst-Ridden…) |
| Q4 | high valence / low arousal | Calm (Calm/Peaceful, Relaxed, Soothing…) |

The precomputed TAFFC feature matrices (`data\4Q\MER Features\*.csv`,
~1700 dims) are **per-clip only** — they cannot label short segments — so
segment features are extracted ourselves with librosa (task 2 of the plan).

## Features (librosa, per window of length L)

Each window `[t0, t0+L)` s becomes a **174-dim vector**:

| Group | Features | Dims |
| --- | --- | --- |
| Timbral (frame-level, hop 46 ms) | MFCC(20), RMS, spectral centroid, spectral bandwidth, spectral rolloff, spectral flatness, zero-crossing rate | 26 × {mean, std} = 52 |
| Tempogram | autocorrelation tempogram, cropped to [20, 300] BPM (121 bins), mean over window | 121 |
| Tempo | BPM at the argmax of the pooled tempogram | 1 |

Audio is decoded **once per track** (`mood/cache_4q`, `mood/cache_salami`);
frame features + tempogram are cached and every window length reuses them.
Tempogram frames carry ~8.9 s autocorrelation context (±4.5 s even for L=1;
deliberate, identical in train and inference).

## Models — 7 algorithms × 30 lengths = 210

| Slot | Algorithm | Implementation | mean val acc |
| --- | --- | --- | --- |
| 1 | Decision tree | sklearn `DecisionTreeClassifier` | 0.468 |
| 2 | Random forest | sklearn `RandomForestClassifier(n=200)` | 0.545 |
| 3 | AdaBoost | sklearn `AdaBoostClassifier(200 × depth-3 stumps)` | 0.526 |
| 4 | Bagging tree | sklearn `BaggingClassifier(100 × full trees)` | 0.535 |
| 5 | XGBoost | `XGBClassifier(300, early stop 25)` | **0.548** |
| 6 | GBDT | **LightGBM** `LGBMClassifier(300, early stop 25)` — a GBDT; sklearn's `GradientBoostingClassifier` would be ~50× slower | 0.544 |
| 7 | ~~gcForest~~ → **ExtraTrees** | `deep-forest` has no PyPI wheel and no git on this machine; even installed, its cascade (4 forests × 5-fold stacking/layer) is not tractable for 30 lengths. Replaced (per instruction) with `ExtraTreesClassifier(n=200)` | 0.528 |

Training per length L (1…30 s): windows with stride 1 s from the 900 clips
(405,257 windows total), **clip-level stratified 80/20 split** (seed 42 — no
clip in both train and val). Hold-out val accuracy rises with window length
(0.51 at L=1 → 0.55 at L≈25), overall mean **0.528 vs 0.25 majority baseline**.

## Inference → mood.xlsx (bar level)

Mood is a slow-varying label, so per-bar granularity was chosen (per user
decision) to synchronize with the per-bar spreadsheets. For every bar, the
210 models vote on windows `[t_bar, t_bar+L)`, L=1..30 (clipped at track end),
where `t_bar` = the bar's `start_sec` from key+tempo.xlsx → **210 votes/bar**.

Columns: `salami_id, title, artist, bar, start_sec, end_sec, dominant_mood,
p_calm, p_delighted, p_sad, p_angry, mixed`

- `dominant_mood` = argmax of the 4 vote shares; **`Mixed`** when the top-2
  share gap < 10 % of votes (task 4): `(v1 − v2)/210 < 0.10`
- `p_*` = vote shares of the 210 models; `mixed` = 1 if label is Mixed

Result: 80,909 rows, 464 tracks; 100 % of bars join key+tempo.xlsx with
identical start/end times. Dominant label mix: Calm 35 %, Sad 34 %,
Delighted 13 %, Mixed 12 %, Angry 6 %.

## Artifacts

| Path | Content |
| --- | --- |
| `mood.xlsx` | final per-bar mood labels + vote distributions |
| `mood\feat_lib.py` | feature extraction (shared) |
| `mood\extract_caches.py` | parallel, resume-aware frame-cache extraction |
| `mood\build_4q_windows.py` | 4Q caches → per-length window matrices + split |
| `mood\train_models.py` | trains the 210 models (resume-aware) |
| `mood\predict_salami.py` | applies models at bar anchors → `mood.xlsx` (resume-aware) |
| `mood\windows\L01…L30.npz` | window matrices + clip_id/t0/y; `split.npz`, `manifest.csv` |
| `mood\models\*.joblib` | 210 trained models |
| `mood\model_scores.csv` | val accuracy / macro-F1 / per-class F1 per (L, algo) |
| `mood\votes_bars_checkpoint.npz` | raw per-bar vote counts (4 moods) per track |
| `mood\cache_4q`, `mood\cache_salami` | per-track frame caches (reusable) |

## Known limitations (thesis notes)

- **Calm/Sad bias**: mean vote shares on SALAMI are Calm 0.39 / Sad 0.38 /
  Delighted 0.16 / Angry 0.08 — the classifier under-uses Angry (and, to a
  lesser extent, Delighted) relative to the 0.25 prior. Likely a mix of the
  Panda clips' tag distribution and SALAMI's acoustic jam-band-heavy content.
  For downstream analyses, use the p_* columns, not just the argmax.
- 4Q clips are AllMusic samples (~30 s), mostly pre-2008 Western pop/rock.
- The 7th algorithm is ExtraTrees, not gcForest (unavailable on py3.14).
- Tempogram context ±4.5 s means short windows still carry tempo info.
- L=29/30 training sets are small (≤ ~1,400 windows) — weak but contribute
  14/210 votes.
- Training windows start at integer seconds; inference anchors at bar starts
  (arbitrary offsets) — statistically equivalent at 46 ms frame resolution.
- This box has 16 GB RAM / no pagefile: prediction uses a thread pool with one
  length's models in memory (no multiprocessing duplication) and checkpoints
  after every length.
