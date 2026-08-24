# Multivariate Music Label Dataset

Automatic multi-dimensional re-labelling of **464 tracks** from the
[SALAMI 2.0](https://ddmal.music.mcgill.ca/research/SALAMI/) Internet Archive
subset. Each track is labelled along six dimensions — genre & era, key &
tempo, chords & TSDT (tonic/subdominant/dominant), mood, and vocal/
instrument presence — and all dimensions are joined into a single
**beat-level master table** (`data/merged.xlsx`).

## Contents

| File | Granularity | Rows | Description |
| --- | --- | --- | --- |
| `data/merged.xlsx` | **beat** | 307,380 | master table, all dimensions joined (see DATA.md) |
| `data/chord+tsdt_v2.xlsx` | beat | 307,380 | chord root/quality per beat + TSDT function (two-level detection) |
| `data/chord+tsdt_v1.xlsx` | beat | 307,380 | chord labels v1 (plain template matching, reference variant) |
| `data/key+tempo.xlsx` | bar | 80,909 | key (Krumhansl–Schmuckler, ±4-bar context), segmented tempo |
| `data/mood.xlsx` | bar | 80,909 | 4-class mood (Calm/Delighted/Sad/Angry) + vote distributions |
| `data/vocal+instrument.xlsx` | bar | 80,909 | PANNs CNN14 family probabilities (thresholded 0/1) |
| `data/genre+era.xlsx` | track | 464 | era + genre per track |
| `scripts/` | — | — | all build scripts, one folder per dimension |
| `docs/mood_pipeline.md` | — | — | detailed design notes for the mood classifier |

## Quick start

```python
import pandas as pd
df = pd.read_excel("data/merged.xlsx")          # one row per beat
track = df[df["salami_id"] == 1000]             # one track
bar_5 = track[track["bar"] == 5]                # one bar (all its beats)
```

Join keys: `salami_id` (track), `bar` (bar-level files, 1-based within track),
`beat` (beat-level files, 1-based within track). In `merged.xlsx` every beat
carries its bar's labels and its track's labels (duplicated down).

Full column dictionary: **[DATA.md](DATA.md)**.

## Method summary

| Dimension | Method | Notes |
| --- | --- | --- |
| Beat grid / bars | librosa beat tracking + onset-accent meter inference (2–6 beats/bar) | madmom unavailable on the build machine; librosa used as the public alternative |
| Key | Krumhansl–Schmuckler on chroma, **±4-bar context window** per bar | stabilises single-bar key flips |
| Tempo | **changepoint segmentation** of the per-bar tempo series (recursive binary split; min 8 bars, ≥ 8 BPM median difference) → piecewise-constant segment tempo; `tempo_seg` + `tempo_change` columns | per-bar tempo is dominated by beat-grid quantisation noise (verified: 100% of values on the half-frame grid); segment tempo is stable (within-track std 4.5 → 0.6 BPM); 82/464 tracks show genuine tempo variation |
| Chords | chroma template matching per beat; v2 = two-level detection (triad first, 7th upgrade only when 7th energy ≥ 35% of chord energy) | v1 kept as reference (maj7-heavy bias) |
| TSDT | derived from chord root + quality + key (T = degrees 1/3/6, S = 2/4, D = 5/7; minor-3 special case → "T+D") | |
| Mood | 4-class classifier (Calm/Delighted/Sad/Angry): **210-model ensemble** = 7 algorithms × 30 window lengths (1–30 s), trained on the Panda TAFFC 4Q dataset (900 clips, Q1–Q4 Russell quadrants), clip-level hold-out accuracy 0.528 (baseline 0.25) | per-bar votes: window [bar_start, bar_start+L); `dominant_mood` = argmax of 210 votes; **Mixed** when the top-2 share gap < 10% |
| Vocal / instruments | PANNs CNN14 (AudioSet tagging) on ±3-bar context windows → 9 families (vocal, speech, strings, brass, woodwinds, percussion, keyboards, plucked, electronic), threshold 0.1 | |
| Genre / era | era from SALAMI metadata + archive.org; genre via HF `sanchit-gandhi/distilhubert-finetuned-gtzan` (10 GTZAN classes) | |

## Reproducibility

- Python 3.14.5; librosa 1.0.0, scikit-learn 1.9.0, xgboost 3.4.1,
  lightgbm 4.7.0, pandas 3.0.5, joblib, openpyxl, soundfile;
  PANNs CNN14 weights (`Cnn14_mAP=0.431.pth`, Zenodo); torch 2.12 (cpu).
- Build order: `genre+era` → `key+tempo` → `chord+tsdt` → `vocal+instrument`
  → `mood` → `merged`.
- **Caveat:** the scripts hard-code absolute paths of the original machine
  (`ROOT = r"D:\DPhil\3rd Year\project 3"`); adjust `ROOT` and the audio
  directory before re-running. Audio files are **not** part of this release
  (see below).

## License & provenance

- **This dataset** (all labels, tables and scripts): **CC BY 4.0**
  (see [LICENSE](LICENSE)).
- **SALAMI annotations** are CC0 (public domain); we kindly ask you to cite
  the SALAMI paper (below) when publishing work based on this data.
- **Audio is not included.** SALAMI's terms prohibit redistributing the audio;
  matching audio is available via the
  [SALAMI matching project](https://github.com/jblsmith/matching-salami) /
  Internet Archive.
- The mood classifier was **trained on the Panda TAFFC dataset**
  (Panda, Malheiro & Paiva, IEEE TAFFC 2018; mir.dei.uc.pt) — that dataset is
  **not redistributed** here, only our model predictions.
- Genre labels use the HF model `sanchit-gandhi/distilhubert-finetuned-gtzan`
  (GTZAN genre taxonomy).

### Citation

```bibtex
@dataset{ye_2026_22074918,
  author       = {Ye, Zelin and
                  Chen, Min},
  title        = {Multivariate Music Label Dataset},
  month        = aug,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {v1.0.1},
  doi          = {10.5281/zenodo.22074918},
  url          = {https://doi.org/10.5281/zenodo.22074918},
}

@inproceedings{smith2011salami,
  author    = {Smith, Jordan B. L. and Burgoyne, J. Ashley and Fujinaga, Ichiro
               and De Roure, David and Downie, J. Stephen},
  title     = {Design and creation of a large-scale database of structural annotations},
  booktitle = {Proceedings of the International Society for Music Information Retrieval Conference},
  year      = {2011},
  pages     = {555--560}
}
```

## Contact

<Zelin Ye / University of Oxford / zelin.ye@linacre.ox.ac.uk>
