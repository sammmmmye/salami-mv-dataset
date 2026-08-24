# DATA.md — Column Dictionary

## `data/merged.xlsx` (master table, one row per beat)

**Alignment rules.** The beat grid comes from `chord+tsdt_v2.xlsx` (librosa
beat tracking). Each beat is mapped to the bar that contains its `start_sec`
(bar boundaries coincide with beat boundaries by construction; the few beats
after a track's last complete bar are clamped to the last bar). Bar-level and
track-level labels are duplicated down to every beat of their bar/track.

Columns (detailed → coarse):

| Column | Level | Type | Values / meaning |
| --- | --- | --- | --- |
| `salami_id` | track | int | SALAMI 2.0 track id |
| `title`, `artist` | track | str | from SALAMI metadata |
| `beat` | beat | int | 1-based beat index within track |
| `bar` | bar | int | 1-based bar index within track (2–6 beats per bar) |
| `start_sec`, `end_sec` | beat | float | beat time span (seconds from audio start) |
| `chord_root` | beat | str | 12 pitch classes: C, C#, D, D#, E, F, F#, G, G#, A, A#, B |
| `chord_quality` | beat | str | major, minor, dim, aug, sus4, maj7, min7, dom7 |
| `tsdt` | beat | str | harmonic function: T, S, D, Other, T+D |
| `chord_score` | beat | float | chord-template match score, 0.47–0.98 |
| `dominant_mood` | bar | str | Calm, Delighted, Sad, Angry, or **Mixed** |
| `p_calm`, `p_delighted`, `p_sad`, `p_angry` | bar | float | vote shares of the 210-model mood ensemble (sum to 1) |
| `mixed` | bar | 0/1 | 1 if `dominant_mood == "Mixed"` (top-2 vote gap < 10%) |
| `key` | bar | str | 24 keys, e.g. "G", "Em", "F#m" (Krumhansl–Schmuckler, ±4-bar context) |
| `key_mode` | bar | str | major / minor |
| `tempo_class` | bar | int | 1=40–60, 2=60–76, 3=76–90, 4=90–110, 5=110–130, 6=130–160, 7=160–200 BPM; -1 = out of range (bpm > 200) |
| `bpm` | bar | float | **segment tempo**: 60/median inter-beat interval over the bar's tempo segment (68.2–214.3) |
| `tempo_seg` | bar | int | 1-based tempo-section id within track (piecewise-constant tempo) |
| `tempo_change` | bar | 0/1 | 1 at the first bar of every tempo section after the first |
| `h_vocal` … `h_electronic` | bar | 0/1 | PANNs CNN14 family flags: h_vocal, h_speech, h_strings, h_brass, h_woodwinds, h_percussion, h_keyboards, h_plucked, h_electronic (threshold 0.1) |
| `year` | track | int | release year (1976–2010, from SALAMI/AllMusic metadata) |
| `era` | track | str | decade label, e.g. "2005s", "1990s" |
| `genre` | track | str | 10 GTZAN classes: rock, blues, classical, hiphop, jazz, country, disco, metal, pop, reggae |

## The dimension files

| File | Rows | Key columns beyond the above |
| --- | --- | --- |
| `chord+tsdt_v2.xlsx` | 307,380 | `beat`, `chord_root`, `chord_quality`, `tsdt`, `key` (per-beat reference), `chord_score` |
| `chord+tsdt_v1.xlsx` | 307,380 | same schema as v2 (plain template matching — see README) |
| `key+tempo.xlsx` | 80,909 | `bar`, `key`, `key_mode`, `tempo_class`, `bpm`, `tempo_seg`, `tempo_change` (+ workbook sheets `Summary`, `TempoSegments`) |
| `mood.xlsx` | 80,909 | `bar`, `dominant_mood`, `p_*`, `mixed` |
| `vocal+instrument.xlsx` | 80,909 | `bar`, `h_*` |
| `genre+era.xlsx` | 464 | `year`, `era`, `genre` (+ provenance columns `year_source`, `genre_score` if present in your copy) |

## Notes

- `tempo_class = -1` occurs for 0.5% of bars (fast live tracks above 200 BPM).
- Beats per bar are 2–6 (meter inferred per track); most common are 4, 3, 5, 2, 6.
- The mood `p_*` columns are preferred over `dominant_mood` for quantitative
  analysis (the ensemble under-uses Angry: mean shares ≈ Calm 0.39,
  Sad 0.38, Delighted 0.16, Angry 0.08).
