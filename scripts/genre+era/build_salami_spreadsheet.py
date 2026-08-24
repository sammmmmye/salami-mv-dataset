#!/usr/bin/env python3
"""
SALAMI available-tracks spreadsheet builder.

Task 1: build an Excel file with salami_id / title / artist / era for every
        successfully downloaded track. Era is taken from the SALAMI metadata
        (year embedded in the Internet Archive index ALBUM field); if absent,
        the archive.org metadata API is queried for the recording date.
Task 2: add a `genre` column using the pretrained GTZAN audio-classification
        model (sanchit-gandhi/distilhubert-finetuned-gtzan) applied to each
        downloaded audio file.

Output:  D:\\DPhil\\3rd Year\\project 3\\salami_available_tracks.xlsx
Scripts: D:\\DPhil\\3rd Year\\project 3\\  (this file + genre_classifier.py)
"""
import csv
import json
import os
import re
import sys
import time
import urllib.request
import urllib.error

import openpyxl
from openpyxl.styles import Font, PatternFill

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = r"D:\DPhil\3rd Year\project 3"
AUDIO_DIR = os.path.join(PROJECT_ROOT, "data", "audio")
SALAMI_META = os.path.join(PROJECT_ROOT, "data", "salami", "metadata")
LOG_CSV = os.path.join(AUDIO_DIR, "salami_download_log.csv")
IA_INDEX = os.path.join(SALAMI_META, "id_index_internetarchive.csv")
OUT_XLSX = os.path.join(PROJECT_ROOT, "salami_available_tracks.xlsx")

UA = {"User-Agent": "Mozilla/5.0 (SALAMI-spreadsheet; research)"}


# ---------------------------------------------------------------------------
# Era extraction
# ---------------------------------------------------------------------------
def parse_year_from_text(text: str) -> int | None:
    """Extract a 4-digit year from free text (e.g. 'Live at X on 2005-07-27')."""
    m = re.search(r"\b(19[4-9]\d|20[0-2]\d)\b", text or "")
    return int(m.group(1)) if m else None


def year_from_archive_api(item_id: str) -> int | None:
    """Query archive.org metadata API for the item's recording date."""
    url = f"https://archive.org/metadata/{item_id}"
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=45) as resp:
            meta = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception:  # noqa: BLE001
        return None
    md = meta.get("metadata", {}) or {}
    # candidates: date, year, originaldate, addeddate
    for key in ("date", "year", "originaldate", "recordingdate"):
        val = md.get(key)
        if val:
            y = parse_year_from_text(str(val))
            if y:
                return y
    # also search in file metadata
    for f in meta.get("files", []) or []:
        y = parse_year_from_text(str(f.get("date", "")))
        if y:
            return y
    return None


# ---------------------------------------------------------------------------
# Build the spreadsheet (Task 1)
# ---------------------------------------------------------------------------
def build_era_spreadsheet() -> list[dict]:
    # Load download log (only successful downloads)
    downloaded = {}
    with open(LOG_CSV, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if row["status"] == "downloaded":
                downloaded[row["salami_id"]] = row

    # Load Internet Archive index (contains album/year info)
    ia_rows = {}
    with open(IA_INDEX, newline="", encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh):
            ia_rows[row["SONG_ID"]] = row

    # Build per-track records
    records = []
    missing_year = []
    for salami_id in sorted(downloaded, key=lambda x: int(x)):
        log_row = downloaded[salami_id]
        ia_row = ia_rows.get(salami_id, {})

        title = log_row.get("title", "") or ""
        artist = log_row.get("artist", "") or ""
        album = ia_row.get("ALBUM", "") or ""
        url = log_row.get("url", "") or ""

        # 1) year from metadata (album text)
        year = parse_year_from_text(album)
        year_source = "metadata (album)"

        # 2) fallback: archive.org API
        if year is None:
            m = re.match(r"https://(?:www\.)?archive\.org/download/([^/]+)", url)
            if m:
                year = year_from_archive_api(m.group(1))
                year_source = "archive.org API" if year else "not found"
                time.sleep(0.3)
            else:
                year_source = "no source"

        if year is None:
            missing_year.append(salami_id)

        era = f"{year}s" if year else "Unknown"

        records.append({
            "salami_id": salami_id,
            "title": title,
            "artist": artist,
            "year": year if year else "",
            "era": era,
            "year_source": year_source,
        })

    print(f"[task1] {len(records)} tracks; {len(missing_year)} without year: {missing_year[:10]}")
    return records


# ---------------------------------------------------------------------------
# Genre classification (Task 2)
# ---------------------------------------------------------------------------
def classify_genres(records: list[dict]) -> None:
    """Fill the genre column of each record by running the pretrained model."""
    import warnings
    warnings.filterwarnings("ignore")
    from transformers import pipeline

    print("[task2] loading distilhubert-finetuned-gtzan ...", flush=True)
    pipe = pipeline("audio-classification", model="sanchit-gandhi/distilhubert-finetuned-gtzan")

    # Pre-map salami_id -> saved file name from the log
    saved_map = {}
    with open(LOG_CSV, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if row["status"] == "downloaded":
                saved_map[row["salami_id"]] = row["saved_as"]

    done = 0
    for rec in records:
        sid = rec["salami_id"]
        path = os.path.join(AUDIO_DIR, saved_map.get(sid, ""))
        if not os.path.exists(path):
            rec["genre"] = "MISSING FILE"
            rec["genre_score"] = ""
        else:
            try:
                res = pipe(path)
                top = res[0]
                rec["genre"] = top["label"]
                rec["genre_score"] = round(float(top["score"]), 4)
            except Exception as e:  # noqa: BLE001
                rec["genre"] = f"ERROR: {type(e).__name__}"
                rec["genre_score"] = ""
        done += 1
        if done % 25 == 0 or done == len(records):
            print(f"[task2] {done}/{len(records)}", flush=True)


# ---------------------------------------------------------------------------
# Write the Excel (both tasks)
# ---------------------------------------------------------------------------
def write_excel(records: list[dict]) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Available Tracks"

    header = ["salami_id", "title", "artist", "year", "era", "year_source", "genre", "genre_score"]
    ws.append(header)
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill(start_color="D9D9D9", end_color="D9D9D9", fill_type="solid")

    for rec in records:
        ws.append([
            rec["salami_id"], rec["title"], rec["artist"], rec["year"],
            rec["era"], rec["year_source"], rec.get("genre", ""), rec.get("genre_score", ""),
        ])

    for idx, w in enumerate([10, 34, 26, 8, 10, 20, 12, 12], start=1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(idx)].width = w

    # Summary sheet
    ws2 = wb.create_sheet("Summary")
    ws2.append(["Total available tracks", len(records)])
    from collections import Counter
    era_cnt = Counter(r["era"] for r in records)
    for era, n in sorted(era_cnt.items()):
        ws2.append([f"  era {era}", n])
    if any(r.get("genre") for r in records):
        genre_cnt = Counter(r["genre"] for r in records)
        ws2.append(["Genre distribution:"])
        for g, n in sorted(genre_cnt.items(), key=lambda x: -x[1]):
            ws2.append([f"  {g}", n])
    for cell in ws2["A"]:
        cell.font = Font(bold=True)

    wb.save(OUT_XLSX)
    print(f"[done] spreadsheet saved: {OUT_XLSX}")


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    records = build_era_spreadsheet()
    if mode in ("all", "genre"):
        classify_genres(records)
    elif mode == "era":
        pass
    write_excel(records)


# ---------------------------------------------------------------------------
# Incremental genre classification: resumes from existing xlsx, processes only
# tracks without a genre, then rewrites the file. Safe to re-run after a crash.
# ---------------------------------------------------------------------------
def main_incremental() -> None:
    import warnings
    warnings.filterwarnings("ignore")
    from openpyxl import load_workbook

    wb = load_workbook(OUT_XLSX)
    ws = wb["Available Tracks"]
    header = [c.value for c in ws[1]]

    rows = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        rows.append(dict(zip(header, row)))

    from transformers import pipeline
    print("[task2] loading distilhubert-finetuned-gtzan ...", flush=True)
    pipe = pipeline("audio-classification", model="sanchit-gandhi/distilhubert-finetuned-gtzan")

    saved_map = {}
    with open(LOG_CSV, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if r["status"] == "downloaded":
                saved_map[r["salami_id"]] = r["saved_as"]

    todo = [r for r in rows if not r.get("genre")]
    print(f"[task2] {len(todo)} tracks to classify", flush=True)
    done = 0
    for rec in todo:
        sid = str(rec["salami_id"])
        path = os.path.join(AUDIO_DIR, saved_map.get(sid, ""))
        if not os.path.exists(path):
            rec["genre"] = "MISSING FILE"
            rec["genre_score"] = ""
        else:
            try:
                res = pipe(path)
                rec["genre"] = res[0]["label"]
                rec["genre_score"] = round(float(res[0]["score"]), 4)
            except Exception as e:  # noqa: BLE001
                rec["genre"] = f"ERROR: {type(e).__name__}"
                rec["genre_score"] = ""
        done += 1
        if done % 25 == 0 or done == len(todo):
            print(f"[task2] {done}/{len(todo)}", flush=True)
            # periodic save so a crash loses little
            for i, r in enumerate(rows, start=2):
                ws.cell(row=i, column=header.index("genre") + 1, value=r.get("genre"))
                ws.cell(row=i, column=header.index("genre_score") + 1, value=r.get("genre_score"))
            wb.save(OUT_XLSX)

    for i, r in enumerate(rows, start=2):
        ws.cell(row=i, column=header.index("genre") + 1, value=r.get("genre"))
        ws.cell(row=i, column=header.index("genre_score") + 1, value=r.get("genre_score"))
    wb.save(OUT_XLSX)
    print(f"[done] spreadsheet updated: {OUT_XLSX}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "incremental":
        main_incremental()
    else:
        main()
