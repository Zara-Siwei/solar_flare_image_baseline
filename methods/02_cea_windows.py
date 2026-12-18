# -*- coding: utf-8 -*-
"""Fixed CEA windows for retrospective NOAA tracks.

Liu S.W.
"""

# ==================== CONFIG ====================
from pathlib import Path

ARCHIVE = Path("output/archive")
# ================================================

import argparse
from collections import defaultdict
from cea_windows import footprint, consecutive_segments, gap_audit, windows
from survey_connected import ephemerides
from survey_masks import date_folder
from patch_library import read_csv, write_csv

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--archive", type=Path, default=ARCHIVE)
args = parser.parse_args()
root = args.archive
entries = sorted(read_csv(root / "daily_index.csv"), key=lambda item: item["date"])
views = ephemerides([row["date"] for row in entries])
regions = defaultdict(list)
for row in entries:
    day = row["date"]
    if int(row["matched_noaa"]):
        for item in footprint(day, date_folder(root / "retrospective", day), views[day]):
            regions[item["noaa"]].append(item)
breaks = []
review_gaps = gap_audit(root, root / "own", views, breaks)
table = [record for series in regions.values()
         for segment in consecutive_segments(series, views, review_gaps)
         for record in windows(segment, views)]
table.sort(key=lambda item: (item["date"], int(item["noaa"])))
assert len(table) == sum(int(row["matched_noaa"]) for row in entries)
write_csv(root / "cea_windows.csv", table, ["date", "noaa", "track"])
print(f"Saved {len(table)} region-day CEA windows.")
