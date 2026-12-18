# -*- coding: utf-8 -*-
"""Quality screening, magnetic-core segmentation and temporal NOAA association.

Liu S.W.
"""

# ==================== CONFIG ====================
from pathlib import Path

INPUT = Path("data/magnetograms")
OUTPUT = Path("output/archive")
START = "19960101"
END = "20991231"
# ================================================

import argparse
from collections import defaultdict
from datetime import datetime
import json

from archive_refinement import CAUSAL_VERSION, RETROSPECTIVE_VERSION, CONTEXT_DAYS, refine_sequence
from patch_library import load_srs, read_csv, write_csv
from research_config import SRS_CSV, QC_OVERRIDE_CSV, WINDOW_WARMUP_DAYS
from survey_connected import build_catalog_sequences, day_number
from survey_crowding import CROWDED_VERSION
from survey_masks import build_day
from survey_quality import DATE_PATTERN, prefer_hmi, quality_row


def scan_images(root, excluded):
    inventory = []
    for sensor in ("HMI", "MDI"):
        for path in sorted((root / sensor).rglob("*")):
            if path.suffix.lower() not in (".jpg", ".jpeg"):
                continue
            match = DATE_PATTERN.search(path.name)
            if match:
                date = match[0]
                datetime.strptime(date, "%Y%m%d")
                inventory.append(quality_row((date, sensor, path.as_posix()), excluded))
    return inventory


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--images", type=Path, default=INPUT)
parser.add_argument("--output", type=Path, default=OUTPUT)
parser.add_argument("--srs", type=Path, default=Path(SRS_CSV))
parser.add_argument("--start", default=START, help="YYYYMMDD")
parser.add_argument("--end", default=END, help="YYYYMMDD")
args = parser.parse_args()
root = args.output
if root.exists() and any(root.iterdir()):
    raise SystemExit(f"{root} already contains an archive. Choose another --output directory.")
root.mkdir(parents=True, exist_ok=True)
exclusions = Path(QC_OVERRIDE_CSV)
excluded = {(r["date"], r["sensor"]): r["reason"] for r in read_csv(exclusions)} if exclusions.is_file() else {}
quality = scan_images(args.images, excluded)
index = prefer_hmi(quality)
dates = sorted(index)
targets = [day for day in dates if args.start <= day <= args.end]
if not targets:
    raise SystemExit("No usable images in the requested interval.")
write_csv(root / "quality.csv", quality, ["date", "sensor", "path", "quality"])

# 按年月日顺序准备磁核。预热区间用于建立此前的磁核关联历史。
numbers = {day: day_number(day) for day in dates}
buckets = defaultdict(list)
for day in targets:
    buckets[day[:4]].append(day)
catalog = load_srs(args.srs)
context_days = CONTEXT_DAYS
required, plans = set(), []
for requested in buckets.values():
    start, end = numbers[requested[0]], numbers[requested[-1]]
    context = [day for day in dates if start - context_days <= numbers[day] <= end + context_days]
    warm = [day for day in dates if start - context_days - WINDOW_WARMUP_DAYS <= numbers[day] <= end + context_days]
    required.update(warm)
    plans.append((requested, context, warm))

for i, day in enumerate(sorted(required), 1):
    build_day(index[day], root / "own")
    print(f"Magnetic cores {i}/{len(required)}: {day}", flush=True)

# 初次归属只读取当天和过去的观测；连通主体与 NOAA 区域在同一步生成。
rows = []
for requested, context, warm in plans:
    plan = [(set(context), catalog, root / "initial_noaa", CROWDED_VERSION, True)]
    build_catalog_sequences(warm, plan, root / "body", root / "own", force_body=True)
    rows.extend(refine_sequence(context, requested, index, root))
    print(f"NOAA association: {len(rows)}/{len(targets)} days", flush=True)
write_csv(root / "daily_index.csv", rows, ["date", "sensor", "path", "matched_noaa", "matched_causal"])
for name, version, future in (("retrospective", RETROSPECTIVE_VERSION, True),
                              ("issue_time", CAUSAL_VERSION, False)):
    manifest = {"association_version": version, "uses_future_frames": future, "days": len(rows)}
    directory = root / name
    directory.mkdir(exist_ok=True)
    (directory / "archive.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("Archive saved:", root)
