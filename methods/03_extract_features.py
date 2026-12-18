# -*- coding: utf-8 -*-
"""Region-day predictors and three-day CEA input sequences.

Liu S.W.
"""

# ==================== CONFIG ====================
from pathlib import Path

ARCHIVE = Path("output/archive")
OUTPUT = Path("output/features")
# 论文中用 2011 年之前非零结构评分的 2/3 分位数确定分档阈值。
GRADE_CUTOFF = 0.10463169734441341
# ================================================

import argparse
import json
import numpy as np
import pandas as pd

from patch_library import read_csv
from survey_forecast import graph_features, read_samples
from disk_magnetic_features import day_features
from disk_forecast_models import prepare_frame
from cea_features import review_features, samples_for
from survey_connected import ephemerides
from ast import literal_eval

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--archive", type=Path, default=ARCHIVE)
parser.add_argument("--output", type=Path, default=OUTPUT)
parser.add_argument("--fit-grade-cutoff", action="store_true", help="Fit the grade cutoff using pre-2011 region-days.")
args = parser.parse_args()
root, output = args.archive, args.output
issue = root / "issue_time"
manifest = json.loads((issue / "archive.json").read_text(encoding="utf-8"))
if manifest["uses_future_frames"]:
    raise ValueError("Forecast features must use the issue-time archive.")
output.mkdir(parents=True, exist_ok=True)
sources = {row["date"]: row for row in read_csv(root / "daily_index.csv")}

# 当日及过去的磁极图；耀斑标签和历史都读取原始 SWPC 事件时间。
_, observations = read_samples(sources, output, noaa_dir=issue, own_dir=root / "own",
                               archive_version=manifest["association_version"], write_own_index=False)
base = graph_features(observations, output)
base_path = output / "base_samples.csv"
contact_path = output / "interface_features.csv"
base.to_csv(base_path, index=False)
requests = base[["patch_id", "date", "bbox"]].copy()
requests["bbox"] = requests["bbox"].map(str)
contacts = [item for date, rows in requests.groupby("date")
            for item in day_features((date, rows.to_dict("records")), archive=issue)]
pd.DataFrame(contacts).to_csv(contact_path, index=False)

frame, fields, _ = prepare_frame(base_path, contact_path)
frame["bbox"] = frame["bbox"].map(literal_eval)
review_features(frame)
cutoff = GRADE_CUTOFF
if args.fit_grade_cutoff:
    eligible = frame["year"].lt(2011) & frame["usable_view"] & frame["structure_index"].gt(0)
    if not eligible.any():
        raise ValueError("Pre-2011 observations are required to fit the grade cutoff.")
    cutoff = float(frame.loc[eligible, "structure_index"].quantile(2 / 3))
frame["grade"] = np.select([frame["structure_index"].eq(0), frame["structure_index"].ge(cutoff)], [0, 2], default=1)
frame["structure_grade"] = frame["grade"]

# CEA 图像输入以发报日磁中心为参考，只取此前两日和当天。
geometry = ephemerides(sorted(set(frame["date"])))
pixels = output / "g2_images.npy"
meta = samples_for(frame, geometry, pixels, issue)
archive = frame.merge(meta, on="patch_id", how="left", validate="one_to_one")
feature_names = [*fields["structure_history"], "concentration"]
columns = list(dict.fromkeys(["patch_id", "date", "noaa", "sensor", "year", "y24", "usable_view",
                              "srs_mu", "grade", "structure_index", "interface_review", "nearby_strong_poles",
                              "concentration", "tensor_index", "field_mm", "history_frames", "input_dates",
                              *feature_names]))
archive[columns].to_csv(output / "region_features.csv", index=False)
spec = {"grade_threshold": cutoff, "features": feature_names, "tensor_rows": len(meta),
        "tensor_channels": ["gray", "member", "valid"], "days_before_issue": [2, 1, 0],
        "source": manifest}
(output / "feature_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
print(f"Saved {len(archive)} region-days, {len(feature_names)} predictors, {len(meta)} image sequences.")
