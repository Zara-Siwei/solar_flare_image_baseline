# -*- coding: utf-8 -*-
"""Multi-threshold regional probabilities and east-limb return estimates.

Liu S.W.
"""

# ==================== CONFIG ====================
from pathlib import Path

FEATURES = Path("output/features")
SEVERITY = Path("output/forecast_severity")
OUTPUT = Path("output/product")
# ================================================

import argparse
import json
import numpy as np
import pandas as pd

from return_risk import return_warnings

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--features", type=Path, default=FEATURES)
parser.add_argument("--severity", type=Path, default=SEVERITY)
parser.add_argument("--output", type=Path, default=OUTPUT)
args = parser.parse_args()
output = args.output
output.mkdir(parents=True, exist_ok=True)
probabilities = pd.read_csv(args.severity / "predictions.csv", dtype={"date": str, "noaa": str})
specialist = args.severity / "x_specialist"
if (specialist / "settings.json").is_file():
    selected = json.loads((specialist / "settings.json").read_text(encoding="utf-8"))["selected"]
    for hours in (24, 48):
        values = pd.read_csv(specialist / f"x_predictions_{hours}h.csv").set_index("patch_id")
        score = probabilities["patch_id"].map(values[selected])
        column = f"p{hours}_X1+"
        probabilities[column] = np.minimum(score.fillna(probabilities[column]), probabilities[f"p{hours}_M1+"])
    probabilities["p48_X1+"] = np.maximum(probabilities["p48_X1+"], probabilities["p24_X1+"])

# M+ 概率作为回转活动区的上一观测周期威胁参考。
fields = ["patch_id", "magnetic_carrington_lon_deg", "magnetic_latitude_deg"]
geometry = pd.read_csv(args.features / "base_samples.csv", usecols=fields)
product = probabilities.merge(geometry, on="patch_id", how="left", validate="one_to_one")
views = product.rename(columns={"p24_M1+": "p24", "p48_M1+": "p48"})
warnings = return_warnings(views, sorted(views["date"].unique()))
product.to_csv(output / "regional_probabilities.csv", index=False)
rows = [item for daily in warnings.values() for item in daily]
pd.DataFrame(rows, columns=list(rows[0]) if rows else ["date", "prior_noaa", "eta_hours"]).to_csv(
    output / "return_warnings.csv", index=False)
print(f"Saved {len(product)} forecasts and {len(rows)} possible return warnings.")
