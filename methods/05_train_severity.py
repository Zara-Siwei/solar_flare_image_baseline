# -*- coding: utf-8 -*-
"""Nested C5+, M1+, X1+ forecasts at 24 and 48 hr.

Liu S.W.
"""

# ==================== CONFIG ====================
import os
from pathlib import Path

BASELINE = Path("output/features")
OUTPUT = Path("output/forecast_severity")
TARGETS = (("C5+", 5.0), ("M1+", 10.0), ("X1+", 100.0))
X_FIELDS = ("log_los_flux", "structure_index", "log_near_interface_flux", "strong_polarity_balance",
            "prior_M_1d", "prior_M_7d", "prior_C_3d", "magnetic_center_mu")
EXTRA_FIELDS = ("recent_peak_flux", "regional_peak_age", "recent_peak_decay", "disk_M_27d")
MAX_ITER = 100
TREE_LEAVES = 15
MIN_LEAF = 30
TREE_L2 = 3.0
LEARNING_RATE = 0.07
X_REGULARIZATION = 0.30
RECENT_DAYS = 7
FLARE_MEMORY_HOURS = 24
SOLAR_PHASE_DAYS = 27
CALIBRATION_CLIP = 1e-6
EXTRA_X_ALERT_BUDGETS = (0.01, 0.03, 0.05)
for option in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[option] = "3"
# ================================================

from datetime import datetime, timedelta
import json
import argparse
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from disk_forecast_config import BOOTSTRAP_DRAWS, CALIBRATION_BLOCKS, HORIZONS, PEAK_DELAY_MINUTES
from disk_forecast_models import fpr_threshold, prepare_frame
from flare_experiment import label_interval, load_flare_events
from forecast_verification import binary_scores
from research_config import FLARE_CSV, RANDOM_SEED, TEST_YEAR


def peak_flux(event):
    order, number = event["strength"]
    # 以 C1.0 为单位，保留 C5.0 等边界记录的精确比较。
    return number * 10.0 ** (order - 2)


def build_labels(frame, catalog, days):
    for name, threshold in TARGETS:
        book = {}
        for noaa, (_, events) in catalog.items():
            selected = [event for event in events if peak_flux(event) >= threshold]
            book[noaa] = ([event["onset"] for event in selected], selected)
        for hours in HORIZONS:
            width = timedelta(hours=hours)
            labels = [label_interval(book, days, noaa, when, when + width)[0]
                      for noaa, when in zip(frame["noaa"], frame["issue_utc"])]
            frame[f"y{hours}_{name}"] = pd.to_numeric(pd.Series(labels, index=frame.index), errors="coerce")


def history_features(frame, catalog):
    """强度与时距只读取已过可用峰值时间的活动。"""
    by_region, whole_sun = {}, []
    for region, (_, events) in catalog.items():
        samples = []
        for event in events:
            peak = pd.to_datetime(event["peak_time"], utc=True, errors="coerce")
            if pd.isna(peak) or peak < event["onset"]:
                continue
            time, flux = peak.timestamp(), peak_flux(event)
            samples.append((time, flux))
            if flux >= TARGETS[1][1]:
                whole_sun.append(time)
        if samples:
            by_region[region] = np.asarray(sorted(samples)).T
    epoch = frame["issue_utc"].array.as_unit("ns").asi8 / 1e9
    available = epoch - PEAK_DELAY_MINUTES * 60
    whole_sun = np.sort(whole_sun)
    frame["disk_M_27d"] = np.log1p(np.searchsorted(whole_sun, available)
                                   - np.searchsorted(whole_sun, epoch - SOLAR_PHASE_DAYS * 86400))
    intensity, distance, decay = np.zeros(len(frame)), np.full(len(frame), RECENT_DAYS * 24.0), np.zeros(len(frame))
    for region, indices in frame.groupby("noaa").indices.items():
        if region not in by_region:
            continue
        times, fluxes = by_region[region]
        first = np.searchsorted(times, epoch[indices] - RECENT_DAYS * 86400)
        last = np.searchsorted(times, available[indices])
        for index, start, stop in zip(indices, first, last):
            if stop <= start:
                continue
            aged = (epoch[index] - times[start:stop]) / 3600
            distance[index] = aged[-1]
            intensity[index] = np.log1p(fluxes[start:stop].max() / TARGETS[0][1])
            decay[index] = np.log1p(np.sum(np.sqrt(fluxes[start:stop] / TARGETS[0][1])
                                          * np.exp(-aged / FLARE_MEMORY_HOURS)))
    frame["recent_peak_flux"] = intensity
    frame["regional_peak_age"] = distance
    frame["recent_peak_decay"] = decay


def model_at(level):
    if level == 2:
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=X_REGULARIZATION))
    return HistGradientBoostingClassifier(learning_rate=LEARNING_RATE, max_iter=MAX_ITER, max_leaf_nodes=TREE_LEAVES,
                                          min_samples_leaf=MIN_LEAF, l2_regularization=TREE_L2, early_stopping=False,
                                          random_state=RANDOM_SEED)


def heads(frame, sample, target, labels, fields, expanded):
    matrix, models = [], []
    for level, label in enumerate(labels):
        train = sample.loc[sample[label].notna()]
        if level:
            train = train.loc[train[labels[level - 1]].eq(1)]
        inputs = list(X_FIELDS) if level == 2 else fields.copy()
        if expanded:
            inputs += list(EXTRA_FIELDS)
        model = model_at(level)
        model.fit(train[inputs], train[label].astype(int))
        matrix.append(model.predict_proba(frame.loc[target, inputs])[:, 1])
        models.append((inputs, model))
    return np.column_stack(matrix), models


def history_split(frame, hours, target, year):
    boundary = pd.Timestamp(f"{year}-01-01", tz="UTC")
    valid = frame["usable_view"] & (frame["issue_utc"] + pd.Timedelta(hours=hours)).le(boundary)
    return frame.loc[valid & ~frame["noaa"].isin(frame.loc[target, "noaa"])]


def logits(values):
    values = np.clip(values, CALIBRATION_CLIP, 1.0 - CALIBRATION_CLIP)
    return np.log(values / (1.0 - values)).reshape(-1, 1)


def calibrate(raw, targets, labels):
    calibrators = []
    for level, label in enumerate(labels):
        usable = targets[label].notna().to_numpy(copy=True)
        if level:
            usable &= targets[labels[level - 1]].eq(1).to_numpy()
        fit = LogisticRegression().fit(logits(raw[usable, level]), targets.loc[usable, label].astype(int))
        calibrators.append(fit)
    return calibrators


def cumulative(raw, calibrators):
    conditional = np.column_stack([fit.predict_proba(logits(raw[:, i]))[:, 1] for i, fit in enumerate(calibrators)])
    return np.cumprod(conditional, axis=1)


def fit_variants(frame, hours, fields):
    labels = [f"y{hours}_{name}" for name, _ in TARGETS]
    test = frame.index[frame["year"].ge(TEST_YEAR) & frame["usable_view"]]
    test_noaa = frame.index[frame["year"].ge(TEST_YEAR)]
    splits = [(first, frame.index[frame["year"].between(first, last) & frame["usable_view"]])
              for first, last in CALIBRATION_BLOCKS]
    oof = splits[0][1].append([target for _, target in splits[1:]])
    recent = frame.loc[oof, "year"].ge(splits[-1][0]).to_numpy()
    train = [history_split(frame, hours, target, year) for year, target in splits]
    variants = {}
    for key, expanded in (("nested_baseline", False), ("nested_recent", True)):
        pieces = []
        for (year, target), earlier in zip(splits, train):
            values, _ = heads(frame, earlier, target, labels, fields, expanded)
            pieces.append(values)
            print(f"{hours} h {key} 验证段 {year}", flush=True)
        raw = np.concatenate(pieces)
        historical = frame.loc[oof]
        development = cumulative(raw[recent], calibrate(raw[~recent], historical.iloc[~recent], labels))
        scored = historical.iloc[recent][labels[1]].notna().to_numpy()
        selection = average_precision_score(historical.iloc[recent].loc[scored, labels[1]], development[scored, 1])
        final, models = heads(frame, history_split(frame, hours, test_noaa, TEST_YEAR), test, labels, fields, expanded)
        calibrators = calibrate(raw, historical, labels)
        variants[key] = {"selection": float(selection), "past": cumulative(raw, calibrators),
                         "future": cumulative(final, calibrators), "models": models, "calibrators": calibrators}
    return frame.loc[oof].copy(), frame.loc[test].copy(), variants


def operating_points(truth, scores, name):
    fpr, recall, cuts = roc_curve(truth, scores, drop_intermediate=False)
    keep = np.isfinite(cuts)
    best = np.argmax((recall - fpr)[keep])
    points = {"historical_10pct_FPR": fpr_threshold(truth, scores), "historical_max_TSS": float(cuts[keep][best])}
    if name == "X1+":
        negative = np.sort(scores[np.asarray(truth) == 0])
        for budget in EXTRA_X_ALERT_BUDGETS:
            index = len(negative) - int(len(negative) * budget) - 1
            points[f"historical_{budget:.0%}_FPR".replace("%", "pct")] = float(np.nextafter(negative[index], np.inf))
    return points


def quarterly_interval(frame, truth, score, threshold):
    pos = truth == 1
    alarm = score >= threshold
    quarters = pd.to_datetime(frame["date"], format="%Y%m%d").dt.to_period("Q").to_numpy()
    counts = pd.DataFrame({"quarter": quarters, "tp": pos & alarm, "fp": ~pos & alarm,
                           "pos": pos, "neg": ~pos}).groupby("quarter").sum().to_numpy()
    n = len(counts)
    draw = np.random.default_rng(RANDOM_SEED).multinomial(n, np.full(n, 1 / n), size=BOOTSTRAP_DRAWS) @ counts
    draw = draw[(draw[:, 2] > 0) & (draw[:, 3] > 0)]
    return np.percentile(draw[:, 0] / draw[:, 2] - draw[:, 1] / draw[:, 3], (2.5, 97.5))


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--features", type=Path, default=BASELINE)
parser.add_argument("--output", type=Path, default=OUTPUT)
args = parser.parse_args()
BASELINE, OUTPUT = args.features, args.output
OUTPUT.mkdir(parents=True, exist_ok=True)
feature_spec = json.loads((BASELINE / "feature_spec.json").read_text(encoding="utf-8"))
manifest = feature_spec["source"]
if manifest["uses_future_frames"]:
    raise ValueError("预报输入必须是因果档案")
frame, spec, _ = prepare_frame(BASELINE / "base_samples.csv", BASELINE / "interface_features.csv",
                               grade_cutoffs=feature_spec["grade_cutoffs"])
if not ((frame["year"] < 2011).any() and (frame["year"] >= TEST_YEAR).any()):
    raise SystemExit("Severity training requires the full historical archive.")
catalog, covered = load_flare_events(Path(FLARE_CSV), "C")
build_labels(frame, catalog, covered)
history_features(frame, catalog)
studies = {hours: fit_variants(frame, hours, spec["structure_history"]) for hours in HORIZONS}
selections = {name: float(np.mean([data[2][name]["selection"] for data in studies.values()]))
              for name in next(iter(studies.values()))[2]}
chosen = max(selections, key=selections.get)
prediction, scores, thresholds, package, verification = None, [], {}, {}, []
short_history, short_prediction = None, None
for hours, (historical, holdout, variants) in studies.items():
    model = variants[chosen]
    past, future = model["past"].copy(), model["future"].copy()
    if short_history is not None:
        past = np.fmax(past, short_history.reindex(historical.index).to_numpy())
        future = np.fmax(future, short_prediction.reindex(holdout.index).to_numpy())
    short_history, short_prediction = pd.DataFrame(past, index=historical.index), pd.DataFrame(future, index=holdout.index)
    if prediction is None:
        prediction = holdout[["patch_id", "date", "noaa", "srs_mu", "structure_grade"]].copy()
    thresholds[str(hours)] = {}
    historical_output = historical[["patch_id", "date", "noaa", "structure_grade"]].copy()
    historical_output["hours"] = hours
    for level, (name, _) in enumerate(TARGETS):
        column = f"y{hours}_{name}"
        probability = f"p{hours}_{name}"
        prediction[column] = holdout[column]
        prediction[probability] = future[:, level]
        assess = holdout[column].notna().to_numpy()
        use_history = historical[column].notna().to_numpy()
        truth = holdout.loc[assess, column].to_numpy(dtype=int)
        historical_output[f"y_{name}"] = historical[column]
        historical_output[f"p_{name}"] = past[:, level]
        points = operating_points(historical.loc[use_history, column], past[use_history, level], name)
        thresholds[str(hours)][name] = points
        for rule, threshold in points.items():
            p = future[assess, level]
            low, high = quarterly_interval(holdout.loc[assess], truth, p, threshold)
            scores.append({"hours": hours, "target": name, "work_point": rule, "n": len(truth),
                           "positives": int(truth.sum()), "positive_noaa": holdout.loc[assess].loc[truth == 1, "noaa"].nunique(),
                           "threshold": threshold, "ap": average_precision_score(truth, p),
                           "brier": brier_score_loss(truth, p), **binary_scores(truth, p, threshold),
                           "tss_ci_low": low, "tss_ci_high": high})
    verification.append(historical_output)
    package[hours] = {"models": model["models"], "calibrators": model["calibrators"]}

settings = {"version": "nested-thresholds-0.1", "created_local": datetime.now().isoformat(timespec="seconds"),
            "archive": manifest, "chosen": chosen, "validation_M1_ap": selections,
            "selector": "2019–2021 forward M1+ AP, average over horizons; calibration fitted on earlier folds for selection",
            "thresholds": thresholds, "grade_role": "retained for diagnostics, not a hard gate"}
(OUTPUT / "settings.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
prediction.to_csv(OUTPUT / "predictions.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(scores).to_csv(OUTPUT / "scores.csv", index=False, encoding="utf-8-sig")
pd.concat(verification).to_csv(OUTPUT / "forward_predictions.csv", index=False, encoding="utf-8-sig")
joblib.dump({"settings": settings, "horizons": package}, OUTPUT / "models.joblib", compress=3)
print(f"完成 {len(prediction):,} 区日，前推验证选择 {chosen}", flush=True)
