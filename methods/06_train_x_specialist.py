# -*- coding: utf-8 -*-
"""X1+ specialist, including the shared-severity logistic head.

Liu S.W.
"""

# ==================== CONFIG ====================
import os
from pathlib import Path

BASE = Path("output/features")
PILOT = Path("output/forecast_severity")
OUTPUT = PILOT / "x_specialist"
SEVERITY_FLOORS = (30.0, 50.0, 100.0)
M_FLOOR = 10.0
TRAIN_PRIOR_DAYS = 14
HISTORY_DECAY_HOURS = 48.0
MORPHOLOGY_MEMORY_DAYS = 3
ISSUE_TARGET_FPRS = (0.01, 0.03, 0.05, 0.10)
LOW_FPR_MAX = 0.05
TAIL_C = 0.25
DIRECT_C = 0.18
PHYSICAL_FIELDS = (
    "log_los_flux", "log_core_area", "log_near_interface_flux", "structure_index",
    "strong_polarity_balance", "interface_gradient_q90", "strongest_pole_fraction",
    "closest_opposite_pole_mm", "magnetic_center_mu", "prior_M_1d", "prior_M_7d",
    "x_peak_14d", "m5_decay", "x_decay", "interface_change_from_3d_max",
)
HIST_FIELDS = ("prior_M_1d", "prior_M_7d", "x_peak_14d", "m5_decay", "x_decay")
BOOST_MAX_ITER = 90
BOOST_MAX_LEAVES = 7
BOOST_MIN_LEAF = 45
BOOST_L2 = 8.0
PROBABILITY_EPS = 1e-9
REFERENCE = "nested_v01"
VERSION = "X-tail-0.2"
ANNUAL = "年度扩展"
for option in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[option] = "2"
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
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from disk_forecast_config import BOOTSTRAP_DRAWS, CALIBRATION_BLOCKS, HORIZONS, PEAK_DELAY_MINUTES
from disk_forecast_models import prepare_frame
from flare_experiment import label_interval, load_flare_events
from forecast_verification import binary_scores
from research_config import FLARE_CSV, RANDOM_SEED, TEST_YEAR


def flux(event):
    """用 C1.0 为单位，保留 M5.0 和 X1.0 的等值边界。"""
    letter, multiplier = event["strength"]
    return multiplier * 10.0 ** (letter - 2)


def event_book(catalog, threshold):
    result = {}
    for noaa, (_, events) in catalog.items():
        selected = [event for event in events if flux(event) >= threshold]
        result[noaa] = ([event["onset"] for event in selected], selected)
    return result


def flare_labels(frame, catalog, covered):
    x_book, m_book = (event_book(catalog, floor) for floor in (SEVERITY_FLOORS[-1], M_FLOOR))
    for hours in HORIZONS:
        x, level = [], []
        interval = timedelta(hours=hours)
        for noaa, issue in zip(frame["noaa"], frame["issue_utc"]):
            end = issue + interval
            y, _, _, _ = label_interval(x_book, covered, noaa, issue, end)
            _, _, events, _ = label_interval(m_book, covered, noaa, issue, end)
            x.append(int(y) if y else np.nan)
            level.append(max((flux(event) for event in events), default=0.0))
        frame[f"x{hours}"], frame[f"peak{hours}"] = x, level


def histories(frame, catalog):
    by_region = {}
    for noaa, (_, events) in catalog.items():
        measured = []
        for event in events:
            peak = pd.to_datetime(event["peak_time"], utc=True, errors="coerce")
            if pd.notna(peak) and peak >= event["onset"] and flux(event) >= M_FLOOR:
                measured.append((peak.timestamp(), flux(event)))
        if measured:
            by_region[noaa] = np.asarray(sorted(measured)).T
    epoch = frame["issue_utc"].array.as_unit("ns").asi8 / 1e9
    available = epoch - PEAK_DELAY_MINUTES * 60
    strongest, m5, x = (np.zeros(len(frame)) for _ in range(3))
    for noaa, indices in frame.groupby("noaa").indices.items():
        if noaa not in by_region:
            continue
        times, peaks = by_region[noaa]
        starts = np.searchsorted(times, epoch[indices] - TRAIN_PRIOR_DAYS * 86400)
        stops = np.searchsorted(times, available[indices])
        for i, start, stop in zip(indices, starts, stops):
            if start >= stop:
                continue
            measured = peaks[start:stop]
            hours = (epoch[i] - times[start:stop]) / 3600
            weights = np.exp(-hours / HISTORY_DECAY_HOURS)
            strongest[i] = np.log1p(measured.max() / M_FLOOR)
            m5[i] = np.log1p(weights[measured >= SEVERITY_FLOORS[1]].sum())
            x[i] = np.log1p(weights[measured >= SEVERITY_FLOORS[-1]].sum())
    frame["x_peak_14d"], frame["m5_decay"], frame["x_decay"] = strongest, m5, x


def relative_interface(frame):
    """参照同一区过去三天的极性界面强度，保留增长与减弱的方向。"""
    recent = np.full(len(frame), np.nan)
    days = frame["observation_utc"].array.as_unit("ns").asi8 // (86400 * 10**9)
    amplitude = frame["log_near_interface_flux"].to_numpy()
    for indices in frame.groupby(["noaa", "sensor"], sort=False).indices.values():
        for k, index in enumerate(indices):
            previous = indices[max(0, k - MORPHOLOGY_MEMORY_DAYS):k]
            previous = previous[days[index] - days[previous] <= MORPHOLOGY_MEMORY_DAYS]
            if len(previous):
                recent[index] = amplitude[index] - np.nanmax(amplitude[previous])
    frame["interface_change_from_3d_max"] = recent


def logistic(c):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=c))


def severity_matrix(values, level):
    indicator = np.eye(len(SEVERITY_FLOORS))[level]
    return np.column_stack((values, np.repeat(indicator[None, 1:], len(values), axis=0)))


def fit_experts(train, target, hours):
    truth, peak = f"x{hours}", f"peak{hours}"
    tail = train.loc[train[peak].ge(M_FLOOR)]
    models, forecasts = {}, {}
    for name, rows, fields, strength in (
        ("history_only", train, HIST_FIELDS, DIRECT_C),
        ("direct_ridge", train, PHYSICAL_FIELDS, DIRECT_C),
        ("magnetic_tail", tail, PHYSICAL_FIELDS, TAIL_C),
    ):
        columns = list(fields)
        fitted = logistic(strength).fit(rows[columns], rows[truth].astype(int))
        models[name] = (columns, fitted)
        forecasts[name] = fitted.predict_proba(target[columns])[:, 1]
    columns = list(PHYSICAL_FIELDS)
    boosted = HistGradientBoostingClassifier(max_iter=BOOST_MAX_ITER, max_leaf_nodes=BOOST_MAX_LEAVES,
                                             min_samples_leaf=BOOST_MIN_LEAF, l2_regularization=BOOST_L2,
                                             early_stopping=False, random_state=RANDOM_SEED)
    boosted.fit(train[columns], train[truth].astype(int))
    models["direct_shallow"] = (columns, boosted)
    forecasts["direct_shallow"] = boosted.predict_proba(target[columns])[:, 1]
    training = tail[columns].to_numpy()
    pooled = np.vstack([severity_matrix(training, level) for level in range(len(SEVERITY_FLOORS))])
    severity_labels = np.concatenate([tail[peak].ge(floor).to_numpy(dtype=int) for floor in SEVERITY_FLOORS])
    severity = logistic(TAIL_C).fit(pooled, severity_labels)
    models["shared_severity"] = (columns, severity)
    forecasts["shared_severity"] = severity.predict_proba(severity_matrix(target[columns].to_numpy(),
                                                                         len(SEVERITY_FLOORS) - 1))[:, 1]
    return pd.DataFrame(forecasts, index=target.index), models


def fit_set(frame, score_input, hours, boundary_year, start, end):
    target = frame.loc[frame["year"].between(start, end) & frame["usable_view"] &
                       frame["patch_id"].isin(score_input.index)].copy()
    limit = pd.Timestamp(f"{boundary_year}-01-01", tz="UTC")
    cutoff = frame["issue_utc"] + pd.Timedelta(hours=hours)
    excluded = frame.loc[frame["year"].between(start, end), "noaa"]
    train = frame.loc[frame["usable_view"] & frame[f"x{hours}"].notna() & cutoff.le(limit)
                      & ~frame["noaa"].isin(excluded)]
    values, models = fit_experts(train, target, hours)
    target["p_m"] = target["patch_id"].map(score_input["p_m"])
    target[REFERENCE] = target["patch_id"].map(score_input[REFERENCE])
    for name in ("magnetic_tail", "shared_severity"):
        values[name] = values[name] * target["p_m"]
    for name in values:
        target[name] = values[name]
    target["severity_blend"] = np.sqrt(target["direct_shallow"] * target["shared_severity"])
    return target, models, len(train), int(train[f"x{hours}"].sum())


def logit(p):
    p = np.clip(p, PROBABILITY_EPS, 1 - PROBABILITY_EPS)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_platt(history, target, names, hours):
    y = f"x{hours}"
    usable = history[y].notna()
    fits = {}
    for name in names:
        if name == REFERENCE:
            continue
        fit = LogisticRegression().fit(logit(history.loc[usable, name].to_numpy()), history.loc[usable, y].astype(int))
        fits[name] = fit
        for table in (history, target):
            calibrated = fit.predict_proba(logit(table[name].to_numpy()))[:, 1]
            table[name] = np.minimum(calibrated, table["p_m"])
    return fits


def low_budget(truth, p, budget):
    negatives = np.sort(np.asarray(p)[np.asarray(truth) == 0])
    limit = len(negatives) - int(len(negatives) * budget) - 1
    return float(np.nextafter(negatives[limit], np.inf))


def ap_interval(sample, label, before, after):
    quarter = pd.to_datetime(sample["date"], format="%Y%m%d").dt.to_period("Q")
    _, blocks = np.unique(quarter.astype(str), return_inverse=True)
    n = len(set(blocks))
    draws = np.random.default_rng(RANDOM_SEED).multinomial(n, np.full(n, 1 / n), size=BOOTSTRAP_DRAWS)
    truth = sample[label].to_numpy(dtype=int)
    a, b = sample[before].to_numpy(), sample[after].to_numpy()
    deltas = []
    for draw in draws:
        weights = draw[blocks]
        if weights[truth == 1].sum() == 0:
            continue
        deltas.append(average_precision_score(truth, b, sample_weight=weights)
                      - average_precision_score(truth, a, sample_weight=weights))
    return np.percentile(deltas, (2.5, 97.5))


def old_inputs(hours, history, future):
    old = history.loc[history["hours"].eq(hours)].set_index("patch_id")
    current = future.set_index("patch_id")
    return (old[["p_M1+", "p_X1+"]].set_axis(["p_m", REFERENCE], axis=1),
            current[[f"p{hours}_M1+", f"p{hours}_X1+"]].set_axis(["p_m", REFERENCE], axis=1))


def annual_predictions(frame, hours, current, model, calibrator):
    """固定模型规格、校准和告警阈值，每年只增加当年以前已知的样本。"""
    batches, sizes = [], []
    for year in range(TEST_YEAR, int(frame["year"].max()) + 1):
        batch, _, n, positive = fit_set(frame, current, hours, year, year, year)
        raw = batch[model].to_numpy()
        if calibrator is not None:
            raw = calibrator.predict_proba(logit(raw))[:, 1]
        batch[ANNUAL] = np.minimum(raw, batch["p_m"])
        batches.append(batch[ANNUAL])
        sizes.append({"hours": hours, "test_year": year, "train_rows": n, "train_x": positive,
                      "predictions": len(batch)})
        print(f"{hours} h 年度扩展 {year}，X 训练正例 {positive}", flush=True)
    return pd.concat(batches), sizes


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--features", type=Path, default=BASE)
parser.add_argument("--severity", type=Path, default=PILOT)
parser.add_argument("--output", type=Path)
args = parser.parse_args()
BASE, PILOT = args.features, args.severity
OUTPUT = args.output or PILOT / "x_specialist"
feature_spec = json.loads((BASE / "feature_spec.json").read_text(encoding="utf-8"))
manifest = feature_spec["source"]
if manifest["uses_future_frames"]:
    raise ValueError("Forecast training requires the issue-time archive.")
OUTPUT.mkdir(parents=True, exist_ok=True)
frame, _, _ = prepare_frame(BASE / "base_samples.csv", BASE / "interface_features.csv",
                            grade_cutoffs=feature_spec["grade_cutoffs"])
catalog, covered = load_flare_events(Path(FLARE_CSV), "C")
flare_labels(frame, catalog, covered)
histories(frame, catalog)
relative_interface(frame)
baseline_oof = pd.read_csv(PILOT / "forward_predictions.csv", dtype={"patch_id": str})
baseline_holdout = pd.read_csv(PILOT / "predictions.csv", dtype={"patch_id": str})
baseline_config = json.loads((PILOT / "settings.json").read_text(encoding="utf-8"))
candidates = (REFERENCE, "history_only", "direct_ridge", "direct_shallow", "magnetic_tail", "shared_severity",
              "severity_blend")
validation, all_models, predictions, fit_counts = [], {}, {}, []
for hours in HORIZONS:
    old, current = old_inputs(hours, baseline_oof, baseline_holdout)
    pieces = []
    for first, last in CALIBRATION_BLOCKS:
        part, _, n, p = fit_set(frame, old, hours, first, first, last)
        pieces.append(part)
        fit_counts.append({"hours": hours, "split": f"{first}–{last}", "training_rows": n, "training_x": p})
        print(f"{hours} h 验证 {first}–{last}, X 训练正例 {p}", flush=True)
    history = pd.concat(pieces).sort_index()
    test, fitted, n, p = fit_set(frame, current, hours, TEST_YEAR, TEST_YEAR, int(frame["year"].max()))
    fit_counts.append({"hours": hours, "split": "test", "training_rows": n, "training_x": p})
    calibrators = fit_platt(history, test, candidates, hours)
    all_models[hours] = {"experts": fitted, "calibrators": calibrators}
    predictions[hours] = (history, test)

# 分别对同一模型的两个时窗取一致的累积正概率，再锁定发报阈值。
for longer, shorter in zip(HORIZONS[1:], HORIZONS[:-1]):
    for long, short in zip(predictions[longer], predictions[shorter]):
        for name in candidates:
            long[name] = np.fmax(long[name], short[name].reindex(long.index))

for hours, (history, _) in predictions.items():
    label = f"x{hours}"
    part = history.loc[history[label].notna()]
    for name in candidates:
        validation.append({"hours": hours, "model": name, "n": len(part), "positives": int(part[label].sum()),
                           "ap": average_precision_score(part[label], part[name]),
                           "pauc": roc_auc_score(part[label], part[name], max_fpr=LOW_FPR_MAX)})
validation = pd.DataFrame(validation)
ranked = validation.groupby("model")[["pauc", "ap"]].mean().sort_values(["pauc", "ap"], ascending=False)
selected = ranked.index[0]
validation.to_csv(OUTPUT / "forward_model_selection.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(fit_counts).to_csv(OUTPUT / "training_counts.csv", index=False, encoding="utf-8-sig")

annual_sizes, annual_table, annual_deltas = [], [], []
previous_annual = None
for hours, (history, test) in predictions.items():
    _, current = old_inputs(hours, baseline_oof, baseline_holdout)
    calibrator = all_models[hours]["calibrators"].get(selected)
    scores, sizes = annual_predictions(frame, hours, current, selected, calibrator)
    annual_sizes.extend(sizes)
    if previous_annual is not None:
        scores = np.fmax(scores, previous_annual.reindex(scores.index))
    previous_annual = scores
    test[ANNUAL] = scores
    label = f"x{hours}"
    known, past = test.loc[test[label].notna()], history.loc[history[label].notna()]
    truth = known[label].to_numpy(dtype=int)
    for name in (selected, ANNUAL):
        p = known[name].to_numpy()
        for budget in ISSUE_TARGET_FPRS:
            threshold = low_budget(past[label], past[selected], budget)
            annual_table.append({"hours": hours, "mode": name, "historical_budget": budget, "threshold": threshold,
                                 "n": len(known), "positives": int(truth.sum()), "ap": average_precision_score(truth, p),
                                 "pauc_at_5pct": roc_auc_score(truth, p, max_fpr=LOW_FPR_MAX),
                                 "brier": brier_score_loss(truth, p), **binary_scores(truth, p, threshold)})
    low, high = ap_interval(known, label, selected, ANNUAL)
    annual_deltas.append({"hours": hours, "AP_change": average_precision_score(truth, known[ANNUAL])
                          - average_precision_score(truth, known[selected]), "ci_low": low, "ci_high": high})

metrics, deltas, budget_checks, policies = [], [], [], {}
for hours, (history, test) in predictions.items():
    label = f"x{hours}"
    past, now = (table.loc[table[label].notna()] for table in (history, test))
    truth = now[label].to_numpy(dtype=int)
    positions = {}
    for model in dict.fromkeys((REFERENCE, selected)):
        ranking = now[model].to_numpy()
        points = {budget: low_budget(past[label].to_numpy(), past[model].to_numpy(), budget)
                  for budget in ISSUE_TARGET_FPRS}
        positions[model] = points
        for budget, threshold in points.items():
            metrics.append({"hours": hours, "model": model, "historical_budget": budget, "threshold": threshold,
                            "n": len(now), "positives": int(truth.sum()),
                            "positive_noaa": now.loc[now[label].eq(1), "noaa"].nunique(),
                            "ap": average_precision_score(truth, ranking),
                            "pauc_at_5pct": roc_auc_score(truth, ranking, max_fpr=LOW_FPR_MAX),
                            "brier": brier_score_loss(truth, ranking), **binary_scores(truth, ranking, threshold)})
    policies[str(hours)] = positions
    low, high = ap_interval(now, label, REFERENCE, selected)
    deltas.append({"hours": hours, "AP_change": average_precision_score(truth, now[selected])
                   - average_precision_score(truth, now[REFERENCE]), "ci_low": low, "ci_high": high})
    for budget in ISSUE_TARGET_FPRS[:-1]:
        old_limit = positions[REFERENCE][budget]
        count = int(now[REFERENCE].ge(old_limit).sum())
        for model in dict.fromkeys((REFERENCE, selected)):
            order = now.sort_values([model, "patch_id"], ascending=[False, True])
            picked = order.iloc[:count]
            budget_checks.append({"hours": hours, "model": model, "old_historical_budget": budget,
                                  "same_test_alert_count": count, "hits": int(picked[label].sum()),
                                  "total_positives": int(truth.sum())})
    fields = ["patch_id", "date", "noaa", "srs_mu", "structure_grade", f"peak{hours}", label, "p_m", *candidates]
    test[fields + [ANNUAL]].to_csv(OUTPUT / f"x_predictions_{hours}h.csv", index=False, encoding="utf-8-sig")
    history[fields].to_csv(OUTPUT / f"x_forward_{hours}h.csv", index=False, encoding="utf-8-sig")

for filename, rows in (("scores.csv", metrics), ("paired_ap.csv", deltas),
                       ("matched_alerts.csv", budget_checks), ("annual_training.csv", annual_sizes),
                       ("annual_scores.csv", annual_table), ("annual_ap.csv", annual_deltas)):
    pd.DataFrame(rows).to_csv(OUTPUT / filename, index=False, encoding="utf-8-sig")
settings = {"version": VERSION, "time_local": datetime.now().isoformat(timespec="seconds"),
            "selected": selected, "selection": "mean forward standardized partial AUC at FPR<=5%, then AP",
            "baseline": baseline_config["version"], "issue_budgets": list(ISSUE_TARGET_FPRS), "thresholds": policies,
            "annual_ablation": "refit selected model using earlier years; freeze the pre-2022 calibration and operating points",
            "model_inputs": "prior flux intensity and magnetogram morphology; M probability from frozen nested model"}
(OUTPUT / "settings.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
joblib.dump({"settings": settings, "models": all_models}, OUTPUT / "models.joblib", compress=3)
print(f"历史前推选出 {selected}，模型与结果已保存", flush=True)
