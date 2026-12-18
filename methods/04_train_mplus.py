# -*- coding: utf-8 -*-
"""Morphology-guided 24 hr M+ forecasting and forward verification.

Liu S.W.
"""

# ==================== CONFIG ====================
from pathlib import Path
import os

FEATURES = Path("output/features")
OUTPUT = Path("output/forecast_mplus")
DEVELOPMENT_PERIODS = ((2011, 2015), (2016, 2021))
VERSION = "escalated-multimodal-0.3"
REPEAT_EVENT_COUNT = 2
CORES_PER_POLARITY = 2
MIN_GROWTH_LINK = 0.50
MIN_GROWTH_MU = 0.50
GROWTH_QUANTILE = 0.90
HORIZON_HOURS = 24
ISSUE_HOUR_UTC = 1
FIRST_REPLAY_YEAR = 2022
NOMINAL_FPR = 0.10
IMAGE_WEIGHTS = (0.0, 0.25, 0.50, 0.75, 1.0)
LOGISTIC_C = 0.25
CALIBRATION_C = 10.0
POS_WEIGHT = 2.0
INPUT_CLIP = 8.0
BATCH_SIZE = 112
EPOCHS = 8
LEARNING_RATE = 0.0014
WEIGHT_DECAY = 0.018
THREADS = 5
SEED = 77
os.environ["OMP_NUM_THREADS"] = str(THREADS)
os.environ["OPENBLAS_NUM_THREADS"] = str(THREADS)
# ================================================

import argparse
import json

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

from magnetic_attention import MagneticAttention
from forecast_verification import binary_scores

def observation_growth(table):
    return (table["linked_flux_fraction"].ge(MIN_GROWTH_LINK) &
            table["magnetic_center_mu"].ge(MIN_GROWTH_MU) & table["daily_log_core_area_change"].notna())


def route(table, growth_cut):
    data = table.copy()
    # 近日重复活动、当日多极或强核快速增长，各自只负责触发复核。
    data["repeat_activity"] = data["prior_C_1d"].ge(np.log1p(REPEAT_EVENT_COUNT) - 1e-8) | data["prior_M_3d"].gt(0)
    data["magnetic_evidence"] = (
        data["nearby_strong_poles"] |
        (data["n_pos"].ge(CORES_PER_POLARITY) & data["n_neg"].ge(CORES_PER_POLARITY))
    )
    data["core_growth"] = observation_growth(data) & data["daily_log_core_area_change"].ge(growth_cut)
    data["escalated"] = data["grade"].eq(0) & (data["repeat_activity"] | data["magnetic_evidence"] | data["core_growth"])
    data["channel"] = data["grade"].where(~data["escalated"], 1)
    return data


def train_split(table, block_start, block_end):
    target = table.loc[table["year"].between(block_start, block_end)]
    before = table["day"] + pd.Timedelta(hours=HORIZON_HOURS + ISSUE_HOUR_UTC) <= pd.Timestamp(f"{block_start}-01-01")
    eligible = table["usable_view"] & table["y24"].notna()
    training = table.loc[eligible & before & ~table["noaa"].isin(target["noaa"])]
    growth_cut = float(training.loc[training["grade"].eq(0) & observation_growth(training),
                                    "daily_log_core_area_change"].quantile(GROWTH_QUANTILE))
    return route(training, growth_cut), route(target.loc[eligible], growth_cut), growth_cut


def context_groups(fields):
    history = [name for name in fields if name.startswith(("prior_", "disk_"))]
    evolution = [name for name in fields if name.startswith(("daily_", "linked_", "three_day_"))
                 or name in ("history_count", "pole_drift_deg_day", "concentration")]
    static = [name for name in fields if name not in history + evolution]
    return [static + ["field_mm"], evolution, history]


def normalizer():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())


def tensorize(preprocessor, table, cols):
    return torch.from_numpy(preprocessor.transform(table[cols]).clip(-INPUT_CLIP, INPUT_CLIP).astype(np.float32))


def image_tensor(pixel_archive, row_ids):
    images = torch.from_numpy(pixel_archive[row_ids].astype(np.float32))
    images[:, :, 0] = (images[:, :, 0] - 128.0) / 128.0
    return images


def hold_fold_images(train, target, fields, pixel_archive):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    groups = context_groups(fields)
    preprocessing = [normalizer().fit(train[cols]) for cols in groups]
    train_context = [tensorize(fitted, train, cols) for fitted, cols in zip(preprocessing, groups)]
    target_context = [tensorize(fitted, target, cols) for fitted, cols in zip(preprocessing, groups)]
    train_ids = train["tensor_index"].to_numpy(dtype=int)
    target_ids = target["tensor_index"].to_numpy(dtype=int)
    labels = torch.tensor(train["y24"].to_numpy(), dtype=torch.float32)
    net = MagneticAttention([part.shape[1] for part in train_context])
    optimizer = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    pos_weight = torch.tensor(POS_WEIGHT)
    for epoch in range(EPOCHS):
        net.train()
        order = rng.permutation(len(train))
        total = 0.0
        for start in range(0, len(train), BATCH_SIZE):
            selection = order[start:start + BATCH_SIZE]
            scores = net(image_tensor(pixel_archive, train_ids[selection]), [part[selection] for part in train_context])
            loss = F.binary_cross_entropy_with_logits(scores, labels[selection], pos_weight=pos_weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(selection)
        schedule.step()
        if epoch in (0, EPOCHS - 1):
            print(f"  多模态第 {epoch + 1}/{EPOCHS} 轮，loss={total / len(train):.4f}", flush=True)
    net.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(target), BATCH_SIZE):
            selection = slice(start, start + BATCH_SIZE)
            scores = net(image_tensor(pixel_archive, target_ids[selection]), [part[selection] for part in target_context])
            predictions.extend(scores.sigmoid().tolist())
    return np.array(predictions), {"state_dict": net.state_dict(), "context_sizes": [part.shape[1] for part in train_context],
                                   "context_groups": groups}, preprocessing


def fold_scores(train, target, fields, pixels):
    result = target[["patch_id", "date", "day", "sensor", "year", "noaa", "y24", "grade", "channel", "escalated",
                     "repeat_activity", "magnetic_evidence", "core_growth", "tensor_index"]].copy()
    fit1, ask1 = train.loc[train["channel"].eq(1)], target.loc[target["channel"].eq(1)]
    fit2, ask2 = train.loc[train["grade"].eq(2) & train["tensor_index"].notna()], target.loc[target["grade"].eq(2) & target["tensor_index"].notna()]
    baseline = normalizer()
    shallow = make_pipeline(baseline, LogisticRegression(C=LOGISTIC_C, max_iter=500))
    shallow.fit(fit1[fields], fit1["y24"])
    result.loc[ask1.index, "shallow"] = shallow.predict_proba(ask1[fields])[:, 1]
    quiet = train.loc[train["channel"].eq(0), "y24"]
    result.loc[result["channel"].eq(0), "low_probability"] = (quiet.sum() + 0.5) / (len(quiet) + 1)
    print(f"  G0 升入 G1 {int(target['escalated'].sum())} 区日，G2 像素训练 {len(fit2):,} 区日", flush=True)
    # G2 表格专家在同一形态分档内拟合，参数与论文一致。
    g2_fit = train.loc[train["grade"].eq(2)]
    g2_query = target.loc[target["grade"].eq(2)]
    tabular = HistGradientBoostingClassifier(max_iter=140, learning_rate=0.055,
                max_leaf_nodes=13, min_samples_leaf=28, l2_regularization=2, random_state=54)
    tabular.fit(g2_fit[fields], g2_fit["y24"])
    result.loc[g2_query.index, "tabular_raw"] = tabular.predict_proba(g2_query[fields])[:, 1]
    attention, model, preprocessing = hold_fold_images(fit2, ask2, fields, pixels)
    result.loc[ask2.index, "attention_raw"] = attention
    return result, shallow, tabular, model, preprocessing


def probabilities(dev, replay, raw, channel):
    def logits(values):
        return logit(np.clip(values.to_numpy(), 1e-5, 1 - 1e-5)).reshape(-1, 1)

    a = dev["channel"].eq(channel) & dev[raw].notna()
    b = replay["channel"].eq(channel) & replay[raw].notna()
    calibration = LogisticRegression(C=CALIBRATION_C).fit(logits(dev.loc[a, raw]), dev.loc[a, "y24"])
    dev.loc[a, raw + "_p"] = calibration.predict_proba(logits(dev.loc[a, raw]))[:, 1]
    replay.loc[b, raw + "_p"] = calibration.predict_proba(logits(replay.loc[b, raw]))[:, 1]
    return calibration


def risk(frame, image_weight):
    # 缺当日影像时保留该区的表格概率。全体通道输出各自的发报概率。
    deep = frame["attention_raw_p"].fillna(frame["g2_tabular"])
    g2 = (1 - image_weight) * frame["g2_tabular"] + image_weight * deep
    return np.select([frame["channel"].eq(0), frame["channel"].eq(1)],
                     [frame["low_probability"], frame["shallow_p"]], default=g2)


def score_row(name, y, probabilities, alarms, cutoff):
    return {"model": name, "cutoff": cutoff, "positive": int(y.sum()), "samples": len(y),
            "ap": average_precision_score(y, probabilities), "brier": brier_score_loss(y, probabilities),
            **binary_scores(y, alarms, 1)}


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--features", type=Path, default=FEATURES)
parser.add_argument("--output", type=Path, default=OUTPUT)
parser.add_argument("--epochs", type=int, default=EPOCHS)
args = parser.parse_args()
EPOCHS = args.epochs
output = args.output
output.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(THREADS)
torch.set_num_interop_threads(1)

spec = json.loads((args.features / "feature_spec.json").read_text(encoding="utf-8"))
if spec["source"]["uses_future_frames"]:
    raise ValueError("Forecast training requires the issue-time archive.")
fields = list(dict.fromkeys([*spec["features"], "concentration"]))
table = pd.read_csv(args.features / "region_features.csv", dtype={"noaa": str, "date": str})
table["day"] = pd.to_datetime(table["date"], format="%Y%m%d")
pixels = np.load(args.features / "g2_images.npy", mmap_mode="r")
if not ((table["year"] < 2011).any() and (table["year"] >= FIRST_REPLAY_YEAR).any()):
    raise SystemExit("Training requires the historical archive, including pre-2011 and 2022+ images. The six-day demo is for segmentation and feature extraction.")

# 向前验证仅使用此前年份的训练样本；NOAA 编号不能在训练和验证集重复。
blocks, settings = [], []
periods = (*DEVELOPMENT_PERIODS, (FIRST_REPLAY_YEAR, int(table["year"].max())))
for first, last in periods:
    train, target, growth_cut = train_split(table, first, last)
    if len(train) == 0 or len(target) == 0 or train["y24"].nunique() < 2:
        raise ValueError(f"Insufficient training observations for {first}-{last}")
    print(f"Forward block {first}-{last}: train {len(train)}, test {len(target)}", flush=True)
    predicted, g1, g2, attention, preprocessing = fold_scores(train, target, fields, pixels)
    blocks.append(predicted)
    settings.append({"period": [first, last], "core_log_growth_cut": growth_cut,
                     "train": len(train), "eval": len(target)})

development = pd.concat(blocks[:-1]).sort_index()
replay = blocks[-1]
# 用历史前推预测概率校准三个专家的输出，固定融合权重和工作点。
cal_g1 = probabilities(development, replay, "shallow", 1)
cal_tab = probabilities(development, replay, "tabular_raw", 2)
cal_att = probabilities(development, replay, "attention_raw", 2)
for frame in (development, replay):
    frame["g2_tabular"] = frame["tabular_raw_p"]
ap_by_weight = {float(w): float(average_precision_score(development["y24"], risk(development, w)))
                for w in IMAGE_WEIGHTS}
selected = max(ap_by_weight, key=ap_by_weight.get)
rows, thresholds = [], {}
for name, weight in (("tabular", 0.0), ("attention", 1.0), ("fusion", selected)):
    historical = risk(development, weight)
    current = risk(replay, weight)
    negative = np.sort(historical[development["y24"].eq(0)])[::-1]
    threshold = float(np.nextafter(negative[int(NOMINAL_FPR * len(negative))], np.inf))
    thresholds[name] = threshold
    replay[name + "_p"] = current
    replay[name + "_alarm"] = current >= threshold
    rows.append(score_row(name, replay["y24"].to_numpy(dtype=int), current,
                          current >= threshold, threshold))

replay.to_csv(output / "predictions.csv", index=False)
pd.DataFrame(rows).to_csv(output / "scores.csv", index=False)
torch.save(attention, output / "image_expert.pt")
joblib.dump({"g1": g1, "g2_tabular": g2, "g1_calibration": cal_g1,
             "g2_tabular_calibration": cal_tab, "g2_preprocessing": preprocessing,
             "g2_calibration": cal_att, "fields": fields}, output / "models.joblib")
manifest = {"version": VERSION, "folds": settings, "attention_weight": selected,
            "historical_ap_by_weight": ap_by_weight, "thresholds": thresholds,
            "epochs": EPOCHS, "nominal_fpr": NOMINAL_FPR}
(output / "settings.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(pd.DataFrame(rows)[["model", "tp", "tn", "fp", "fn", "tss", "ap"]].to_string(index=False))
