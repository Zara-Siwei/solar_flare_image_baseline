# -*- coding: utf-8 -*-
"""Forecast input table, flare labels, history and morphology score.

Liu S.W.
"""

from collections import defaultdict
from datetime import timedelta
from pathlib import Path
import math
import numpy as np
import pandas as pd
from disk_forecast_config import CONTACT_CSV, SAMPLE_CSV, HORIZONS, ISSUE_HOUR_UTC, MAX_CONTACT_HISTORY_GAP_DAYS, MIN_MODEL_MU, PAST_WINDOWS_DAYS, PEAK_DELAY_MINUTES, GRADE_CUTOFFS, TARGET_FPR
from disk_magnetic_features import CONTACT_FIELDS
from research_config import FLARE_CSV, TEST_YEAR
from survey_forecast import TEMPORAL
from flare_experiment import interval_events, label_interval, load_flare_events

IMAGE_FIELDS = [name if name != "srs_mu" else "magnetic_center_mu" for name in TEMPORAL]
CONTACT_EVOLUTION = ["daily_interface_flux_change", "daily_pole_mixing_change"]


def event_class(events):
    return max(events, key=lambda item: item["strength"])["flare_class"] if events else ""


def add_labels(frame, catalog, covered):
    labels = defaultdict(list)
    for noaa, day, issue in zip(frame["noaa"], frame["observation_utc"], frame["issue_utc"]):
        for hours in HORIZONS:
            end = issue + timedelta(hours=hours)
            label, status, events, _ = label_interval(catalog, covered, noaa, issue, end)
            labels[f"y{hours}"].append(int(label) if label else np.nan)
            labels[f"status{hours}"].append(status)
            labels[f"max_class{hours}"].append(event_class(events))
        events = interval_events(catalog, noaa, day, day + timedelta(days=1))
        labels["observed_day_class"].append(event_class(events))
        labels["observed_post_issue"].append(event_class([item for item in events if item["onset"] >= issue]))
    for name, values in labels.items():
        frame[name] = values


def peak_lists(catalog):
    rows = defaultdict(lambda: [[], []])
    disk = [[], []]
    for noaa, (_, events) in catalog.items():
        for item in events:
            peak = pd.to_datetime(item["peak_time"], utc=True, errors="coerce")
            if pd.isna(peak) or peak < item["onset"]:
                continue
            epoch = peak.timestamp()
            rows[noaa][0].append(epoch)
            disk[0].append(epoch)
            if item["flare_class"].startswith(("M", "X")):
                rows[noaa][1].append(epoch)
                disk[1].append(epoch)
    return {key: [np.sort(a) for a in row] for key, row in rows.items()}, [np.sort(a) for a in disk]


def add_flare_history(frame, catalog):
    regional, disk = peak_lists(catalog)
    epoch = frame["issue_utc"].array.as_unit("ns").asi8 / 1e9
    available = epoch - PEAK_DELAY_MINUTES * 60
    local, sun = {}, {}
    for prefix in ("C", "M"):
        for days in PAST_WINDOWS_DAYS:
            local[f"prior_{prefix}_{days}d"] = np.zeros(len(frame), dtype=np.int32)
            sun[f"disk_{prefix}_{days}d"] = np.zeros(len(frame), dtype=np.int32)
    for indices in frame.groupby("noaa").indices.values():
        noaa = frame.iloc[indices[0]]["noaa"]
        for prefix, peaks in zip(("C", "M"), regional.get(noaa, ((), ()))):
            stop = np.searchsorted(peaks, available[indices], side="left")
            for days in PAST_WINDOWS_DAYS:
                begin = np.searchsorted(peaks, epoch[indices] - 86400 * days, side="left")
                local[f"prior_{prefix}_{days}d"][indices] = stop - begin
    for prefix, peaks in zip(("C", "M"), disk):
        stop = np.searchsorted(peaks, available, side="left")
        for days in PAST_WINDOWS_DAYS:
            begin = np.searchsorted(peaks, epoch - 86400 * days, side="left")
            sun[f"disk_{prefix}_{days}d"] = stop - begin
    for name, values in {**local, **sun}.items():
        frame[name] = np.log1p(values)
    return list(local), list(sun)


def add_structure(frame):
    series = frame.groupby(["noaa", "sensor"], sort=False)
    elapsed = series["observation_utc"].diff().dt.days
    allowed = elapsed.between(1, MAX_CONTACT_HISTORY_GAP_DAYS)
    frame[CONTACT_EVOLUTION[0]] = (series["log_near_interface_flux"].diff() / elapsed).where(allowed)
    frame[CONTACT_EVOLUTION[1]] = (series["opposite_mixing"].diff() / elapsed).where(allowed)
    # 保留原有连续形态指标作为预报参数。
    frame["structure_index"] = (
        np.sqrt(frame["interface_flux_share"] * frame["opposite_contact_fraction"])
        * np.sqrt(frame["opposite_mixing"] * frame["strong_polarity_balance"])
    )
    # 混合界面强度连续分值，同时反映参与磁场的规模和异号极性混合程度。
    frame["mixed_interface"] = np.expm1(frame["log_near_interface_flux"]) * frame["opposite_mixing"]
    frame["log_mixed_interface"] = np.log1p(frame["mixed_interface"])


def assign_grades(frame, cutoffs):
    low, high = cutoffs
    score = frame["mixed_interface"]
    frame["structure_grade"] = np.select([score.lt(low), score.lt(high)], [0, 1], default=2)


def prepare_frame(sample_csv=SAMPLE_CSV, contact_csv=CONTACT_CSV, grade_cutoffs=GRADE_CUTOFFS):
    day = pd.read_csv(sample_csv, dtype={"date": str, "noaa": str}, float_precision="round_trip")
    extra = pd.read_csv(contact_csv)
    frame = day.merge(extra, on="patch_id", how="left", validate="one_to_one").sort_values(["date", "noaa"]).reset_index(drop=True)
    if len(frame) != len(extra) or frame["opposite_mixing"].isna().any():
        raise ValueError("磁结构特征与档案样本不一致")
    frame["observation_utc"] = pd.to_datetime(frame["date"], format="%Y%m%d", utc=True)
    frame["issue_utc"] = frame["observation_utc"] + pd.Timedelta(hours=ISSUE_HOUR_UTC)
    frame["year"] = frame["issue_utc"].dt.year
    frame["before_test"] = frame["year"] < TEST_YEAR
    # 台账的弥散/重叠疑难样本仍可展示，评价时按实际投影 μ 分层。
    frame["usable_view"] = frame["srs_mu"].ge(MIN_MODEL_MU)
    m_catalog, covered = load_flare_events(Path(FLARE_CSV), "M")
    c_catalog, _ = load_flare_events(Path(FLARE_CSV), "C")
    add_labels(frame, m_catalog, covered)
    local, sun = add_flare_history(frame, c_catalog)
    add_structure(frame)
    assign_grades(frame, grade_cutoffs)
    structure = [*CONTACT_FIELDS, *CONTACT_EVOLUTION, "structure_index"]
    specs = {"image": IMAGE_FIELDS,
             "image_structure": [*IMAGE_FIELDS, *structure],
             "history": local,
             "image_history": [*IMAGE_FIELDS, *local],
             "structure_history": [*IMAGE_FIELDS, *local, *sun, *structure]}
    return frame, specs, grade_cutoffs


def split_fit(frame, hours, end_year, target):
    label = f"y{hours}"
    boundary = pd.Timestamp(f"{end_year:04d}-01-01", tz="UTC")
    valid = frame[label].notna() & frame["usable_view"] & (frame["issue_utc"] + pd.Timedelta(hours=hours) <= boundary)
    # 评价年重复出现的编号不进入该折训练，目标窗口不能越过时间边界。
    return frame.loc[valid & ~frame["noaa"].isin(set(target["noaa"]))]


def fpr_threshold(labels, values):
    negative = np.sort(np.asarray(values)[np.asarray(labels) == 0])
    rank = len(negative) - math.floor(len(negative) * TARGET_FPR) - 1
    return float(np.nextafter(negative[rank], np.inf))
