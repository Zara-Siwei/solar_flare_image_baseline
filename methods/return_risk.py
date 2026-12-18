# -*- coding: utf-8 -*-
"""Estimate east-limb returns from the previous observed passage.

Liu S.W.
"""
from disk_forecast_config import ISSUE_HOUR_UTC, MIN_CENTRAL_MU, RETURN_AGE_DAYS, RETURN_LAST_WEST_CMD_MIN, RETURN_MAX_CARDS, RETURN_RECENT_PEAK_DAYS, RETURN_STEP_HOURS
from survey_connected import ephemerides
from temporal_geometry import rotation_rate_deg_day, wrap_180
import numpy as np
import pandas as pd

RETURN_EAST_CANDIDATE_CMD = (-125.0, -68.0)

def crossing_eta(latitude, cmd_now, b0_first, b0_last):
    """找太阳东侧从背面跨到近面的时刻，步长内作线性插值。"""
    lat = np.radians(latitude)
    rate = rotation_rate_deg_day(latitude)
    hours = np.arange(0.0, 24.0 + RETURN_STEP_HOURS, RETURN_STEP_HOURS)
    cmd = np.radians(cmd_now + rate * hours / 24.0)
    b0 = np.radians(b0_first + (b0_last - b0_first) * hours / 24.0)
    visible = np.sin(lat) * np.sin(b0) + np.cos(lat) * np.cos(cmd) * np.cos(b0)
    if visible[0] >= 0 or visible[-1] < 0:
        return None
    index = int(np.flatnonzero(visible >= 0)[0])
    fraction = -visible[index - 1] / (visible[index] - visible[index - 1])
    return float(hours[index - 1] + fraction * RETURN_STEP_HOURS)


def return_warnings(predictions, days):
    history = predictions.loc[predictions["p24"].notna() & predictions["p48"].notna()
                              & predictions["srs_mu"].ge(MIN_CENTRAL_MU)].copy()
    history["observed"] = pd.to_datetime(history["date"], format="%Y%m%d")
    history["ordinal"] = history["observed"].map(lambda day: day.toordinal())
    ephemeris_days = set(history["date"]) | set(days)
    ephemeris_days |= {(pd.Timestamp(day) + pd.Timedelta(days=offset)).strftime("%Y%m%d")
                       for day in days for offset in (1, 2)}
    geometry = ephemerides(sorted(ephemeris_days))
    history["view_cmd"] = wrap_180(history["magnetic_carrington_lon_deg"] -
                                  history["date"].map({day: row["l0_deg"] for day, row in geometry.items()}))
    frames_by_ordinal = {int(day): group for day, group in history.groupby("ordinal")}
    warnings = {}
    for day in days:
        start = pd.Timestamp(day)
        source_days = [frames_by_ordinal[d] for d in range(start.toordinal() - RETURN_AGE_DAYS[1],
                                                           start.toordinal() - RETURN_AGE_DAYS[0] + 1)
                       if d in frames_by_ordinal]
        candidates = []
        if source_days:
            recent = pd.concat(source_days, ignore_index=True).sort_values("date")
            next_day = (start + pd.Timedelta(days=1)).strftime("%Y%m%d")
            next_next = (start + pd.Timedelta(days=2)).strftime("%Y%m%d")
            part = ISSUE_HOUR_UTC / 24.0
            b_first = (1 - part) * geometry[day]["b0_deg"] + part * geometry[next_day]["b0_deg"]
            b_last = (1 - part) * geometry[next_day]["b0_deg"] + part * geometry[next_next]["b0_deg"]
            latest = recent.drop_duplicates("noaa", keep="last")
            western = latest.loc[latest["view_cmd"].ge(RETURN_LAST_WEST_CMD_MIN)
                                 & latest["magnetic_latitude_deg"].notna()]
            for _, last in western.iterrows():
                noaa = last["noaa"]
                latitude = float(last["magnetic_latitude_deg"])
                age = (start - last["observed"]).days + part
                cmd = wrap_180(float(last["view_cmd"]) + rotation_rate_deg_day(latitude) * age)
                if not RETURN_EAST_CANDIDATE_CMD[0] <= cmd <= RETURN_EAST_CANDIDATE_CMD[1]:
                    continue
                eta = crossing_eta(latitude, cmd, b_first, b_last)
                if eta is None:
                    continue
                end = last["observed"]
                series = recent.loc[recent["noaa"].eq(noaa)]
                tail = series.loc[(end - series["observed"]).dt.days < RETURN_RECENT_PEAK_DAYS]
                b0_at_crossing = b_first + eta / 24 * (b_last - b_first)
                east_y = np.sin(np.radians(latitude)) / np.cos(np.radians(b0_at_crossing))
                candidates.append({"date": day, "prior_noaa": str(noaa), "last_reliable": last["date"],
                                   "eta_hours": eta, "latitude_deg": latitude,
                                   "estimated_east_y": float(np.clip(east_y, -1, 1)),
                                   "prior_peak24": float(tail["p24"].max()), "prior_peak48": float(tail["p48"].max())})
        candidates.sort(key=lambda row: (-row["prior_peak24"], row["eta_hours"], row["prior_noaa"]))
        warnings[day] = candidates[:RETURN_MAX_CARDS]
    return warnings
