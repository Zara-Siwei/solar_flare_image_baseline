# -*- coding: utf-8 -*-
"""Region morphology, magnetic-pole graph and temporal feature extraction.

Liu S.W.
"""

GRAPH_MAX_DEG = 12.0
GRAPH_NEIGHBORS_PER_SIGN = 2
GRAPH_MAX_TIME_GAP = 2
GRAPH_ROTATED_DEG_PER_DAY = 5.0
MIN_CLASS = "M"

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from research_config import NOAA_DIR, OWN_DIR, FORECAST_HOURS, HISTORY_DAYS, VERSION
from survey_masks import date_folder, read_metadata
from survey_connected import ephemerides
from flare_experiment import label_interval, load_flare_events
from research_config import FLARE_CSV
from patch_library import write_csv
from temporal_geometry import HARP_ROTATION_BASE_DEG_DAY, HARP_ROTATION_LAT_COEFF

FLUX = ["log_los_flux", "abs_net_flux", "srs_mu"]
MORPH = FLUX + [
    "log_area", "log_core_area", "core_share", "n_pos", "n_neg", "pole_density_per_1000_mm2",
    "pole_centroid_separation_mm", "closest_opposite_pole_mm", "mixed_edges_fraction",
    "opposite_edge_median_deg", "strongest_pole_fraction",
]
TEMPORAL = MORPH + [
    "history_count", "daily_log_flux_change", "daily_log_core_area_change",
    "daily_opposite_spacing_change", "linked_flux_fraction", "pole_drift_deg_day",
    "linked_pole_log_change", "three_day_pole_fraction",
]


def utc_date(date):
    return datetime.strptime(date, "%Y%m%d").replace(tzinfo=timezone.utc)


def pair_distances(first, second, longitudes=None):
    lon = np.array([item["lon"] for item in first] if longitudes is None else longitudes)[:, None]
    lat = np.array([item["lat"] for item in first])[:, None]
    target_lon = np.array([item["lon"] for item in second])[None, :]
    target_lat = np.array([item["lat"] for item in second])[None, :]
    dx = ((target_lon - lon + 180.0) % 360.0 - 180.0) * np.cos(np.radians(0.5 * (lat + target_lat)))
    return np.hypot(dx, target_lat - lat)


def spatial_graph(atoms):
    if len(atoms) < 2:
        return []
    distances = pair_distances(atoms, atoms)
    np.fill_diagonal(distances, np.inf)
    signs = np.array([atom["sign"] for atom in atoms])
    links = {}
    for index, row in enumerate(distances):
        for sign in (1, -1):
            candidates = np.flatnonzero((signs == sign) & (row <= GRAPH_MAX_DEG))
            for target in candidates[np.argsort(row[candidates])][:GRAPH_NEIGHBORS_PER_SIGN]:
                pair = tuple(sorted((index, int(target))))
                links[pair] = float(row[target])
    return [(first, second, distance) for (first, second), distance in links.items()]


def temporal_graph(first, second, delta, longitude_change):
    if not first or not second:
        return []
    lat = np.radians([atom["lat"] for atom in first])
    rotation = HARP_ROTATION_BASE_DEG_DAY - HARP_ROTATION_LAT_COEFF * np.sin(lat) ** 2
    longitude = np.array([atom["lon"] for atom in first]) + delta * rotation + longitude_change
    distances = pair_distances(first, second, longitude)
    first_sign = np.array([atom["sign"] for atom in first])[:, None]
    target_sign = np.array([atom["sign"] for atom in second])[None, :]
    distances[first_sign != target_sign] = np.inf
    target = np.argmin(distances, axis=1)
    source = np.argmin(distances, axis=0)
    return [(a, int(b), float(distances[a, b])) for a, b in enumerate(target)
            if source[b] == a and distances[a, b] <= GRAPH_ROTATED_DEG_PER_DAY * delta]


def daily_features(row, atoms, links):
    total = sum(atom["core_flux"] for atom in atoms)
    opposite = [distance for a, b, distance in links if atoms[a]["sign"] != atoms[b]["sign"]]
    return {"log_los_flux": np.log1p(row["flux_1e20"]), "abs_net_flux": abs(row["net_flux_fraction"]),
            "log_area": np.log1p(row["area"]), "log_core_area": np.log1p(row["core_area"]),
            "mixed_edges_fraction": len(opposite) / max(1, len(links)),
            "opposite_edge_median_deg": float(np.median(opposite)) if opposite else np.nan,
            "strongest_pole_fraction": max(atom["core_flux"] for atom in atoms) / max(total, 1.0)}


def change_features(row, atoms, previous, prior_atoms, links, delta, preceding_links):
    """只使用当日及回看窗里的边。核心强度作权重，避免弱小斑点主导持续率。"""
    total = max(1.0, sum(atom["core_flux"] for atom in atoms))
    arrivals = {second for _, second, _ in links}
    persistent = {second for first, second, _ in links if first in preceding_links}
    return {
        "daily_log_flux_change": (row["log_los_flux"] - previous["log_los_flux"]) / delta,
        "daily_log_core_area_change": (row["log_core_area"] - previous["log_core_area"]) / delta,
        "daily_opposite_spacing_change": (row["opposite_edge_median_deg"]
                                           - previous["opposite_edge_median_deg"]) / delta,
        "linked_flux_fraction": sum(atoms[index]["core_flux"] for index in arrivals) / total,
        "three_day_pole_fraction": sum(atoms[index]["core_flux"] for index in persistent) / total,
        "pole_drift_deg_day": float(np.median([distance for _, _, distance in links])) / delta if links else np.nan,
        "linked_pole_log_change": float(np.median([
            np.log1p(atoms[b]["core_flux"]) - np.log1p(prior_atoms[a]["core_flux"])
            for a, b, _ in links
        ])) / delta if links else np.nan,
    }


def edge_rows(first, second, first_atoms, second_atoms, edges, kind):
    for a, b, distance in edges:
        yield {"source_patch": first["patch_id"], "target_patch": second["patch_id"],
               "source_atom": first_atoms[a]["atom_id"], "target_atom": second_atoms[b]["atom_id"],
               "kind": kind, "distance_deg": round(distance, 5)}


def read_samples(sources, experiment, noaa_dir=NOAA_DIR, write_own_index=True, own_dir=OWN_DIR, archive_version=VERSION,
                 include_flare_labels=True):
    noaa_rows, components, poles, own_regions, obs, events = [], [], [], [], defaultdict(list), []
    if include_flare_labels:
        catalog, days = load_flare_events(Path(FLARE_CSV), MIN_CLASS)
    for date, source in sorted(sources.items()):
        own = read_metadata(date_folder(own_dir, date))
        noaa = read_metadata(date_folder(noaa_dir, date))
        if noaa.get("version") != archive_version:
            raise ValueError(f"{date} 的 NOAA patch 需要先更新到 {archive_version}")
        promoted = noaa.get("promoted", {})
        by_owner = defaultdict(list)
        for atom in own["atoms"]:
            newid = promoted.get(str(atom["atom_id"]), atom["newid"])
            by_owner[newid].append({**atom, "newid": newid} if newid != atom["newid"] else atom)
        own_regions.extend({"date": date, "sensor": source["sensor"], **region} for region in own["regions"])
        start = utc_date(date)
        end = start + timedelta(hours=FORECAST_HOURS)
        shared = defaultdict(list)
        by_atom = {atom["atom_id"]: atom for group in by_owner.values() for atom in group}
        membership, atom_owners = {}, defaultdict(list)
        for record in noaa["parameters"]:
            if record["status"] == "matched":
                name = record["noaa"]
                selected = record.get("source_atoms")
                if selected is None:
                    selected = [a["atom_id"] for newid in record["source_newids"].split(";") for a in by_owner[int(newid)]]
                membership[name] = tuple(sorted(selected))
                shared[membership[name]].append(name)
                for atom_id in selected:
                    atom_owners[atom_id].append(name)
        for row in noaa["parameters"]:
            row.update(date=date, issued_utc=start.isoformat(), sensor=source["sensor"])
            if include_flare_labels:
                label, label_status, positives, _ = label_interval(catalog, days, row["noaa"], start, end)
                row.update(label=label, label_status=label_status, m_events=len(positives))
                events.extend({"patch_id": row["patch_id"], **{
                    key: value for key, value in event.items() if key not in ("onset", "strength")
                }} for event in positives)
            noaa_rows.append(row)
            if row["status"] == "matched":
                row["patch_file"] = f"{date[:4]}/{date}/patches.npz"
                owners = membership[row["noaa"]]
                row["same_mask_noaa"] = ";".join(name for name in shared[owners] if name != row["noaa"])
                row["shared_atom_noaa"] = ";".join(sorted({name for atom_id in owners for name in atom_owners[atom_id]}
                                                         - {row["noaa"]}))
                selected = [by_atom[atom_id] for atom_id in owners]
                obs[row["noaa"]].append((start, row, selected))
                poles.extend({"patch_id": row["patch_id"], "date": date, "sensor": source["sensor"], **atom}
                             for atom in selected)
        components.extend({"date": date, "sensor": source["sensor"], **record} for record in noaa["components"])
    if write_own_index:
        write_csv(Path(own_dir) / "own_regions.csv", own_regions, ["date", "sensor", "newid", "bbox"])
    write_csv(Path(noaa_dir) / "regions.csv", noaa_rows, ["patch_id", "date", "noaa", "sensor", "status"])
    write_csv(Path(noaa_dir) / "components.csv", components, ["patch_id", "newid", "hit_kind"])
    write_csv(Path(noaa_dir) / "poles.csv", poles, ["patch_id", "date", "atom_id", "sign"])
    if include_flare_labels:
        write_csv(experiment / "positive_events.csv", events, ["patch_id", "start_time", "flare_class"])
    return noaa_rows, obs


def graph_features(observations, experiment):
    samples, edges = [], []
    geometry = ephemerides(sorted({row["date"] for series in observations.values() for _, row, _ in series}))
    for series in observations.values():
        recent = []
        for time, source, atoms in series:
            row = dict(source)
            spatial = spatial_graph(atoms)
            row.update(daily_features(row, atoms, spatial))
            edges.extend(edge_rows(row, row, atoms, atoms, spatial, "spatial"))
            recent = [entry for entry in recent if (time - entry[0]).days < HISTORY_DAYS
                      and entry[1]["sensor"] == row["sensor"]]
            row["history_count"] = len(recent) + 1
            arrivals = set()
            if recent:
                last_time, previous, prior_atoms, prior_arrivals = recent[-1]
                delta = (time - last_time).days
                if delta <= GRAPH_MAX_TIME_GAP:
                    rotation_shift = geometry[row["date"]]["l0_deg"] - geometry[previous["date"]]["l0_deg"]
                    temporal = temporal_graph(prior_atoms, atoms, delta, rotation_shift)
                    preceding_links = prior_arrivals if len(recent) >= 2 else set()
                    row.update(change_features(row, atoms, previous, prior_atoms, temporal, delta, preceding_links))
                    if len(recent) < HISTORY_DAYS - 1:
                        row["three_day_pole_fraction"] = np.nan
                    edges.extend(edge_rows(previous, row, prior_atoms, atoms, temporal, "temporal"))
                    arrivals = {second for _, second, _ in temporal}
            recent.append((time, row, atoms, arrivals))
            samples.append(row)
    write_csv(experiment / "pole_edges.csv", edges, ["source_patch", "target_patch", "source_atom", "target_atom", "kind"])
    frame = pd.DataFrame.from_records(samples)
    return frame.reindex(columns=list(dict.fromkeys([*frame.columns, *TEMPORAL])))
