# -*- coding: utf-8 -*-
"""Retrospective and issue-time refinement of NOAA patch membership.

Liu S.W.
"""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from shutil import copy2

import numpy as np

from temporal_ownership import atom_members, evidence, observed_anchors
from temporal_ownership import refine_causal, refine_endpoint, refine_membership
from survey_connected import connected_regions, day_number, ephemerides, links_to
from survey_connected import make_noaa_patches, publish, raw_frame, read_bodies
from survey_masks import date_folder, read_metadata

# ==================== CONFIG ====================
RETROSPECTIVE_VERSION = "5.4-survey-2.9"
CAUSAL_VERSION = "5.4-survey-2.9-causal"
CONTEXT_DAYS = 4
PAIR_MAX_DAYS = 2
CACHE_DAYS = 7
# ================================================


def load_reference(date, geometry, root):
    """读取初次关联的磁核归属及该日实测图像。"""
    frame = raw_frame(date, geometry, root / "own")
    record = read_metadata(date_folder(root / "initial_noaa", date))
    promoted = {int(ident): group for ident, group in record["promoted"].items()}
    saved = read_bodies(date_folder(root / "body", date), promoted, frame.get("raw_version"))
    labels, regions = connected_regions(frame, promoted, saved)
    atoms = {atom["atom_id"]: atom for region in regions.values() for atom in region["atoms"]}
    return {"frame": frame, "record": record, "regions": regions, "atoms": atoms, "labels": labels,
            "anchors": observed_anchors(frame, record["parameters"], atoms), "members": atom_members(record, atoms)}


def catalogs(record):
    return {row["noaa"] for row in record["parameters"]}


def export_day(day, members, changes, root, version, initial):
    frame, record, atoms = day["frame"], day["record"], day["atoms"]
    date = frame["date"]
    folder = date_folder(root, date)
    folder.mkdir(parents=True, exist_ok=True)
    original = date_folder(initial, date)
    if members == day["members"]:
        if (original / "patches.npz").is_file():
            copy2(original / "patches.npz", folder / "patches.npz")
        publish(folder, "patches.npz", None, {**record, "version": version})
        return len(members)

    original_groups = defaultdict(dict)
    for item in record["components"]:
        original_groups[item["patch_id"]][item["newid"]] = (item["hit_kind"], item["temporal_support"])
    rows, components = [], []
    for original_row in record["parameters"]:
        row = dict(original_row)
        name, key = row["noaa"], row["patch_id"]
        groups = original_groups[key]
        ids, old = members.get(name, set()), day["members"].get(name, set())
        if ids != old:
            if not ids:
                raise ValueError(f"{key}: empty magnetic-core assignment")
            row["source_atoms"] = sorted(ids)
            row["atom_revision"] = dict(changes[name])
            selected = sorted({atoms[ident]["newid"] for ident in ids})
            groups = {ident: groups.get(ident, ("temporal_atom", 0.0)) for ident in selected}
        rows.append((row, groups))
        components.extend({"patch_id": key, "newid": ident, "hit_kind": hit, "temporal_support": score}
                          for ident, (hit, score) in groups.items())
    arrays = make_noaa_patches(frame, day["labels"], day["regions"], rows)
    publish(folder, "patches.npz", arrays, {**record, "parameters": [row for row, _ in rows],
                                           "components": components, "version": version})
    return sum(row["status"] == "matched" for row, _ in rows)


def refine_sequence(dates, targets, index, root):
    """只在回顾版使用未来观测，发报版仅使用此前两次可用观测。"""
    dates = sorted(dates)
    views = ephemerides(dates)
    sensor = {day: index[day]["sensor"] for day in dates}
    numbers = {day: day_number(day) for day in dates}
    slots = {day: i for i, day in enumerate(dates)}

    @lru_cache(maxsize=CACHE_DAYS)
    def load(day):
        return load_reference(day, views[day], root)

    @lru_cache(maxsize=4 * CACHE_DAYS)
    def pair(day, other):
        frame, neighbor = load(day)["frame"], load(other)["frame"]
        _, ok, score = links_to(frame, [neighbor])[other]
        return np.where(ok, score, 0)

    def nearby(day, direction, count):
        selected = []
        i = slots[day] + direction
        while 0 <= i < len(dates) and abs(numbers[dates[i]] - numbers[day]) <= PAIR_MAX_DAYS:
            other = dates[i]
            if sensor[day] == sensor[other]:
                selected.append(other)
                if len(selected) == count:
                    break
            i += direction
        return selected

    @lru_cache(maxsize=CACHE_DAYS)
    def retrospective(day):
        current = load(day)
        neighbors = nearby(day, -1, 1) + nearby(day, 1, 1)
        evidences = [evidence(load(other), pair(day, other)) for other in neighbors]
        return refine_membership(current, evidences)

    results = []
    for day in sorted(targets):
        current = load(day)
        members, changes = retrospective(day)
        members = {name: atoms.copy() for name, atoms in members.items()}
        changes = {name: dict(notes) for name, notes in changes.items()}
        for direction in (-1, 1):
            neighbors = nearby(day, direction, 1)
            if not neighbors:
                continue
            other = neighbors[0]
            theirs, notes = retrospective(other)
            if any(note.get("重定锚增补") for note in notes.values()):
                opposite = nearby(day, -direction, 1)
                opposite_names = catalogs(load(opposite[0])["record"]) if opposite else set()
                refine_endpoint(current, members, changes, theirs, notes, pair(day, other), opposite_names)

        previous = [evidence(load(other), pair(day, other)) for other in nearby(day, -1, 2)]
        operational, operational_changes = refine_causal(current, previous)
        retrospective_count = export_day(current, members, changes, root / "retrospective",
                                         RETROSPECTIVE_VERSION, root / "initial_noaa")
        issue_count = export_day(current, operational, operational_changes, root / "issue_time",
                                 CAUSAL_VERSION, root / "initial_noaa")
        results.append({**index[day], "matched_noaa": retrospective_count, "matched_causal": issue_count,
                        "noaa_record": f"retrospective/{day[:4]}/{day}/record.json",
                        "issue_record": f"issue_time/{day[:4]}/{day}/record.json"})
    return results
