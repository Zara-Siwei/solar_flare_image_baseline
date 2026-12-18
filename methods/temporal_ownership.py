# -*- coding: utf-8 -*-
"""Temporal refinement of competing magnetic-core assignments.

Liu S.W.
"""

# ==================== CONFIG ====================
TRIAL_VERSION = "5.4-survey-2.9-pilot"
MIN_CORE_PIXELS = 50
MIN_ANCHOR_MU = 0.30
MIN_REFERENCE_MU = 0.25
ANCHOR_NEIGHBORHOOD_DEG = 10.0
SEPARATE_ANCHORS_DEG = 6.0
LOCAL_GROUP_DEG = 8.0
LOCAL_CORE_DEG = 5.0
BRIDGE_CORE_DEG = 7.0
BRIDGE_ANCHOR_DEG = 15.0
MIN_SPLIT_OVERLAP = 0.30
MIN_BRIDGE_OVERLAP = 0.23
MIN_ANCHOR_OVERLAP = 0.24
MIN_ENDPOINT_OVERLAP = 0.50
MIN_CAUSAL_ANCHOR_OVERLAP = 0.40
OWNERSHIP_MARGIN = 0.12
DISTANCE_MARGIN_DEG = 2.5
# ================================================

from collections import defaultdict
from itertools import combinations

import numpy as np

from survey_atom_tracks import point_atoms
from survey_territory import angular_gap


def atom_members(record, regions):
    groups = defaultdict(set)
    for component in record["components"]:
        groups[component["patch_id"]].add(component["newid"])
    return {
        row["noaa"]: set(row["source_atoms"]) if row.get("source_atoms") is not None else {
            ident for ident, atom in regions.items() if atom["newid"] in groups[row["patch_id"]]
        }
        for row in record["parameters"] if row["status"] == "matched"
    }


def observed_anchors(frame, rows, atoms):
    choices = defaultdict(list)
    for row in rows:
        if row.get("srs_mu", 0) < MIN_REFERENCE_MU:
            continue
        label, core = point_atoms(row, frame)
        ident = core or label
        if ident in atoms and atoms[ident]["core_area"] >= MIN_CORE_PIXELS:
            choices[ident].append(row["noaa"])
    return {names[0]: ident for ident, names in choices.items() if len(names) == 1}


def index_owners(members):
    owners = defaultdict(set)
    for name, ids in members.items():
        for ident in ids:
            owners[ident].add(name)
    return owners


def evidence(neighbor, overlap):
    """同时计算已归属磁核证据和目录点附近的原始磁核证据。"""
    owners = index_owners(neighbor["members"])
    known, local = {}, {}
    for name, ids in neighbor["members"].items():
        unique = sorted(ident for ident in ids if len(owners[ident]) == 1)
        if unique:
            known[name] = overlap[unique].max(axis=0)
    for name, ident in neighbor["anchors"].items():
        anchor = neighbor["atoms"][ident]
        peers = [i for i, atom in neighbor["atoms"].items()
                 if angular_gap(atom, anchor) <= ANCHOR_NEIGHBORHOOD_DEG]
        local[name] = overlap[peers].max(axis=0)
    return known, local


def peak(evidences, name, ident, channel):
    return max((float(item[channel][name][ident]) for item in evidences if name in item[channel]), default=0.0)


def split_claims(members, anchors, atoms, evidences, changes):
    owners = index_owners(members)
    competing = defaultdict(set)
    for ident, names in owners.items():
        same_group = [name for name in names if name in anchors
                      and anchors[name] in members[name]
                      and atoms[anchors[name]]["newid"] == atoms[ident]["newid"]]
        for first, second in combinations(sorted(same_group), 2):
            if angular_gap(atoms[anchors[first]], atoms[anchors[second]]) < SEPARATE_ANCHORS_DEG:
                continue
            if min(peak(evidences, name, anchors[name], 0) for name in (first, second)) >= MIN_SPLIT_OVERLAP:
                competing[ident].update((first, second))
    disputed = set()
    for ident, names in competing.items():
        if names != owners[ident]:
            continue
        seeds = [name for name in names if anchors[name] == ident]
        temporal = sorted(((peak(evidences, name, ident, 0), name) for name in names), reverse=True)
        nearer = sorted((angular_gap(atoms[ident], atoms[anchors[name]]), name) for name in names)
        if seeds:
            winner = seeds[0]
        elif temporal[0][0] >= MIN_SPLIT_OVERLAP and temporal[0][0] - temporal[1][0] >= OWNERSHIP_MARGIN:
            winner = temporal[0][1]
        elif nearer[0][0] <= LOCAL_CORE_DEG and nearer[1][0] - nearer[0][0] >= DISTANCE_MARGIN_DEG:
            winner = nearer[0][1]
        else:
            winner = None
            disputed.add(ident)
        for name in sorted(names - {winner}):
            members[name].remove(ident)
            changes[name]["并组转出" if winner else "争议暂存"].append(ident)
    return disputed


def replace_anchor(name, anchors, atoms, members, owners, excluded):
    """收纳锚核附近的一圈成员，保留相邻编号已有归属。"""
    ident = anchors[name]
    anchor = atoms[ident]
    if owners[ident] or any(angular_gap(anchor, atoms[other]) <= LOCAL_CORE_DEG
                            for rival, other in anchors.items() if rival != name):
        return set()
    result = {ident}
    for other, atom in atoms.items():
        if owners[other] - {name} or other in excluded:
            continue
        distance = angular_gap(atom, anchor)
        if distance <= LOCAL_CORE_DEG or (distance <= LOCAL_GROUP_DEG and atom["newid"] == anchor["newid"]):
            result.add(other)
    old = members.get(name, set())
    for other in old - result:
        owners[other].discard(name)
    for other in result:
        owners[other].add(name)
    members[name] = result
    return result


def restore_anchors(members, anchors, atoms, evidences, changes, disputed):
    owners = index_owners(members)
    released = set()
    for name, ident in anchors.items():
        old = members.get(name, set())
        if ident in old or len(evidences) != 2:
            continue
        # 原始邻帧锚点也能作证，避免两天的错误旧归属互相延续。
        if min(peak([item], name, ident, 1) for item in evidences) < MIN_ANCHOR_OVERLAP:
            continue
        selected = replace_anchor(name, anchors, atoms, members, owners, disputed | released)
        if selected:
            released.update(old - selected)
            changes[name]["重定锚增补"].extend(sorted(selected - old))
            changes[name]["重定锚转出"].extend(sorted(old - selected))
    return released


def bridge_members(members, anchors, atoms, evidences, excluded, changes):
    if len(evidences) != 2:
        return
    owners = index_owners(members)
    first, second = (item[0] for item in evidences)
    # 尚未站稳目录锚点时，禁止用双向补全扩大旧目标。
    nearby = {name: ids.copy() for name, ids in members.items() if anchors.get(name) in ids}
    for ident, atom in atoms.items():
        if owners[ident] or ident in excluded or atom["core_area"] < MIN_CORE_PIXELS:
            continue
        scored = sorted(((min(first[name][ident], second[name][ident]), name)
                         for name in first.keys() & second.keys()), reverse=True)
        if not scored:
            continue
        score, name = scored[0]
        if (name not in nearby or score < MIN_BRIDGE_OVERLAP
                or (len(scored) > 1 and score - scored[1][0] < OWNERSHIP_MARGIN)):
            continue
        if (angular_gap(atom, atoms[anchors[name]]) <= BRIDGE_ANCHOR_DEG
                and min(angular_gap(atom, atoms[other]) for other in nearby[name]) <= BRIDGE_CORE_DEG):
            members[name].add(ident)
            changes[name]["双向补核"].append(ident)


def refine_membership(day, evidences):
    atoms, anchors = day["atoms"], day["anchors"]
    allowed = {r["noaa"] for r in day["record"]["parameters"]
               if r["status"] in ("matched", "no_match") and r.get("srs_mu", 0) >= MIN_ANCHOR_MU}
    anchors = {name: ident for name, ident in anchors.items() if name in allowed}
    members = {name: ids.copy() for name, ids in day["members"].items()}
    changes = defaultdict(lambda: defaultdict(list))
    # 先拆分已有共享成员，再补锚点和单日中断。新增像素不作为下一轮传播的种子。
    disputed = split_claims(members, anchors, atoms, evidences, changes)
    released = restore_anchors(members, anchors, atoms, evidences, changes, disputed)
    bridge_members(members, anchors, atoms, evidences, disputed | released, changes)
    return members, changes


def refine_causal(day, past):
    """发报版只用此前观测，明显争议由当日实测锚核裁决。"""
    atoms = day["atoms"]
    rows = {row["noaa"]: row for row in day["record"]["parameters"]
            if row["status"] in ("matched", "no_match") and row.get("srs_mu", 0) >= MIN_ANCHOR_MU}
    anchors = {name: ident for name, ident in day["anchors"].items() if name in rows}
    members = {name: ids.copy() for name, ids in day["members"].items()}
    changes = defaultdict(lambda: defaultdict(list))
    disputed = split_claims(members, anchors, atoms, past, changes)
    owners = index_owners(members)
    released = set()
    for name, ident in anchors.items():
        old = members.get(name, set())
        if ident in old or point_atoms(rows[name], day["frame"])[1] != ident:
            continue
        if peak(past, name, ident, 1) < MIN_CAUSAL_ANCHOR_OVERLAP:
            continue
        selected = replace_anchor(name, anchors, atoms, members, owners, disputed | released)
        if selected:
            released.update(old - selected)
            changes[name]["发报重定锚增补"].extend(sorted(selected - old))
            changes[name]["发报重定锚转出"].extend(sorted(old - selected))
    bridge_members(members, anchors, atoms, past, disputed | released, changes)
    return members, changes


def trim_endpoint(name, ident, atoms, members, changes, scores, rejected_scores):
    """端点锚核已经在区内时，只在远支线与邻日排除核相连时收回其归属。"""
    old = members[name]
    anchor = atoms[ident]
    distant = {other for other in old if angular_gap(anchor, atoms[other]) > LOCAL_GROUP_DEG}
    if scores[ident] < MIN_ANCHOR_OVERLAP or not any(rejected_scores[other] >= MIN_ENDPOINT_OVERLAP for other in distant):
        return
    removed = {other for other in distant if scores[other] < MIN_ANCHOR_OVERLAP}
    if removed:
        members[name] = old - removed
        changes.setdefault(name, {})["端点旁支转出"] = sorted(removed)


def refine_endpoint(day, members, changes, neighbor_members, neighbor_changes, overlap, other_catalog):
    """只把双向确认的锚点向目录序列首尾延伸一帧。"""
    anchors = day["anchors"]
    owners = index_owners(members)
    rows = {r["noaa"]: r for r in day["record"]["parameters"] if r["status"] == "matched"}
    for name, ident in anchors.items():
        if name in other_catalog or name not in rows or not neighbor_changes.get(name, {}).get("重定锚增补"):
            continue
        row = rows[name]
        if point_atoms(row, day["frame"])[1] != ident:
            continue
        scores = overlap[sorted(neighbor_members[name])].max(axis=0)
        if ident in members[name]:
            excluded = neighbor_changes[name].get("重定锚转出", ())
            if excluded:
                trim_endpoint(name, ident, day["atoms"], members, changes, scores,
                              overlap[sorted(excluded)].max(axis=0))
            continue
        if row["srs_mu"] < MIN_ANCHOR_MU or scores[ident] < MIN_ENDPOINT_OVERLAP:
            continue
        old = members[name]
        selected = replace_anchor(name, anchors, day["atoms"], members, owners, set())
        if selected:
            note = changes.setdefault(name, {})
            note["端点跟随增补"] = sorted(selected - old)
            note["端点跟随转出"] = sorted(old - selected)
