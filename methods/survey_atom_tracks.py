# -*- coding: utf-8 -*-
"""Temporal magnetic-core evidence and ownership recovery.

Liu S.W.
"""

import numpy as np
from collections import Counter

from research_config import (
    CORE_THRESHOLD, TRACK_ATOM_MAX_POINT_PIX, TRACK_ATOM_MIN_CORE_SHARE, TRACK_ATOM_MIN_CURRENT_AREA, TRACK_ATOM_MIN_FLUX,
    TRACK_ATOM_MIN_OVERLAP, TRACK_ATOM_OWNER_MARGIN, TRACK_DIRECT_CORE_AREA, TRACK_DIRECT_NEAR_PIX,
)


def atoms_in_matches(matches, regions):
    return {atom["atom_id"] for newid in matches for atom in regions[newid]["atoms"]}


def atom_history_evidence(history, links):
    """用最近一次成功关联的显著磁核，避免较早的归属压过近期观测。"""
    last = next(((date, ids) for date, ids in reversed(history) if date in links), None)
    if last is None:
        return {}
    date, ids = last
    old, linked, overlap = links[date]
    flux = old["flux"][ids]
    significant = flux >= max(TRACK_ATOM_MIN_FLUX, TRACK_ATOM_MIN_CORE_SHARE * flux.sum())
    seeds = np.asarray(ids)[significant]
    if not len(seeds):
        return {}
    scores = np.where(linked[seeds], overlap[seeds], 0.0).max(axis=0)
    return {int(atom): float(scores[atom]) for atom in np.flatnonzero(scores >= TRACK_ATOM_MIN_OVERLAP)}


def point_atoms(row, frame):
    if "srs_x" not in row:
        return 0, 0
    x, y = round(row["srs_x"]), round(row["srs_y"])
    return int(frame["atom_labels"][y, x]), int(frame["cores"][y, x])


def nearby_opposite(row, sign, frame, selected):
    x, y = round(row["srs_x"]), round(row["srs_y"])
    # 只用当日目录点附近的实测强核接触来补入直接命中的新斑。
    left, top = max(0, x - TRACK_DIRECT_NEAR_PIX), max(0, y - TRACK_DIRECT_NEAR_PIX)
    cores = frame["cores"][top:y + TRACK_DIRECT_NEAR_PIX + 1, left:x + TRACK_DIRECT_NEAR_PIX + 1]
    yy, xx = np.indices(cores.shape)
    neighbors = cores[(xx + left - x) ** 2 + (yy + top - y) ** 2 <= TRACK_DIRECT_NEAR_PIX ** 2]
    return any(idx in selected and frame["signs"][idx] != sign for idx in np.unique(neighbors))


def recover_atom_membership(rows, regions, frame, history, links):
    """保留独立的历史强核，日分组只提供外围归属。"""
    atoms = {a["atom_id"]: a for region in regions.values() for a in region["atoms"]}
    selected = {row["noaa"]: atoms_in_matches(matches, regions) for row, matches in rows if matches}
    evidence = {name: atom_history_evidence(history.get(name, ()), links) for name in selected}
    settings = {row["noaa"]: (row, point_atoms(row, frame)) for row, matches in rows if matches}
    initial = {name: ids.copy() for name, ids in selected.items()}
    aliases = Counter(frozenset(ids) for ids in initial.values())
    protected = {name for name, ids in initial.items() if aliases[frozenset(ids)] > 1}
    adjustments = {}
    for name, ids in selected.items():
        # 完全共享的主体是明确登记的 NOAA 歧义。这里仅处理局部分组冲突。
        if name in protected:
            continue
        row, (_, core) = settings[name]
        candidates = dict(evidence[name])
        direct = atoms.get(core)
        if (direct is not None and core not in ids and direct["core_area"] >= TRACK_DIRECT_CORE_AREA
                and direct["core_flux"] / direct["core_area"] >= CORE_THRESHOLD * 1.5
                and nearby_opposite(row, direct["sign"], frame, ids)):
            candidates.setdefault(core, 0.0)
        for ident, support in candidates.items():
            atom = atoms.get(ident)
            if atom is None or atom["core_area"] < TRACK_ATOM_MIN_CURRENT_AREA or atom["core_flux"] < TRACK_ATOM_MIN_FLUX:
                continue
            if np.hypot(atom["x"] - row["srs_x"], atom["y"] - row["srs_y"]) > TRACK_ATOM_MAX_POINT_PIX:
                continue
            owners = [other for other, owned in selected.items() if other != name and ident in owned]
            if any(other in protected for other in owners):
                continue
            if ident in ids and not owners:
                continue
            if not support and owners:
                continue
            rival = max((scores.get(ident, 0.0) for other, scores in evidence.items() if other != name), default=0.0)
            if rival > 0 and support < rival + TRACK_ATOM_OWNER_MARGIN:
                continue
            # 邻区在另一磁核站稳时，才允许从其过宽的日分组中划回这一磁核。
            if any(settings[other][1][0] == ident or not (selected[other] - {ident}) for other in owners):
                continue
            if any(settings[other][1][0] not in (selected[other] - {ident})
                   and not any(seed in evidence[other] for seed in selected[other] - {ident}) for other in owners):
                continue
            for other in owners:
                selected[other].remove(ident)
            ids.add(ident)
            adjustments[name, ident] = ("core_track" if support else "direct_core", support)
    for row, matches in rows:
        name = row["noaa"]
        if name not in selected or selected[name] == initial[name]:
            continue
        used = selected[name]
        row["source_atoms"] = sorted(used)
        row["core_membership_adjusted"] = True
        for newid in list(matches):
            if not any(atom["atom_id"] in used for atom in regions[newid]["atoms"]):
                del matches[newid]
        for ident in used - initial[name]:
            newid = atoms[ident]["newid"]
            kind, score = adjustments[name, ident]
            previous = matches.get(newid)
            if previous is None or (previous[0] in ("core_track", "direct_core") and score > previous[1]):
                matches[newid] = (kind, score)
