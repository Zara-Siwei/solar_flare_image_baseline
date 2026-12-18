# -*- coding: utf-8 -*-
"""Magnetic-core connectivity and competing NOAA anchors.

Liu S.W.
"""

# ==================== CONFIG ====================
CROWDED_VERSION = "5.4-survey-2.8"
NEIGHBOR_DEG = 22.0
COMPETITOR_MARGIN_DEG = 3.0
COMPETITOR_REACH_DEG = 9.0
ANCHOR_GUARD_DEG = 5.0
LINK_GAP_DEG = 8.0
BLOCK_RADIUS_DEG = 2.5
# ================================================

from collections import Counter

import numpy as np

from survey_atom_tracks import atoms_in_matches
from survey_territory import select_anchors
from temporal_geometry import wrap_180


def coordinates(atoms, origin):
    longitude = [atom["lon"] for atom in atoms]
    latitude = [atom["lat"] for atom in atoms]
    return np.column_stack((wrap_180(np.asarray(longitude) - origin["lon"]) * np.cos(np.radians(origin["lat"])),
                            np.asarray(latitude) - origin["lat"]))


def edge_crosses_competitor(first, second, rivals):
    direction = second - first
    length2 = direction @ direction
    if length2 == 0:
        return False
    relative = rivals - first
    along = relative @ direction / length2
    perpendicular = np.linalg.norm(relative - along[:, None] * direction, axis=1)
    return bool(np.any((along > 0) & (along < 1) & (perpendicular < BLOCK_RADIUS_DEG)))


def connected_claim(ids, anchor, opponents, atoms):
    """用局地磁核图越过本区空隙，阻断经过邻区锚点的支线。"""
    ordered = [anchor, *sorted(ids - {anchor})]
    origin = atoms[anchor]
    points = coordinates([atoms[ident] for ident in ordered], origin)
    rivals = coordinates([atoms[ident] for ident in opponents], origin)
    rivals = rivals[np.linalg.norm(rivals, axis=1) <= NEIGHBOR_DEG]
    if not len(rivals):
        return ids
    own_distance = np.linalg.norm(points, axis=1)
    rival_distance = np.linalg.norm(points[:, None, :] - rivals[None, :, :], axis=2).min(axis=1)
    blocked = ((rival_distance <= COMPETITOR_REACH_DEG)
               & (rival_distance + COMPETITOR_MARGIN_DEG < own_distance))
    opposed = np.array([edge_crosses_competitor(points[0], point, rivals) for point in points])
    allowed = (own_distance <= ANCHOR_GUARD_DEG) | ~(blocked | opposed)
    # 独立的双极组允许有空隙。若另一锚点占了近路，则须由实际磁核连到本区。
    blocked_core = {ident for ident in ordered if ident in opponents}
    allowed &= ~np.isin(ordered, list(blocked_core))
    edges = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2) <= LINK_GAP_DEG
    visited, pending = {0}, [0]
    while pending:
        current = pending.pop()
        for index in np.flatnonzero(edges[current] & ~blocked):
            if (index not in visited and ordered[index] not in blocked_core
                    and not edge_crosses_competitor(points[current], points[index], rivals)):
                visited.add(index)
                pending.append(index)
    return {atom for index, atom in enumerate(ordered) if allowed[index] or index in visited}


def prune_crowded_membership(rows, regions, frame):
    atoms = {atom["atom_id"]: atom for region in regions.values() for atom in region["atoms"]}
    points = {row["noaa"]: row for row, matches in rows if matches and "srs_x" in row}
    candidates = select_anchors(points, frame["cores"], atoms)
    selections = {
        row["noaa"]: set(row["source_atoms"]) if "source_atoms" in row else atoms_in_matches(matches, regions)
        for row, matches in rows if matches
    }
    anchors = {name: atom for name, (atom, _) in candidates.items() if atom in selections[name]}
    claims = Counter(frozenset(ids) for ids in selections.values())
    if len(anchors) < 2:
        return
    for row, matches in rows:
        name = row["noaa"]
        if name not in anchors:
            continue
        ids = selections[name]
        if claims[frozenset(ids)] > 1 or row.get("association_state") == "shared_track":
            continue
        opponents = set(anchors.values()) - {anchors[name]}
        keep = connected_claim(ids, anchors[name], opponents, atoms)
        if keep == ids:
            continue
        # 争议核继续存在于原子标签图。没有证据的邻区不会获得这些核。
        row["crowding_pruned_atoms"] = sorted(ids - keep)
        row["source_atoms"] = sorted(keep)
        row["core_membership_adjusted"] = True
        active = {atoms[atom]["newid"] for atom in keep}
        for group in tuple(matches):
            if group not in active:
                del matches[group]
