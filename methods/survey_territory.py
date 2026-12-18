# -*- coding: utf-8 -*-
"""Local magnetic territories and NOAA anchor selection.

Liu S.W.
"""

# ==================== CONFIG ====================
ANCHOR_MIN_MU = 0.35
ANCHOR_MIN_AREA = 80
ANCHOR_MIN_MEAN = 38.0
ANCHOR_SEARCH_PIX = 15
ANCHOR_INITIAL_PIX = 9.0
ANCHOR_HISTORY_OVERLAP = 0.48
ANCHOR_RIVAL_MARGIN_PIX = 6.0
ISOLATED_POINT_PIX = 46.0
CONTACT_DISTANCE_PIX = 5
CONTACT_MIN_FLUX_SHARE = 0.08
CONTACT_MAX_DISTANCE_DEG = 7.0
# ================================================

from collections import Counter
import math

import cv2
import numpy as np
from scipy import ndimage

from survey_atom_tracks import atoms_in_matches


def xy(row):
    return np.array([row["srs_x"], row["srs_y"]])


def strong_atom(atom):
    return atom["core_area"] >= ANCHOR_MIN_AREA and atom["core_flux"] >= ANCHOR_MIN_MEAN * atom["core_area"]


def nearest_core(row, cores, atoms):
    if row.get("srs_mu", 0) < ANCHOR_MIN_MU:
        return None
    x, y = map(round, xy(row))
    r = ANCHOR_SEARCH_PIX
    left, top = max(0, x - r), max(0, y - r)
    local = cores[top:y + r + 1, left:x + r + 1]
    yy, xx = np.nonzero(local)
    ids = local[yy, xx]
    d = np.hypot(xx + left - x, yy + top - y)
    for i in np.argsort(d, kind="stable"):
        atom_id = int(ids[i])
        if d[i] > r:
            break
        if atom_id in atoms and strong_atom(atoms[atom_id]):
            return atom_id, float(d[i])
    return None


def prior_anchor(anchor_history, name, atom, links):
    """只查过去独立的目录锚点，避免旧掩膜持续排斥未收入的核。"""
    for day, previous in reversed(anchor_history.get(name, ())):
        if day not in links:
            continue
        _, linked, score = links[day]
        if linked[previous, atom] and score[previous, atom] >= ANCHOR_HISTORY_OVERLAP:
            return float(score[previous, atom])
    return 0.0


def select_anchors(points, cores, atoms):
    raw = {name: nearest_core(row, cores, atoms) for name, row in points.items()}
    counts = Counter(item[0] for item in raw.values() if item is not None)
    return {name: item for name, item in raw.items() if item is not None and counts[item[0]] == 1}


def retain_atom(row, matches, ids, atom, kind, score):
    ids.add(atom["atom_id"])
    matches.setdefault(atom["newid"], (kind, score))
    row["source_atoms"] = sorted(ids)
    row["core_membership_adjusted"] = True
    row["srs_territory_added"] = int(row.get("srs_territory_added", 0)) + 1


def isolated(point, rival_points):
    return not len(rival_points) or np.min(np.linalg.norm(rival_points - point, axis=1)) >= ISOLATED_POINT_PIX


def owns_neighborhood(point, rival_points, atom):
    center = np.array([atom["x"], atom["y"]])
    distance = np.linalg.norm(center - point)
    return (not len(rival_points)
            or np.min(np.linalg.norm(rival_points - center, axis=1)) > distance + ANCHOR_RIVAL_MARGIN_PIX)


def angular_gap(a, b):
    lat_a, lat_b = math.radians(a["lat"]), math.radians(b["lat"])
    lon = math.radians((a["lon"] - b["lon"] + 180) % 360 - 180)
    cosine = math.sin(lat_a) * math.sin(lat_b) + math.cos(lat_a) * math.cos(lat_b) * math.cos(lon)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def direct_contacts(cores, anchor, bounds):
    """只搜索刚确认的锚核的一跳接触，补入成分不会再作为新种子。"""
    y, x = bounds[anchor - 1]
    r = CONTACT_DISTANCE_PIX
    h, w = cores.shape
    crop = np.s_[max(0, y.start - r):min(h, y.stop + r), max(0, x.start - r):min(w, x.stop + r)]
    size = 2 * r + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    near = cv2.dilate((cores[crop] == anchor).astype(np.uint8), kernel).astype(bool)
    return sorted(int(a) for a in np.unique(cores[crop][near]) if a and a != anchor)


def augment_territories(rows, regions, frame, anchor_history, links):
    atoms = {a["atom_id"]: a for region in regions.values() for a in region["atoms"]}
    points = {row["noaa"]: row for row, _ in rows if "srs_x" in row}
    anchors = select_anchors(points, frame["cores"], atoms)
    selections = {row["noaa"]: set(row["source_atoms"]) if "source_atoms" in row else atoms_in_matches(matches, regions)
                  for row, matches in rows}
    owners = Counter(a for ids in selections.values() for a in ids)
    bounds = None
    for row, matches in rows:
        name = row["noaa"]
        if name not in anchors or row["status"] == "ambiguous_identity":
            continue
        ids = selections[name]
        if ids and all(owners[a] > 1 for a in ids):
            continue
        anchor, distance = anchors[name]
        point = xy(row)
        rivals = np.asarray([xy(other) for other_name, other in points.items() if other_name != name])
        support = prior_anchor(anchor_history, name, anchor, links)
        if anchor not in ids and not owners[anchor]:
            confirmed = support > 0 or (not ids and distance <= ANCHOR_INITIAL_PIX and isolated(point, rivals))
            if confirmed and owns_neighborhood(point, rivals, atoms[anchor]):
                retain_atom(row, matches, ids, atoms[anchor], "srs_core", support)
                owners[anchor] += 1
        if anchor not in ids or not isolated(point, rivals):
            continue
        # 异号强核须有像素级接触且在锚核附近。每个目录点只使用一圈相邻磁核。
        primary = atoms[anchor]
        if bounds is None:
            bounds = ndimage.find_objects(frame["cores"])
        for ident in direct_contacts(frame["cores"], anchor, bounds):
            atom = atoms.get(ident)
            if (atom is None or owners[ident] or not strong_atom(atom) or primary["sign"] == atom["sign"]
                    or atom["core_flux"] < CONTACT_MIN_FLUX_SHARE * primary["core_flux"]
                    or angular_gap(primary, atom) > CONTACT_MAX_DISTANCE_DEG
                    or not owns_neighborhood(point, rivals, atom)):
                continue
            retain_atom(row, matches, ids, atom, "srs_contact", 0.0)
            owners[ident] += 1
    for name, (anchor, _) in anchors.items():
        prior = [(day, atom) for day, atom in anchor_history.get(name, ()) if day in links]
        anchor_history[name] = [*prior, (frame["date"], anchor)]
