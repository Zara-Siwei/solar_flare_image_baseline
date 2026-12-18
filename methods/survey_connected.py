# -*- coding: utf-8 -*-
"""Connected footprints and NOAA associations using magnetic-core tracks.

Liu S.W.
"""

from collections import defaultdict
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time_ns

import cv2
import numpy as np
from scipy import ndimage
from astropy.time import Time
from sunpy.coordinates import sun

from research_config import (
    BODY_CLOSURE_RADII, BODY_MIN_MU, BODY_PAD_PIX, BODY_TARGET_COVERAGE, BODY_VERSION, CENTRAL_MU, HOUR_UTC,
    CONTACT_COMPANION_POLARITY_SHARE, CONTACT_CORE_GAP_PIX, CONTACT_MIN_CORE_FLUX_SHARE,
    CONTACT_POINT_DISTANCE_PIX, CONTACT_PRIMARY_POLARITY_SHARE,
    LINK_MAX_GAP_DAYS, LINK_MIN_MU, LINK_MIN_OVERLAP, MAX_SAME_DAY_HALO_PIX, OWN_DIR,
    RADIUS, SIZE, SMALL_CORE_AREA, SMALL_CORE_FILL, SMALL_CORE_MEAN_GRAY,
    SMALL_LARGER_CORE_AREA, SMALL_LARGER_CORE_MEAN_GRAY, SMALL_MIN_MU,
    SMALL_POINT_DISTANCE_PIX, SMALL_SUPPORT_AREA, TRACK_CONTEST_MARGIN, TRACK_CURRENT_WEIGHT,
    TRACK_MAX_POINT_DISTANCE_PIX, TRACK_MIN_CURRENT_SHARE, TRACK_MIN_PREVIOUS_SHARE,
    TRACK_CONFLICT_LATITUDE_DEG, TRACK_CONFLICT_MIN_SUPPORT, TRACK_OVERRIDE_BODY_MIN_SUPPORT,
    TRACK_PREVIOUS_WEIGHT, TRACK_SHARED_MIN_SUPPORT, VERSION,
)
from survey_masks import CONFIG, crop_grids, cut, date_folder, measurements, read_metadata, write_metadata
from survey_atom_tracks import atoms_in_matches, recover_atom_membership
from survey_crowding import CROWDED_VERSION, prune_crowded_membership
from survey_territory import augment_territories
from survey_quality import load_gray
from survey_segmentation import fixed_disk, solar_coordinates
from patch_library import srs_position
from temporal_geometry import HARP_ROTATION_BASE_DEG_DAY, HARP_ROTATION_LAT_COEFF, pixels_to_heliographic


cv2.setNumThreads(1)
ELLIPSES = {radius: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
            for radius in (*BODY_CLOSURE_RADII, BODY_PAD_PIX, CONTACT_CORE_GAP_PIX)}


def ephemerides(dates):
    """一次计算同一日期组的地球 B0/L0，坐标定义与查看器一致。"""
    dates = list(dates)
    times = Time([datetime.strptime(date, "%Y%m%d").replace(hour=int(HOUR_UTC)) for date in dates])
    return {day: {"b0_deg": float(b0), "l0_deg": float(l0)}
            for day, b0, l0 in zip(dates, sun.B0(times).deg, sun.L0(times).deg)}


def day_number(day):
    return datetime.strptime(day, "%Y%m%d").toordinal()


def expand(rect, pad):
    y0, x0, y1, x1 = rect
    return [max(y0 - pad, 0), max(x0 - pad, 0), min(y1 + pad, SIZE), min(x1 + pad, SIZE)]


def envelope(rectangles):
    return [min(r[0] for r in rectangles), min(r[1] for r in rectangles),
            max(r[2] for r in rectangles), max(r[3] for r in rectangles)]


def body_for(member, strong, allowed):
    """只连局地空隙，保留含最多强核的连通主体。"""
    working = member.astype(np.uint8)
    padded = cv2.dilate(working, ELLIPSES[BODY_PAD_PIX])
    best_body, best_coverage = member, -1.0
    total = max(1, int(member.sum()))
    for radius in BODY_CLOSURE_RADII:
        closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, ELLIPSES[radius])
        filled = (ndimage.binary_fill_holes(closed) & allowed) | member
        _, labels = cv2.connectedComponents(filled.astype(np.uint8), connectivity=8)
        core_counts = np.bincount(labels[strong & member], minlength=int(labels.max()) + 1)
        member_counts = np.bincount(labels[member], minlength=len(core_counts))
        rank = core_counts * (total + 1) + member_counts
        rank[0] = -1
        body = labels == rank.argmax()
        coverage = float((body & member).sum() / total)
        if coverage > best_coverage:
            best_body, best_coverage = body, coverage
        if coverage >= BODY_TARGET_COVERAGE:
            break
    return best_body, best_coverage


def raw_frame(date, geometry, own_dir=OWN_DIR):
    path = date_folder(own_dir, date)
    metadata = read_metadata(path)
    with np.load(path / "mask.npz", allow_pickle=False) as data:
        raw, atoms, cores = (data[name] for name in ("members", "atoms", "cores"))
    yy, xx = np.nonzero(cores)
    lon, lat, _ = pixels_to_heliographic(xx, yy, SIZE, RADIUS, geometry["b0_deg"], geometry["l0_deg"])
    by_id = {atom["atom_id"]: atom for atom in metadata["atoms"]}
    highest = max(by_id, default=0)
    signs = np.zeros(highest + 1, dtype=np.int8)
    flux = np.zeros(highest + 1)
    for index, atom in by_id.items():
        signs[index], flux[index] = atom["sign"], atom["core_flux"]
    return {**metadata, "number": day_number(date), "geometry": geometry, "raw": raw,
            "atom_labels": atoms, "cores": cores, "coord": (lon, lat, cores[yy, xx]),
            "signs": signs, "flux": flux}


def pair_fractions(source, target):
    lon, lat, labels = source["coord"]
    delta = target["number"] - source["number"]
    lat = np.radians(lat)
    rotation = HARP_ROTATION_BASE_DEG_DAY - HARP_ROTATION_LAT_COEFF * np.sin(lat) ** 2
    cmd = np.radians(lon - source["geometry"]["l0_deg"] + delta * rotation)
    b0 = np.radians(target["geometry"]["b0_deg"])
    x = np.cos(lat) * np.sin(cmd)
    y = np.sin(lat) * np.cos(b0) - np.cos(lat) * np.cos(cmd) * np.sin(b0)
    mu = np.sin(lat) * np.sin(b0) + np.cos(lat) * np.cos(cmd) * np.cos(b0)
    good = mu >= LINK_MIN_MU
    yy = np.rint(SIZE / 2 - y[good] * RADIUS).astype(int)
    xx = np.rint(SIZE / 2 + x[good] * RADIUS).astype(int)
    left = labels[good].astype(np.int32)
    right = target["cores"][yy, xx].astype(np.int32)
    height, width = len(source["signs"]), len(target["signs"])
    counts = np.bincount(left * width + right, minlength=height * width).reshape(height, width)
    return counts / np.maximum(1, counts.sum(axis=1, keepdims=True))


def links_to(frame, previous):
    links = {}
    for old in previous:
        if old["sensor"] != frame["sensor"]:
            continue
        forward, backward = pair_fractions(old, frame), pair_fractions(frame, old).T
        score = np.sqrt(forward * backward)
        keep = (score >= LINK_MIN_OVERLAP) & (old["signs"][:, None] == frame["signs"][None, :])
        keep[0, :] = keep[:, 0] = False
        links[old["date"]] = (old, keep, score)
    return links


def promote_orphans(frame, links):
    """可重复出现的小强核可成区，单帧候选仍须紧凑且显著。"""
    persistent = set()
    for _, match, _ in links.values():
        persistent.update(np.flatnonzero(match.any(axis=0)).tolist())
    promoted = {}
    slices = ndimage.find_objects(frame["cores"])
    next_id = int(frame["raw"].max()) + 1
    for atom in frame["atoms"]:
        atom_id = atom["atom_id"]
        if atom["newid"] or atom["area"] < SMALL_SUPPORT_AREA or atom["mu"] < SMALL_MIN_MU:
            continue
        y, x = slices[atom_id - 1]
        area = atom["core_area"]
        mean = atom["core_flux"] / area
        compact = area >= SMALL_CORE_FILL * (y.stop - y.start) * (x.stop - x.start)
        strong = compact and ((area >= SMALL_CORE_AREA and mean >= SMALL_CORE_MEAN_GRAY)
                              or (area >= SMALL_LARGER_CORE_AREA and mean >= SMALL_LARGER_CORE_MEAN_GRAY))
        if strong or atom_id in persistent:
            promoted[atom_id] = next_id
            next_id += 1
    return promoted


def body_is_current(metadata, promoted, raw_version):
    return (metadata.get("version") == BODY_VERSION and metadata.get("raw_version") == raw_version
            and {int(key): value for key, value in metadata["promoted"].items()} == promoted)


def read_bodies(folder, promoted, raw_version=None):
    if not (folder / "record.json").is_file():
        return None
    metadata = read_metadata(folder)
    if not body_is_current(metadata, promoted, raw_version):
        return None
    rows = metadata["regions"]
    if not rows:
        return {}
    with np.load(folder / "body.npz", allow_pickle=False) as data:
        return {r["newid"]: {"bbox": r["bbox"], "coverage": r["member_coverage"],
                            "promoted": r["promoted"], "body": data[str(r["newid"])]} for r in rows}


def connected_regions(frame, promoted, saved):
    lookup = np.zeros(len(frame["signs"]), dtype=np.uint16)
    groups = defaultdict(list)
    for atom in frame["atoms"]:
        atom = {**atom, "newid": promoted.get(atom["atom_id"], atom["newid"])}
        lookup[atom["atom_id"]] = atom["newid"]
        if atom["newid"]:
            groups[atom["newid"]].append(atom)
    members = lookup[frame["atom_labels"]]
    if saved is not None and saved.keys() == groups.keys():
        regions = {key: {**row, "atoms": groups[key]} for key, row in saved.items()}
        return members, regions
    mu = fixed_disk(SIZE, RADIUS)[0]["mu"]
    regions = {}
    for newid, slices in enumerate(ndimage.find_objects(members), 1):
        if slices is None:
            continue
        y, x = slices
        rect = expand([y.start, x.start, y.stop, x.stop], BODY_CLOSURE_RADII[-1] + BODY_PAD_PIX)
        crop = cut(rect)
        local = members[crop]
        member = local == newid
        allowed = (mu[crop] >= BODY_MIN_MU) & ((local == 0) | member)
        body, coverage = body_for(member, frame["cores"][crop] > 0, allowed)
        regions[newid] = {"bbox": rect, "body": body, "coverage": coverage, "atoms": groups[newid],
                          "promoted": len(groups[newid]) == 1 and groups[newid][0]["atom_id"] in promoted}
    return members, regions


def local_hit(position, members, region, newid):
    x, y = position["ix"], position["iy"]
    if members[y, x] == newid:
        return "member", 0.0
    y0, x0, y1, x1 = region["bbox"]
    left, right = max(x - SMALL_POINT_DISTANCE_PIX, x0), min(x + SMALL_POINT_DISTANCE_PIX + 1, x1)
    top, bottom = max(y - SMALL_POINT_DISTANCE_PIX, y0), min(y + SMALL_POINT_DISTANCE_PIX + 1, y1)
    if left >= right or top >= bottom:
        return None, float("inf")
    body = region["body"]
    if x0 <= x < x1 and y0 <= y < y1 and body[y - y0, x - x0]:
        return "body", 0.0
    yy, xx = np.nonzero(body[top - y0:bottom - y0, left - x0:right - x0])
    distance = float(np.hypot(yy + top - y, xx + left - x).min(initial=np.inf))
    limit = SMALL_POINT_DISTANCE_PIX if region["promoted"] else MAX_SAME_DAY_HALO_PIX
    return ("halo" if distance <= limit else None), distance


def continuation(region, history, links):
    """按今日继承核比例和历史磁核保留比例评价归属。"""
    ids = [atom["atom_id"] for atom in region["atoms"]]
    today_flux = np.array([atom["core_flux"] for atom in region["atoms"]])
    best = 0.0
    for date, previous_ids in history:
        if date not in links:
            continue
        old, match, _ = links[date]
        selected = match[np.ix_(previous_ids, ids)]
        previous_flux = old["flux"][previous_ids]
        current_share = float(today_flux[selected.any(axis=0)].sum() / max(1.0, today_flux.sum()))
        previous_share = float(previous_flux[selected.any(axis=1)].sum() / max(1.0, previous_flux.sum()))
        if current_share >= TRACK_MIN_CURRENT_SHARE and previous_share >= TRACK_MIN_PREVIOUS_SHARE:
            score = TRACK_CURRENT_WEIGHT * current_share + TRACK_PREVIOUS_WEIGHT * previous_share
            best = max(best, score)
    return best


def polarity_flux(region):
    positive = sum(atom["core_flux"] for atom in region["atoms"] if atom["sign"] == 1)
    negative = sum(atom["core_flux"] for atom in region["atoms"] if atom["sign"] == -1)
    return {1: positive, -1: negative}


def contact_companion(primary, candidate, cores):
    """边界点旁的互补成分须有真实异号强核接触，避免扩大一般 halo。"""
    first, second = polarity_flux(primary), polarity_flux(candidate)
    leading = 1 if first[1] >= first[-1] else -1
    if (first[leading] < CONTACT_PRIMARY_POLARITY_SHARE * sum(first.values())
            or second[-leading] < CONTACT_COMPANION_POLARITY_SHARE * sum(second.values())
            or second[-leading] < CONTACT_MIN_CORE_FLUX_SHARE * sum(first.values())):
        return False
    crop = cut(envelope([primary["bbox"], candidate["bbox"]]))
    primary_ids = [atom["atom_id"] for atom in primary["atoms"] if atom["sign"] == leading]
    candidate_ids = [atom["atom_id"] for atom in candidate["atoms"] if atom["sign"] == -leading]
    near = cv2.dilate(np.isin(cores[crop], primary_ids).astype(np.uint8), ELLIPSES[CONTACT_CORE_GAP_PIX])
    return bool(np.any(near.astype(bool) & np.isin(cores[crop], candidate_ids)))


def attach_contact(matches, exact, hits, regions, cores):
    primary = [newid for newid in exact if newid in matches]
    if len(primary) != 1:
        return
    for newid, (hit, distance) in sorted(hits.items(), key=lambda entry: entry[1][1]):
        if (newid not in matches and hit == "halo" and distance <= CONTACT_POINT_DISTANCE_PIX
                and contact_companion(regions[primary[0]], regions[newid], cores)):
            matches[newid] = ("contact", 0.0)
            return


def point_matches(position, members, regions, history, links, cores):
    position_hits, continued = {}, {}
    # 最近一次实测归属优先。只有整条记录都缺乏连续性时，才回看更老的观测。
    available = [(date, ids) for date, ids in reversed(history) if date in links]
    candidates = {}
    for newid, region in regions.items():
        hit, distance = local_hit(position, members, region, newid)
        if hit:
            position_hits[newid] = (hit, distance)
        y0, x0, y1, x1 = region["bbox"]
        distance_box = max(x0 - position["x"], position["x"] - x1, 0,
                           y0 - position["y"], position["y"] - y1, 0)
        if available and distance_box <= TRACK_MAX_POINT_DISTANCE_PIX:
            candidates[newid] = region
    for previous in available:
        continued = {newid: score for newid, region in candidates.items()
                     if (score := continuation(region, [previous], links))}
        if continued:
            break
    exact = {newid: hit for newid, (hit, _) in position_hits.items() if hit != "halo"}
    matches = {newid: (exact.get(newid, "temporal"), strength) for newid, strength in continued.items()}
    fallback = {newid: (hit, 0.0) for newid, hit in exact.items()}
    if not fallback and position_hits:
        newid = min(position_hits, key=lambda key: position_hits[key][1])
        fallback = {newid: ("halo", 0.0)}
    if not continued:
        matches = fallback.copy()
    attach_contact(matches, exact, position_hits, regions, cores)
    return matches, fallback


def resolve_claims(claims):
    """同一成分先按当日点位和连续性确定主归属。"""
    direct = [item for item in claims if item[1] in ("member", "body")]
    if len(direct) >= 2:
        return {item[0] for item in direct}
    strongest = max(claims, key=lambda item: (item[2], item[1] != "halo", -int(item[0])))
    if not direct:
        return {strongest[0]}
    noaa, hit, support = direct[0]
    if (hit == "body" and strongest[2] >= TRACK_OVERRIDE_BODY_MIN_SUPPORT
            and strongest[2] >= support + TRACK_CONTEST_MARGIN):
        return {strongest[0]}
    return {noaa}


def core_latitude(region):
    return sum(atom["lat"] * atom["core_flux"] for atom in region["atoms"]) / sum(
        atom["core_flux"] for atom in region["atoms"]
    )


def separated_fallback(newid, fallback, regions):
    """自转主要改变经度。相近纬度的候选仍允许按原几何规则恢复。"""
    preferred = core_latitude(regions[newid])
    return all(abs(core_latitude(regions[other]) - preferred) >= TRACK_CONFLICT_LATITUDE_DEG for other in fallback)


def daily_associations(frame, members, regions, srs_groups, history, links):
    rows, claims = [], defaultdict(list)
    mu = fixed_disk(SIZE, RADIUS)[0]["mu"]
    for noaa, records in srs_groups.items():
        locations = sorted({record["LOCATION"].strip() for record in records})
        row = {"patch_id": f"{frame['date']}_{noaa}", "noaa": noaa, "srs_location": ";".join(locations),
               "srs_spot_area": records[0]["AREA"], "srs_mag_type": records[0]["MAG_TYPE"],
               "status": "conflicting_locations" if len(locations) > 1 else "invalid_or_backside"}
        position = srs_position(locations[0], frame["geometry"], members.shape, CONFIG) if len(locations) == 1 else None
        matches, fallback = {}, {}
        if position:
            viewing_mu = float(mu[position["iy"], position["ix"]])
            row.update(srs_x=position["x"], srs_y=position["y"], srs_mu=viewing_mu,
                       status="no_match", central=viewing_mu >= CENTRAL_MU)
            matches, fallback = point_matches(position, members, regions, history.get(noaa, ()), links, frame["cores"])
            for newid, (hit, score) in matches.items():
                claims[newid].append((noaa, hit, score))
        rows.append((row, matches, fallback))
    winners = {newid: resolve_claims(options) for newid, options in claims.items()}
    direct_winners = {newid for newid, options in claims.items()
                      if any(noaa in winners[newid] and hit in ("member", "body") for noaa, hit, _ in options)}
    occupied = defaultdict(list)
    for row, matches, fallback in rows:
        contested = []
        strong_tracks = sum(score >= TRACK_CONFLICT_MIN_SUPPORT for _, score in matches.values())
        for newid, (hit, score) in list(matches.items()):
            if row["noaa"] in winners[newid]:
                occupied[newid].append(hit)
            else:
                if (hit == "temporal" and score >= TRACK_CONFLICT_MIN_SUPPORT and newid in direct_winners
                        and separated_fallback(newid, fallback, regions)):
                    contested.append((newid, score))
                del matches[newid]
        if not contested or matches:
            continue
        newid, score = contested[0]
        # 唯一的高置信延续可保留磁结构归属，同时记录编号共享。
        if fallback and strong_tracks == 1 and score >= TRACK_SHARED_MIN_SUPPORT:
            matches[newid] = ("shared_track", score)
            row["association_state"] = "shared_track"
            occupied[newid].append("shared_track")
        else:
            row["status"] = "ambiguous_identity"
    for row, matches, fallback in rows:
        # 未解决的冲突不回退到远处磁斑，也不更新该编号的历史。
        if matches or row["status"] == "ambiguous_identity":
            continue
        # 竞争失去历史成分时，仍可由当天直接命中的可用主体重建。
        for newid, (hit, score) in fallback.items():
            direct = hit in ("member", "body")
            if not occupied[newid] or (direct and all(h in ("member", "body") for h in occupied[newid])):
                matches[newid] = (hit, score)
                occupied[newid].append(hit)
    return [(row, matches) for row, matches, _ in rows]


def make_noaa_patches(frame, members, regions, rows):
    if not any(matches for _, matches in rows):
        return {}
    gray = load_gray(frame["image"])
    fixed = fixed_disk(SIZE, RADIUS)[0]
    grids = solar_coordinates(fixed, members, frame["geometry"], CONFIG)
    arrays = {}
    for row, matches in rows:
        if not matches:
            continue
        selected = [regions[newid] for newid in sorted(matches)]
        rect = envelope([region["bbox"] for region in selected])
        crop = cut(rect)
        labels = members[crop]
        atom_ids = row.get("source_atoms")
        member = np.isin(frame["atom_labels"][crop], atom_ids) if atom_ids is not None else np.isin(labels, list(matches))
        allowed = (fixed["mu"][crop] >= BODY_MIN_MU) & ((labels == 0) | member)
        body, coverage = body_for(member, frame["cores"][crop] > 0, allowed)
        used = body | member
        yy, xx = np.nonzero(used)
        inner = [int(yy.min()), int(xx.min()), int(yy.max()) + 1, int(xx.max()) + 1]
        box = [rect[0] + inner[0], rect[1] + inner[1], rect[0] + inner[2], rect[1] + inner[3]]
        crop, sub = cut(box), cut(inner)
        member = member[sub]
        patch_key = row["patch_id"]
        arrays[f"{patch_key}_gray"] = gray[crop]
        arrays[f"{patch_key}_body"] = body[sub]
        arrays[f"{patch_key}_source"] = np.where(member, members[crop], 0)
        arrays[f"{patch_key}_atoms"] = np.where(member, frame["atom_labels"][crop], 0)
        arrays[f"{patch_key}_cores"] = np.where(member, frame["cores"][crop], 0)
        atoms = [atom for region in selected for atom in region["atoms"]]
        if atom_ids is not None:
            atoms = [atom for atom in atoms if atom["atom_id"] in atom_ids]
        row.update(measurements(member, gray[crop], crop_grids(grids, crop), atoms, box[:2]))
        row.update(status="matched", source_newids=";".join(map(str, sorted(matches))),
                   component_count=len(matches), bbox=box, body_area=int(body.sum()),
                   body_member_coverage=coverage, temporal_support=max(score for _, score in matches.values()))
    return arrays


def publish(folder, filename, arrays, metadata):
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as temporary:
        pending = Path(temporary)
        write_metadata(pending, metadata)
        if arrays:
            np.savez_compressed(pending / filename, **arrays)
            (pending / filename).replace(folder / filename)
        elif arrays is not None:
            (folder / filename).unlink(missing_ok=True)
        (pending / "record.json").replace(folder / "record.json")


def unchanged_patches(folder, common, rows):
    """测量成员及点位相同的日期复用上版像素，并保留原预览时标。"""
    path = folder / "record.json"
    if not path.is_file():
        return None
    old = read_metadata(folder)
    old_promoted = {int(key): value for key, value in old.get("promoted", {}).items()}
    if (old.get("version") not in ("5.4-survey-2.1", "5.4-survey-2.2", "5.4-survey-2.3", "5.4-survey-2.4",
                                  "5.4-survey-2.5", "5.4-survey-2.6", "5.4-survey-2.7", CROWDED_VERSION, VERSION)
            or old.get("image") != common["image"]
            or old.get("raw_version") != common.get("raw_version")
            or old_promoted != common["promoted"]):
        return None
    lookup = {row["patch_id"]: row for row in old["parameters"]}
    if len(lookup) != len(rows):
        return None
    for row, matches in rows:
        previous = lookup.get(row["patch_id"], {})
        if any(previous.get(field) != row.get(field) for field in ("srs_x", "srs_y")):
            return None
        if previous.get("source_newids", "") != ";".join(map(str, sorted(matches))):
            return None
        if previous.get("source_atoms") != row.get("source_atoms"):
            return None
    if any(matches for _, matches in rows) and not (folder / "patches.npz").is_file():
        return None
    for row, matches in rows:
        if matches:
            current = dict(row)
            row.update(lookup[row["patch_id"]])
            row.pop("association_state", None)
            row.pop("srs_territory_added", None)
            row.pop("crowding_pruned_atoms", None)
            row.update(current, status="matched", temporal_support=max(score for _, score in matches.values()))
    return old.get("preview_basis_ns", path.stat().st_mtime_ns)


def save_day(frame, members, regions, promoted, rows, body_dir, noaa_dir, force_body, version=VERSION):
    date = frame["date"]
    common = {name: frame[name] for name in ("date", "sensor", "image")}
    common.update(promoted=promoted, raw_version=frame.get("raw_version"))
    body_folder = date_folder(body_dir, date)
    if (force_body or not (body_folder / "record.json").is_file()
            or not body_is_current(read_metadata(body_folder), promoted, frame.get("raw_version"))):
        preview = {str(newid): region["body"] for newid, region in regions.items()}
        footprints = [{"newid": newid, "bbox": region["bbox"], "member_coverage": region["coverage"],
                       "promoted": region["promoted"]} for newid, region in regions.items()]
        publish(body_folder, "body.npz", preview, {**common, "regions": footprints, "version": BODY_VERSION})
    folder = date_folder(noaa_dir, date)
    basis = None if force_body else unchanged_patches(folder, common, rows)
    arrays = None if basis is not None else make_noaa_patches(frame, members, regions, rows)
    components = [{"patch_id": row["patch_id"], "newid": newid, "hit_kind": hit, "temporal_support": score}
                  for row, matches in rows for newid, (hit, score) in matches.items()]
    publish(folder, "patches.npz", arrays,
            {**common, "parameters": [row for row, _ in rows], "components": components,
             "preview_basis_ns": time_ns() if basis is None else basis, "version": version})


def prior_item(frame):
    return {name: frame[name] for name in ("date", "number", "sensor", "geometry", "coord", "flux", "cores", "signs")}


def build_sequence(dates, target_dates, srs, body_dir, noaa_dir, force_body=False, own_dir=OWN_DIR):
    """前置历史只参与因果归属，输出阶段按日发布。"""
    archives = [(target_dates, srs, noaa_dir, VERSION, False)]
    build_catalog_sequences(dates, archives, body_dir, own_dir, force_body)
    return len(target_dates)


def resolve_day(frame, members, regions, catalog_day, history, links, anchors, crowding=False):
    rows = daily_associations(frame, members, regions, catalog_day, history, links)
    recover_atom_membership(rows, regions, frame, history, links)
    if anchors is not None:
        augment_territories(rows, regions, frame, anchors, links)
    if crowding:
        prune_crowded_membership(rows, regions, frame)
    for row, matches in rows:
        if matches:
            atom_ids = row.get("source_atoms") or sorted(atoms_in_matches(matches, regions))
            history[row["noaa"]] = [(old, ids) for old, ids in history[row["noaa"]] if old in links]
            history[row["noaa"]].append((frame["date"], atom_ids))
    return rows


def build_catalog_sequences(dates, archives, body_dir, own_dir, force_body=False, preserve_dates=()):
    """复用同一日磁核和配准，为每个目录单独保留因果历史。"""
    geometries = ephemerides(dates)
    recent = []
    histories = [(defaultdict(list), {} if enhanced else None) for _, _, _, _, enhanced in archives]
    for date in dates:
        frame = raw_frame(date, geometries[date], own_dir)
        recent = [old for old in recent if frame["number"] - old["number"] <= LINK_MAX_GAP_DAYS]
        links = links_to(frame, recent)
        promoted = promote_orphans(frame, links)
        saved = None if force_body else read_bodies(date_folder(body_dir, date), promoted, frame.get("raw_version"))
        members, regions = connected_regions(frame, promoted, saved)
        for archive, (history, anchors) in zip(archives, histories):
            targets, catalog, noaa_dir, version, _ = archive
            if date > max(targets):
                continue
            rows = resolve_day(frame, members, regions, catalog.get(date, {}), history, links, anchors,
                               crowding=version == CROWDED_VERSION)
            if date in targets:
                if date in preserve_dates:
                    folder = date_folder(noaa_dir, date)
                    frozen = read_metadata(folder)
                    frozen.update(version=version, preserved_assignment=True)
                    publish(folder, "patches.npz", None, frozen)
                else:
                    save_day(frame, members, regions, promoted, rows, body_dir, noaa_dir, force_body, version)
        recent.append(prior_item(frame))
    return sum(len(targets) for targets, _, _, _, _ in archives)
