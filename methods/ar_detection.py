# -*- coding: utf-8 -*-
"""Grouping compact magnetic cores into active regions.

Liu S.W.
"""

import math
import numpy as np


def center_distance(core_a, core_b):
    """计算两个强核中心的像素距离。"""
    dx = core_a["centroid"][0] - core_b["centroid"][0]
    dy = core_a["centroid"][1] - core_b["centroid"][1]
    return math.hypot(dx, dy)


def find_mutual_pairs(cores, config):
    """用异号互为最近邻建立双极骨架，减少相邻双极被串成大区。"""
    nearest = {}
    for core in cores:
        choices = [other for other in cores if other["sign"] != core["sign"]]
        if not choices:
            continue
        other = min(choices, key=lambda item: center_distance(core, item))
        distance = center_distance(core, other)
        if distance <= config["bipolar_pair_dist_pix"]:
            nearest[core["id"]] = other["id"]

    pairs = []
    used = set()
    for core_id, other_id in nearest.items():
        if core_id in used or other_id in used:
            continue
        if nearest.get(other_id) == core_id:
            pairs.append([core_id, other_id])
            used.add(core_id)
            used.add(other_id)
    return pairs, used


def group_span(core_ids, core_by_id):
    """返回一组强核中心在 x、y 方向的跨度。"""
    xs = [core_by_id[core_id]["centroid"][0] for core_id in core_ids]
    ys = [core_by_id[core_id]["centroid"][1] for core_id in core_ids]
    return max(xs) - min(xs), max(ys) - min(ys)


def can_attach(core, group, core_by_id, config):
    """判断一个剩余强核能否并入既有区域骨架。"""
    members = [core_by_id[core_id] for core_id in group]
    same_distances = [center_distance(core, item) for item in members
                      if item["sign"] == core["sign"]]
    opposite_distances = [center_distance(core, item) for item in members
                          if item["sign"] != core["sign"]]
    nearest_same = min(same_distances) if same_distances else float("inf")
    nearest_opposite = min(opposite_distances) if opposite_distances else float("inf")

    close_enough = (nearest_same <= config["same_sign_attach_dist_pix"] or
                    nearest_opposite <= config["opposite_sign_attach_dist_pix"])
    if not close_enough:
        return False

    span_x, span_y = group_span(group + [core["id"]], core_by_id)
    return max(span_x, span_y) <= config["max_group_span_pix"]


def group_cores(cores, config):
    """
    把强核组织成活动区骨架。

    先固定互为最近邻的异号对，再吸收近邻残余强核。这样普通双极不会仅因
    中间存在第三个斑块而发生无约束链式合并。
    """
    if not cores:
        return []
    core_by_id = {core["id"]: core for core in cores}
    groups, used = find_mutual_pairs(cores, config)

    remaining = [core for core in cores if core["id"] not in used]
    remaining.sort(key=lambda item: item["smooth_flux"], reverse=True)

    for core in remaining:
        candidates = []
        for group_index, group in enumerate(groups):
            if not can_attach(core, group, core_by_id, config):
                continue
            nearest = min(center_distance(core, core_by_id[core_id]) for core_id in group)
            candidates.append((nearest, group_index))
        if candidates:
            group_index = min(candidates)[1]
            groups[group_index].append(core["id"])
        else:
            groups.append([core["id"]])

    # 近距离的骨架允许形成复合区，但合并后的总跨度始终受限，避免 A-B-C 链式吞并。
    while True:
        choices = []
        for first_index in range(len(groups)):
            for second_index in range(first_index + 1, len(groups)):
                first = groups[first_index]
                second = groups[second_index]
                combined = first + second
                span_x, span_y = group_span(combined, core_by_id)
                if max(span_x, span_y) > config["max_group_span_pix"]:
                    continue
                distance = min(
                    center_distance(core_by_id[first_id], core_by_id[second_id])
                    for first_id in first for second_id in second
                )
                first_signs = {core_by_id[core_id]["sign"] for core_id in first}
                second_signs = {core_by_id[core_id]["sign"] for core_id in second}
                both_bipolar = len(first_signs) == 2 and len(second_signs) == 2
                limit = (config["bipolar_group_merge_dist_pix"] if both_bipolar
                         else config["group_merge_dist_pix"])
                if distance <= limit:
                    choices.append((distance, first_index, second_index))
        if not choices:
            break
        distance, first_index, second_index = min(choices)
        groups[first_index] = groups[first_index] + groups[second_index]
        del groups[second_index]

    groups.sort(key=lambda group: min(group))
    return groups
