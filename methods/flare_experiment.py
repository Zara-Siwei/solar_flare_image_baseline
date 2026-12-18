# -*- coding: utf-8 -*-
"""SWPC flare events, time windows and verification labels.

Liu S.W.
"""

from bisect import bisect_left
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import re
from patch_library import canonical_region, read_csv

CLASS_RANK = {letter: index for index, letter in enumerate("ABCMX")}


def load_flare_events(path, minimum_class):
    """按目录给出的 NOAA 编号和开始时间使用事件，保留原始位置和来源行。"""
    events = {}
    covered_days = set()
    for row in read_csv(path):
        try:
            report_day = datetime.fromisoformat(row["report_date"]).date()
        except ValueError:
            continue
        covered_days.add(report_day)
        match = re.fullmatch(r"([ABCMX])(\d+(?:\.\d+)?)", row["flare_class"].strip().upper())
        if not match or CLASS_RANK[match[1]] < CLASS_RANK[minimum_class]:
            continue
        try:
            onset = datetime.fromisoformat(row["start_time"])
        except ValueError:
            continue
        if onset.tzinfo is None:
            onset = onset.replace(tzinfo=timezone.utc)
        noaa = canonical_region(row["active_region"])
        event_key = (row["report_date"], row["event_id_swpc"] or row["start_time"], noaa)
        event = {**row, "noaa": noaa, "onset": onset,
                 "strength": (CLASS_RANK[match[1]], float(match[2]))}
        current = events.get(event_key)
        if current is None or (event["strength"], -onset.timestamp()) > (
            current["strength"], -current["onset"].timestamp()
        ):
            events[event_key] = event
    by_noaa = defaultdict(list)
    for event in sorted(events.values(), key=lambda item: item["onset"]):
        by_noaa[event["noaa"]].append(event)
    index = {noaa: ([event["onset"] for event in values], values) for noaa, values in by_noaa.items()}
    return index, covered_days


def interval_events(index, noaa, start, end):
    times, events = index.get(noaa, ([], []))
    return events[bisect_left(times, start):bisect_left(times, end)]


def label_interval(index, covered_days, noaa, start, end):
    events = interval_events(index, noaa, start, end)
    unknown_events = interval_events(index, "", start, end)
    day = start.date()
    final_day = (end - timedelta(microseconds=1)).date()
    complete = all(day + timedelta(days=index) in covered_days
                   for index in range((final_day - day).days + 1))
    if events:
        return "1", "positive", events, unknown_events
    if not complete:
        return "", "missing_catalog_days", events, unknown_events
    if unknown_events:
        return "", "unattributed_event", events, unknown_events
    return "0", "negative_in_catalog", events, unknown_events
