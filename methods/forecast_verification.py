# -*- coding: utf-8 -*-
"""Binary contingency counts and forecast skill scores.

Liu S.W.
"""

import numpy as np


def ratio(numerator, denominator):
    return numerator / denominator if denominator else float("nan")


def contingency_scores(tp, tn, fp, fn):
    positives, negatives = tp + fn, tn + fp
    alerts, quiet = tp + fp, tn + fn
    recall = ratio(tp, positives)
    fpr = ratio(fp, negatives)
    # HSS 用观察与预报各自的边际频数估计机会命中。
    hss = ratio(2 * (tp * tn - fp * fn), positives * quiet + negatives * alerts)
    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn, "alerts": alerts,
        "recall": recall, "fpr": fpr, "precision": ratio(tp, alerts), "far": ratio(fp, alerts),
        "accuracy": ratio(tp + tn, positives + negatives), "f1": ratio(2 * tp, positives + alerts),
        "csi": ratio(tp, tp + fp + fn), "hss": hss, "tss": recall - fpr,
    }


def binary_scores(labels, scores, cutoffs):
    positive, negative = labels == 1, labels == 0
    alarm = scores >= cutoffs
    tp = int(np.count_nonzero(alarm & positive))
    tn = int(np.count_nonzero(~alarm & negative))
    fp = int(np.count_nonzero(alarm & negative))
    fn = int(np.count_nonzero(~alarm & positive))
    return contingency_scores(tp, tn, fp, fn)
