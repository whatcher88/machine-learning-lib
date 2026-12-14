"""Weighted binary operating point and diagnostics at a shared threshold."""

import numpy as np

SELECT = object()
POLICY = {
    "version": 1,
    "policy": "nearest",
    "target_fpr": 0.01,
    "threshold_rule": ">=",
    "tie_break": "highest_recall",
}


def _nearest(y, p, weights):
    # Admit a whole score tie or none of it. The first candidate takes no actions,
    # even if the maximum score is 1.0. Zero-weight rows cannot set a threshold.
    active = np.flatnonzero(weights > 0)
    order = active[np.argsort(-p[active], kind="stable")]
    end = np.r_[np.diff(p[order]) != 0, True]
    thresholds = np.r_[np.nextafter(p.max(), np.inf), p[order][end]]
    tp = np.r_[0, np.cumsum(weights[order] * y[order])[end]]
    fp = np.r_[0, np.cumsum(weights[order] * ~y[order])[end]]
    distance = abs(fp / fp[-1] - POLICY["target_fpr"])
    nearest = np.flatnonzero(np.isclose(distance, distance.min(), atol=1e-15, rtol=0))
    # True-positive mass orders recall, with the highest threshold as the final tie-break.
    return float(thresholds[nearest[np.argmax(tp[nearest])]])


def measure(y, p, weights, threshold):
    positive = weights[y].sum()
    negative = weights[~y].sum()
    if threshold is SELECT:
        threshold = _nearest(y, p, weights) if negative else None
    actions = p >= threshold if threshold is not None else None
    reason = None
    if not len(y):
        reason = "empty segment"
    elif not positive and not negative:
        reason = "zero total weight"
    elif actions is None:
        reason = "unavailable threshold" if negative else "no negatives"
    elif not positive:
        reason = "no positives"
    return {
        **POLICY,
        "metric": "recall_at_1pct_fpr",
        "threshold": threshold,
        "positive_rows": int(y.sum()),
        "negative_rows": int((~y).sum()),
        "positive_weight": float(positive),
        "negative_weight": float(negative),
        "action_rows": int(actions.sum()) if actions is not None else None,
        "action_share": (
            float(np.average(actions, weights=weights))
            if actions is not None and (negative or positive) else None
        ),
        "missed_value": float(weights[y & ~actions].sum()) if actions is not None else None,
        "fpr_reason": (
            "no negatives" if not negative else "unavailable threshold" if actions is None else None
        ),
        "achieved_fpr": (
            float(weights[~y & actions].sum() / negative)
            if negative and actions is not None else None
        ),
        "recall": float(weights[y & actions].sum() / positive) if reason is None else None,
        "status": "undefined" if reason else "ok",
        "reason": reason,
    }
