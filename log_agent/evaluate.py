"""Metrics with baselines and moving-block bootstrap intervals (see PROTOCOL.md)."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from . import detect

KEYS = ("precision", "recall", "f1", "fpr", "roc_auc", "pr_auc")
TARGETS = {"precision": (">=", 0.80), "recall": (">=", 0.75), "f1": (">=", 0.77), "fpr": ("<=", 0.15)}


def _metrics(y, flag, score):
    m = detect.confusion(y, flag)
    if 0 < y.sum() < len(y):
        m["roc_auc"] = float(roc_auc_score(y, score))
        m["pr_auc"] = float(average_precision_score(y, score))
    return m


def report(y, flag, score, block, resamples=1000, seed=0):
    """y, flag, score: test samples in time order."""
    y, flag, score = np.asarray(y, bool), np.asarray(flag, bool), np.asarray(score, float)
    n = len(y)
    block = max(1, min(block, n // 5))
    m = _metrics(y, flag, score)
    p, q = float(y.mean()), float(flag.mean())
    m.update(samples=n, positives=int(y.sum()), prevalence=p, flag_rate=q)
    m["random_guess"] = {"precision": p, "recall": q, "f1": 2 * p * q / (p + q) if p + q else 0.0,
                         "fpr": q, "roc_auc": 0.5, "pr_auc": p}
    m["flag_everything"] = {"precision": p, "recall": 1.0, "f1": 2 * p / (1 + p), "fpr": 1.0,
                            "roc_auc": 0.5, "pr_auc": p}
    rng = np.random.default_rng(seed)
    values = {k: [] for k in KEYS}
    steps = np.arange(block)
    for _ in range(resamples):
        starts = rng.integers(0, n - block + 1, int(np.ceil(n / block)))
        idx = (starts[:, None] + steps).ravel()[:n]
        r = _metrics(y[idx], flag[idx], score[idx])
        for k in KEYS:
            if k in r:
                values[k].append(r[k])
    m["ci95"] = {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for k, v in values.items() if v}
    return m


def table(name, m):
    """Text table: value, interval, both baselines and the target."""
    out = [f"{name}: {m['samples']} test samples, {m['positives']} positive (prevalence {m['prevalence']:.3f}), "
           f"flagged {m['flag_rate']:.3f}; TP {m['tp']} FP {m['fp']} FN {m['fn']} TN {m['tn']}",
           f"  {'metric':<10}{'value':>7}  {'95% CI':<15}{'random':>7}{'flag all':>9}  target"]
    for k in KEYS:
        if k not in m:
            continue
        lo, hi = m["ci95"][k]
        target = ""
        if k in TARGETS:
            op, t = TARGETS[k]
            ok = m[k] >= t if op == ">=" else m[k] <= t
            target = f"{op} {t}  {'met' if ok else 'MISSED'}"
        out.append(f"  {k:<10}{m[k]:>7.3f}  [{lo:.3f}, {hi:.3f}] {m['random_guess'][k]:>6.3f}"
                   f"{m['flag_everything'][k]:>9.3f}  {target}")
    return "\n".join(out)
