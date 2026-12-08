"""One Isolation Forest on the dataset-agnostic features pooled across the three sources.

Group (a) features are first scaled per source with the median/IQR of that source's
train-normal windows, so that e.g. BGL's hours-long gaps and OpenStack's milliseconds
are comparable. Template-count and metric features (group b) are never pooled.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from . import detect, pipeline


def _scaled(r):
    X = r["X"][[c for c in r["X"].columns if c.startswith("a__")]].copy()
    X.attrs = {}          # drop the window bounds, which would break concat across sources
    w = r["windows"]
    fit = X[(w["split"] == "train") & r["normal"] & r["det"].usable]
    iqr = (fit.quantile(0.75) - fit.quantile(0.25)).clip(lower=0.05)
    return ((X - fit.median()) / iqr).clip(-20, 20)


def _train_normal(r, X):
    w = r["windows"]
    return X[(w["split"] == "train") & r["normal"] & r["det"].usable]


def _score(forest, X):
    return pd.Series(-forest.score_samples(X.to_numpy()), index=X.index)


def pooled_candidate(results):
    """The pooled forest as a rival final model for BGL. Same window grid, same threshold
    rule and same PRE-DECLARED selection rule as the per-source ensemble; validation only,
    then its chosen setting is evaluated on test once for reporting."""
    df = results["bgl"]["df"]
    tried = []
    for size, step in pipeline.WINDOWS["bgl"]:
        w, X, normal, det = pipeline.prepare("bgl", df, size, step)
        view = {**results, "bgl": {"windows": w, "X": X, "normal": normal, "det": det}}
        scaled = {s: _scaled(r) for s, r in view.items()}
        forest = detect.fit_forest(pd.concat([_train_normal(r, scaled[s]) for s, r in view.items()]))
        sc = _score(forest, scaled["bgl"])
        val = w.index[w["split"] == "val"]
        y = w["alerts"] > 0
        t, m = detect.best_threshold([(t, detect.confusion(y[val], sc[val] >= t)) for t in np.unique(sc[val])])
        tried.append({"window": size, "step": step, "threshold": float(t), "val": m,
                      "val_roc_auc": float(roc_auc_score(y[val], sc[val])), "_w": w, "_sc": sc})
    best = max(tried, key=lambda e: detect.selection_key(e["val"], e["val_roc_auc"]))
    w, sc = best["_w"], best["_sc"]
    test = w.index[w["split"] == "test"]
    y = w.loc[test, "alerts"] > 0
    m = detect.confusion(y, sc[test] >= best["threshold"])
    m.update(roc_auc=float(roc_auc_score(y, sc[test])), pr_auc=float(average_precision_score(y, sc[test])),
             windows=len(test), positive_windows=int(y.sum()))
    clean = [{k: v for k, v in e.items() if not k.startswith("_")} for e in tried]
    return {**{k: v for k, v in best.items() if not k.startswith("_")}, "test": m, "tried": clean}


def select_model(per_source, pooled_):
    """Choose BGL's final model from validation results only."""
    a = detect.selection_key(per_source["val"], per_source["val_roc_auc"])
    b = detect.selection_key(pooled_["val"], pooled_["val_roc_auc"])
    return "pooled generic-feature forest" if b > a else "per-source ensemble"


def pooled(results):
    """`results` holds all three sources."""
    X = {s: _scaled(r) for s, r in results.items()}
    train = {s: _train_normal(r, X[s]) for s, r in results.items()}
    forest = detect.fit_forest(pd.concat(train.values()))
    scores = {s: _score(forest, X[s]) for s in results}
    out = {"train_windows": {s: len(v) for s, v in train.items()}, "sources": {}, "scores": scores}

    for s, r in results.items():
        w = r["windows"]
        val, test = w.index[w["split"] == "val"], w.index[w["split"] == "test"]
        if "alerts" in w:
            y = w["alerts"] > 0
            cands = [(t, detect.confusion(y[val], scores[s][val] >= t))
                     for t in np.unique(scores[s][val])]
            t, _ = detect.best_threshold(cands)
            m = detect.confusion(y[test], scores[s][test] >= t)
            m.update(threshold=float(t), roc_auc=float(roc_auc_score(y[test], scores[s][test])),
                     pr_auc=float(average_precision_score(y[test], scores[s][test])))
        else:
            t = float(scores[s][val].quantile(0.95))
            m = {"threshold": t}
        flag = scores[s][test] >= t
        own = r["flags"].loc[test]
        m.update(test_flag_rate=float(flag.mean()), per_source_test_flag_rate=float(own.mean()),
                 flagged_by_both=int((flag & own).sum()), flagged_pooled=int(flag.sum()),
                 flagged_per_source=int(own.sum()),
                 spearman_with_per_source=float(scores[s][test].corr(r["scores"].loc[test, "score"],
                                                                     method="spearman")))
        out["sources"][s] = m

    # Leave BGL out: no BGL data or labels in the forest or in the threshold.
    others = [s for s in results if s != "bgl"]
    loso = detect.fit_forest(pd.concat([train[s] for s in others]))
    val_scores = pd.concat([_score(loso, X[s][results[s]["windows"]["split"] == "val"]) for s in others])
    t = float(val_scores.quantile(0.95))
    w = results["bgl"]["windows"]
    test = w.index[w["split"] == "test"]
    y = w.loc[test, "alerts"] > 0
    sc = _score(loso, X["bgl"].loc[test])
    m = detect.confusion(y, sc >= t)
    m.update(threshold=t, roc_auc=float(roc_auc_score(y, sc)), pr_auc=float(average_precision_score(y, sc)))
    out["leave_bgl_out"] = m
    return out
