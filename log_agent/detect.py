"""Detectors and the causal "rolling baseline" loop.

For each block of REFIT windows:
  1. baseline = the most recent BASELINE windows that were NOT flagged (and end before the block)
  2. fit an Isolation Forest (and the template vocabulary) on that baseline
  3. forest score is re-normalised against the baseline's own scores (robust z), which removes drift
  4. spike score = rolling z of event / error / warn rate against the preceding windows
  5. ensemble = mean of the two scores' causal ranks among the scores of PREVIOUS windows
     (seeded with the train-period out-of-sample scores; `rank_window` limits how far back)
  6. only unflagged windows are admitted into the baseline
No labels are used after the train split.
"""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from . import features as F

SEED = 42
TREES = 100
BASELINE = 60          # windows in the rolling baseline
MIN_BASELINE = 15
REFIT = 5              # windows scored by each fitted forest
SPIKE_HISTORY = 30
MAX_STREAK = 20        # after this many flags in a row, accept the new regime into the baseline
SPIKE_SIGNALS = {"a__error_rate": 0.05, "a__warn_rate": 0.05, "a__event_rate_log": 0.5}


def fit_forest(X):
    return IsolationForest(n_estimators=TREES, max_samples=min(256, len(X)),
                           random_state=SEED).fit(X.to_numpy())


def robust_z(raw, base_raw):
    med = np.median(base_raw)
    mad = 1.4826 * np.median(np.abs(base_raw - med))
    return (raw - med) / max(mad, 0.01)


def spike_scores(X):
    """Causal: window k is compared with windows that ended at or before k started."""
    out = {}
    for name, floor in SPIKE_SIGNALS.items():
        out[name] = np.zeros(len(X))
    ends, starts = X.attrs["end"], X.attrs["start"]
    for k in range(len(X)):
        hist = np.flatnonzero(ends <= starts[k])[-SPIKE_HISTORY:]
        if len(hist) < 5:
            continue
        for name, floor in SPIKE_SIGNALS.items():
            v = X[name].to_numpy()
            out[name][k] = (v[k] - v[hist].mean()) / max(v[hist].std(), floor)
    z = pd.DataFrame(out, index=X.index)
    return z.max(axis=1).clip(lower=0), z


def ecdf(ref, x):
    if len(ref) == 0:
        return 0.5
    ref = np.sort(ref)
    return np.searchsorted(ref, x, side="left") / len(ref)


class Detector:
    """Sequential detector for one source. `normal` marks windows with no labelled
    alert; it is only read inside the train split."""

    def __init__(self, df, windows, X, normal, adaptive=True, rank_window=0,
                 baseline=BASELINE, refit=REFIT, min_baseline=MIN_BASELINE):
        self.baseline_size, self.refit, self.min_baseline = baseline, refit, min_baseline
        self.rank_window = rank_window      # 0 = all previous scores, N = the last N
        self.df, self.windows, self.X = df, windows, X
        self.normal = normal
        self.adaptive = adaptive
        X.attrs = {"start": windows["start"].to_numpy(), "end": windows["end"].to_numpy()}
        self.spike, self.spike_signals = spike_scores(X)
        self.usable = windows["start"] >= F.BURN_IN
        self.rows, self.models = {}, {}
        self._fits, self._scored = {}, {}
        self._reference()

    def _fit(self, base):
        """Cached: many candidate thresholds lead to the same baseline."""
        key = tuple(base)
        if key not in self._fits:
            self._fits[key] = self._fit_new(base)
        return self._fits[key]

    def _fit_new(self, base):
        vocab = F.vocabulary(self.df, self.windows, base)
        Xb = self.matrix(base, vocab)
        forest = fit_forest(Xb)
        return {"forest": forest, "vocab": vocab, "baseline": Xb,
                "base_raw": -forest.score_samples(Xb.to_numpy())}

    def matrix(self, idx, vocab):
        return pd.concat([self.X.loc[list(idx)], F.template_counts(self.df, self.windows, idx, vocab)], axis=1)

    def _past(self, pool, first_start):
        """The most recent baseline_size pool windows that ended before first_start."""
        ends, found = self.X.attrs["end"], []
        for k in reversed(pool):
            if ends[k] <= first_start:
                found.append(k)
                if len(found) == self.baseline_size:
                    break
        return found[::-1]

    def _score_block(self, model, block):
        key = (id(model), tuple(block))
        if key not in self._scored:
            raw = -model["forest"].score_samples(self.matrix(block, model["vocab"]).to_numpy())
            self._scored[key] = raw, robust_z(raw, model["base_raw"])
        return self._scored[key]

    def clear_cache(self):
        self._fits, self._scored = {}, {}

    def _reference(self):
        """Walk through train, scoring each block with a model fitted on earlier normal
        windows. These out-of-sample scores are the reference for the ranks."""
        train = [k for k in self.windows.index if self.windows.at[k, "split"] == "train" and self.usable[k]]
        self.pool = []
        ref_if, ref_sp, self.train_scored = [], [], []
        for i in range(0, len(train), self.refit):
            block = train[i:i + self.refit]
            base = self._past(self.pool, self.windows.at[block[0], "start"])
            if len(base) >= self.min_baseline:
                model = self._fit(base)
                _, z = self._score_block(model, block)
                for k, zk in zip(block, z):
                    self.train_scored.append((k, zk, model))
                    if self.normal[k]:
                        ref_if.append(zk)
                        ref_sp.append(self.spike[k])
            self.pool += [k for k in block if self.normal[k]]
        self.ref_if, self.ref_sp = np.array(ref_if), np.array(ref_sp)
        for k, zk, model in self.train_scored:
            self.rows[k] = self._row(k, zk)
            self.models[k] = model
        self.static_model = None if self.adaptive else self._fit(self.pool[-self.baseline_size:])
        self.pool_after_train = list(self.pool)

    def _row(self, k, z_if, hist_if=None, hist_sp=None):
        hist_if = self.ref_if if hist_if is None else hist_if[-self.rank_window:]
        hist_sp = self.ref_sp if hist_sp is None else hist_sp[-self.rank_window:]
        r_if, r_sp = float(ecdf(hist_if, z_if)), float(ecdf(hist_sp, self.spike[k]))
        return {"if_z": float(z_if), "spike_z": float(self.spike[k]), "if_rank": r_if,
                "spike_rank": r_sp, "score": (r_if + r_sp) / 2}

    def run(self, threshold, splits=("val", "test"), mode="ensemble"):
        """Score the given splits in time order. `mode` picks the score that is thresholded."""
        key = {"ensemble": "score", "forest": "if_rank", "spike": "spike_rank"}[mode]
        idx = [k for k in self.windows.index if self.windows.at[k, "split"] in splits]
        pool, streak, flags = list(self.pool_after_train), 0, {}
        hist_if, hist_sp = list(self.ref_if), list(self.ref_sp)      # [-0:] is the whole list
        self.block_log = []
        for i in range(0, len(idx), self.refit):
            block = idx[i:i + self.refit]
            started = time.perf_counter()
            if self.adaptive:
                model = self._fit(self._past(pool, self.windows.at[block[0], "start"]))
            else:
                model = self.static_model
            _, z = self._score_block(model, block)
            for k, zk in zip(block, z):
                self.rows[k] = self._row(k, zk, hist_if, hist_sp)
                hist_if.append(zk)
                hist_sp.append(self.spike[k])
                self.models[k] = model
                flags[k] = self.rows[k][key] >= threshold
                streak = streak + 1 if flags[k] else 0
                if not flags[k] or streak > MAX_STREAK:
                    pool.append(k)
            self.block_log.append((tuple(block), time.perf_counter() - started))
        return pd.Series(flags, dtype=bool)

    def lookups(self):
        """(first line position of each template, template id -> text), computed once."""
        if not hasattr(self, "_lookups"):
            first, text = {}, {}
            for i, (t, s) in enumerate(zip(self.df["event_template_id"], self.df["template"])):
                first.setdefault(t, i)
                text[t] = s
            self._lookups = first, text
        return self._lookups

    def scores(self):
        return pd.DataFrame.from_dict(self.rows, orient="index").sort_index()


def confusion(y, flag):
    y, flag = np.asarray(y, bool), np.asarray(flag, bool)
    tp, fp = int((y & flag).sum()), int((~y & flag).sum())
    fn, tn = int((y & ~flag).sum()), int((~y & ~flag).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "fpr": fp / (fp + tn) if fp + tn else 0.0}


THRESHOLDS = [round(t, 3) for t in np.arange(0.50, 0.9901, 0.01)]
MAX_FPR = 0.15


def selection_key(val, roc_auc):
    """PRE-DECLARED rule for choosing a configuration or model on the validation slice:
    FPR <= 0.15 first, then highest F1, then highest ROC-AUC."""
    return (val["fpr"] <= MAX_FPR, val["f1"], roc_auc)


def best_threshold(candidates):
    """candidates: [(threshold, confusion)]. Best F1 with FPR <= target; ties go to the middle."""
    ok = [c for c in candidates if c[1]["fpr"] <= MAX_FPR] or candidates
    top = max(c[1]["f1"] for c in ok)
    tied = [c for c in ok if c[1]["f1"] == top]
    return tied[len(tied) // 2]
