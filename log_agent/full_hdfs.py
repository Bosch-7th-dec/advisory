"""Full HDFS_v1 under PROTOCOL.md: one block = one sample.
Isolation Forest on per-block counts vs a DeepLog-style next-event LSTM."""
import time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from torch import nn

from . import detect, evaluate, explain, full_data

HISTORY, EPOCHS, BATCH, SEED = 10, 40, 512, 42


def _log(msg, t0):
    print(f"  [hdfs {time.time() - t0:6.0f}s] {msg}", flush=True)


class Blocks:
    """Block sequences, ordered by the time of each block's first line."""

    def __init__(self, d):
        self.d = d
        order = np.lexsort((d["pair_line"], d["pair_block"]))
        block, line = d["pair_block"][order], d["pair_line"][order]
        starts = np.flatnonzero(np.diff(block, prepend=-1))
        lengths = np.diff(starts, append=len(block))
        keep = d["label"][block[starts]] >= 0                     # blocks without a label are left out
        self.unlabelled = int((~keep).sum())
        first_time = d["time"][line[starts]]
        by_time = np.lexsort((line[starts], first_time))
        by_time = by_time[keep[by_time]]
        self.id = block[starts][by_time]
        self.lengths = lengths[by_time]
        self.starts = np.concatenate([[0], np.cumsum(self.lengths)[:-1]])
        gather = np.repeat(starts[by_time] - self.starts, self.lengths) + np.arange(self.lengths.sum())
        self.line = line[gather]                                   # concatenated block sequences
        self.owner = np.repeat(np.arange(len(self.id)), self.lengths)
        self.y = d["label"][self.id].astype(bool)
        n = len(self.id)
        a, b = int(n * 0.5), int(n * 0.7)
        self.split = {"train": np.arange(a), "val": np.arange(a, b), "test": np.arange(b, n)}


def event_vocabulary(blocks):
    normal_train = ~blocks.y & (np.arange(len(blocks.y)) < len(blocks.split["train"]))
    return np.unique(blocks.d["tpl"][blocks.line[normal_train[blocks.owner]]]), normal_train


def features(blocks, vocab):
    """Event counts + generic block features, for every block (vectorised)."""
    d, owner, line = blocks.d, blocks.owner, blocks.line
    n, v = len(blocks.id), len(vocab)
    tpl = d["tpl"][line]
    pos = np.searchsorted(vocab, tpl)
    code = np.where((pos < v) & (vocab[np.minimum(pos, v - 1)] == tpl), pos, v)
    counts = np.zeros((n, v + 1), np.float32)
    np.add.at(counts, (owner, code), 1)
    size = blocks.lengths.astype(float)
    share = counts / size[:, None]
    entropy = -(share * np.log2(np.where(share > 0, share, 1))).sum(axis=1)
    t = d["time"][line].astype(float)
    gap = np.diff(t, prepend=t[0])
    gap[blocks.starts] = 0
    gap = np.abs(gap)
    warn = np.bincount(owner, weights=d["warn"][line], minlength=n)
    duration = t[blocks.starts + blocks.lengths - 1] - t[blocks.starts]
    generic = np.column_stack([
        np.log1p(size), (counts > 0).sum(axis=1), entropy, warn / size, np.log1p(np.abs(duration)),
        np.log1p(np.bincount(owner, weights=gap, minlength=n) / size), np.log1p(np.maximum.reduceat(gap, blocks.starts))])
    names = [f"count__T{t_}" for t_ in vocab] + ["count__OTHER", "events_log", "distinct_events", "entropy",
                                                  "warn_share", "duration_log", "mean_gap_log", "max_gap_log"]
    return np.column_stack([counts, generic]).astype(np.float32), names, code


def meaning(name, templates):
    if name == "count__OTHER":
        return "events never seen in normal training blocks"
    if name.startswith("count__"):
        return f"count of {name[7:]} '{templates.get(int(name[8:]), '')[:80]}'"
    return {"events_log": "number of events (log)", "distinct_events": "distinct events", "entropy": "event mix entropy",
            "warn_share": "share of WARN lines", "duration_log": "block lifetime (log s)",
            "mean_gap_log": "mean gap between events (log s)", "max_gap_log": "longest gap (log s)"}[name]


class DeepLog(nn.Module):
    def __init__(self, v):
        super().__init__()
        self.embed = nn.Embedding(v + 2, 32)          # 0 = padding, v+1 = unknown
        self.lstm = nn.LSTM(32, 64, num_layers=2, batch_first=True)
        self.out = nn.Linear(64, v)

    def forward(self, x):
        return self.out(self.lstm(self.embed(x))[0][:, -1])


def pairs(blocks, code, v):
    """(history of HISTORY events, next event) at every position. Tokens: event c -> c+1."""
    token = (code + 1).astype(np.int16)                # unknown code v -> v+1
    n = len(token)
    out = np.zeros((n, HISTORY + 1), np.int16)
    out[:, HISTORY] = token
    first = blocks.starts[blocks.owner]
    for back in range(1, HISTORY + 1):
        ok = np.arange(n) - back >= first
        out[ok, HISTORY - back] = token[np.flatnonzero(ok) - back]
    return out


def unique_rows(a):
    view = np.ascontiguousarray(a).view(np.dtype((np.void, a.dtype.itemsize * a.shape[1])))
    _, index, inverse, count = np.unique(view.ravel(), return_index=True, return_inverse=True, return_counts=True)
    return a[index], inverse.ravel(), count


def train(model, rows, counts, v, t0, epochs=EPOCHS):
    rows = rows[(rows[:, -1] >= 1) & (rows[:, -1] <= v)]
    x = torch.from_numpy(rows[:, :-1].astype(np.int64))
    y = torch.from_numpy(rows[:, -1].astype(np.int64) - 1)
    w = torch.from_numpy((counts / counts.mean()).astype(np.float32))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss(reduction="none")
    generator = torch.Generator().manual_seed(SEED)
    model.train()
    for epoch in range(epochs):
        total = 0.0
        for idx in torch.randperm(len(x), generator=generator).split(BATCH):
            opt.zero_grad()
            loss = (loss_fn(model(x[idx]), y[idx]) * w[idx]).sum() / w[idx].sum()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * float(w[idx].sum())
        if epoch % 5 == 0 or epoch == epochs - 1:
            _log(f"DeepLog epoch {epoch + 1}/{epochs}: loss {total / float(w.sum()):.4f} on {len(x)} distinct pairs", t0)
    model.eval()


@torch.no_grad()
def ranks(model, rows, v):
    """For each distinct (history, next): how many events the model ranks above the observed one.
    An event never seen in training gets rank v (outside every top-k)."""
    out = np.full(len(rows), v, np.int16)
    known = np.flatnonzero((rows[:, -1] >= 1) & (rows[:, -1] <= v))
    for i in range(0, len(known), 4096):
        part = known[i:i + 4096]
        prob = torch.softmax(model(torch.from_numpy(rows[part, :-1].astype(np.int64))), dim=1)
        true = torch.from_numpy(rows[part, -1].astype(np.int64) - 1)
        out[part] = (prob > prob.gather(1, true[:, None])).sum(dim=1).numpy()
    return out


def _threshold(y, score, grid):
    return detect.best_threshold([(t, detect.confusion(y, score >= t)) for t in grid])


def explain_forest(blocks, X, names, forest, base, rows, scores, threshold, templates, raw):
    model = {"forest": forest, "baseline": pd.DataFrame(base), "base_raw": -forest.score_samples(base)}
    explain._shap_towards_anomaly(model, base[:1])             # builds the explainer, fixes the sign
    values = model["sign"] * np.asarray(model["explainer"].shap_values(X[rows], check_additivity=False))
    mean = base.mean(axis=0)
    std = np.maximum(base.std(axis=0), np.where([n.startswith("count__") for n in names], 0.5, 0.25))
    out = []
    for row, contrib in zip(rows, values):
        z = np.clip((X[row] - mean) / std, -50, 50)

        def feature(i):
            return {"name": names[i], "meaning": meaning(names[i], templates), "value": float(X[row, i]),
                    "baseline_mean": float(mean[i]), "baseline_std": float(std[i]), "z": float(z[i]),
                    "shap": float(contrib[i])}

        top = [feature(i) for i in np.argsort(-contrib)[:5]]
        total = float(np.abs(z).sum()) or 1.0
        breakdown = [{**feature(i), "share_of_total_abs_z": float(abs(z[i]) / total)} for i in np.argsort(-np.abs(z))[:5]]
        s, n = blocks.starts[row], blocks.lengths[row]
        lines = blocks.line[s:s + n]
        tpl = blocks.d["tpl"][lines]
        wanted = [int(f["name"][8:]) for f in top if f["name"].startswith("count__T") and f["value"] > 0]
        picked = [int(lines[np.flatnonzero(tpl == t)[0]]) for t in wanted if (tpl == t).any()][:3]
        picked = picked or [int(x) for x in lines[:3]]
        out.append({"model": "isolation forest", "block_id": str(blocks.d["block_name"][blocks.id[row]]),
                    "score": float(scores[row]), "threshold": float(threshold), "events": int(n),
                    "true_label": "Anomaly" if blocks.y[row] else "Normal",
                    "top_features": top, "z_breakdown": breakdown,
                    "evidence": [{"line": i + 1, "raw_line": raw[i]} for i in picked],
                    "summary": f"Block scored {scores[row]:.3f} (threshold {threshold:.3f}). Drivers: "
                               + "; ".join(f"{f['meaning']} = {f['value']:.3g} (usual {f['baseline_mean']:.3g})"
                                           for f in top[:3]) + "."})
    return out


@torch.no_grad()
def explain_deeplog(blocks, model, vocab, all_pairs, position_rank, rows, k, templates, raw):
    name = lambda tok: ("(block start)" if tok == 0 else "(never seen in training)" if tok > len(vocab)
                        else f"T{vocab[tok - 1]} {templates.get(int(vocab[tok - 1]), '')[:90]}")
    first_bad = []
    for row in rows:
        s, n = blocks.starts[row], blocks.lengths[row]
        first_bad.append(s + int(np.argmax(position_rank[s:s + n] >= k)))
    prob = []
    for i in range(0, len(first_bad), 4096):
        x = torch.from_numpy(all_pairs[first_bad[i:i + 4096], :-1].astype(np.int64))
        prob.append(torch.softmax(model(x), dim=1).numpy())
    prob = np.concatenate(prob) if prob else np.zeros((0, len(vocab)))
    out = []
    for row, p, pr in zip(rows, first_bad, prob):
        s = blocks.starts[row]
        before = list(range(max(s, p - HISTORY), p))
        observed = int(all_pairs[p, -1])
        best = np.argsort(-pr)[:k]
        line = int(blocks.line[p])
        out.append({"model": "deeplog", "block_id": str(blocks.d["block_name"][blocks.id[row]]), "k": int(k),
                    "events": int(blocks.lengths[row]), "true_label": "Anomaly" if blocks.y[row] else "Normal",
                    "offending_position": int(p - s + 1), "offending_event": name(observed),
                    "offending_probability": float(pr[observed - 1]) if 1 <= observed <= len(vocab) else 0.0,
                    "expected_top_k": [{"event": name(int(i) + 1), "probability": float(pr[i])} for i in best],
                    "preceding_events": [name(int(all_pairs[q, -1])) for q in before],
                    "offending_line": {"line": line + 1, "raw_line": raw[line]},
                    "preceding_lines": [{"line": int(blocks.line[q]) + 1, "raw_line": raw[int(blocks.line[q])]} for q in before],
                    "summary": f"Event {p - s + 1} of the block, {name(observed)}, is not among the {k} events "
                               f"the model expects after the {len(before)} before it (most likely: "
                               f"{name(int(best[0]) + 1)}, p={pr[best[0]]:.2f})."})
    return out


def run(path=None, labels=None, epochs=EPOCHS, resamples=1000, trees=200, models_dir=None):
    t0 = time.time()
    torch.manual_seed(SEED)
    d = full_data.load_hdfs(path, labels)
    templates = dict(zip(d["template_id"].tolist(), d["template_text"].tolist()))
    blocks = Blocks(d)
    y, split = blocks.y, blocks.split
    val, test = split["val"], split["test"]
    held = np.concatenate([val, test])
    info = {sp: {"blocks": int(len(i)), "anomalous": int(y[i].sum()), "prevalence": float(y[i].mean())}
            for sp, i in split.items()}
    _log(f"{len(d['time'])} lines, {len(y)} labelled blocks ({blocks.unlabelled} without label), "
         f"{len(templates)} templates; split {info}", t0)

    vocab, normal_train = event_vocabulary(blocks)
    X, names, code = features(blocks, vocab)
    train_rows = np.flatnonzero(normal_train)

    # ---- model A: isolation forest ----
    forest = IsolationForest(n_estimators=trees, max_samples=min(256, len(train_rows)),
                             random_state=SEED).fit(X[train_rows])
    score_a = np.full(len(y), np.nan)
    score_a[val] = -forest.score_samples(X[val])
    grid = np.unique(np.quantile(score_a[val], np.linspace(0, 1, 2000)))
    t_a, m_a = _threshold(y[val], score_a[val], grid)
    auc_a = float(roc_auc_score(y[val], score_a[val]))
    _log(f"forest: threshold {t_a:.4f}, val F1 {m_a['f1']:.3f} FPR {m_a['fpr']:.3f}", t0)

    # ---- model B: DeepLog ----
    v = len(vocab)
    all_pairs = pairs(blocks, code, v)
    distinct, inverse, _ = unique_rows(all_pairs)
    train_count = np.bincount(inverse[normal_train[blocks.owner]], minlength=len(distinct))
    model = DeepLog(v)
    t_train = time.time()
    train(model, distinct[train_count > 0], train_count[train_count > 0], v, t0, epochs)
    train_s = time.time() - t_train
    position_rank = ranks(model, distinct, v)[inverse]
    score_b = np.maximum.reduceat(position_rank, blocks.starts).astype(float)
    k, m_b = _threshold(y[val], score_b[val], list(range(1, v + 1)))
    auc_b = float(roc_auc_score(y[val], score_b[val]))
    _log(f"DeepLog: k={k}, val F1 {m_b['f1']:.3f} FPR {m_b['fpr']:.3f}", t0)
    final = ("deeplog" if detect.selection_key(m_b, auc_b) > detect.selection_key(m_a, auc_a)
             else "isolation forest")
    _log(f"selected on validation: {final}", t0)

    # ---- test, once ----
    score_a[test] = -forest.score_samples(X[test])
    flag = {"isolation forest": score_a >= t_a, "deeplog": score_b >= k}
    score = {"isolation forest": score_a, "deeplog": score_b}
    models = {m: evaluate.report(y[test], flag[m][test], score[m][test], 1000, resamples) for m in flag}
    _log("test scored; explaining flagged blocks", t0)

    # ---- explanations for every flagged validation and test block, both models ----
    rows_a = held[flag["isolation forest"][held]]
    rows_b = held[flag["deeplog"][held]]
    need = []
    for row in np.union1d(rows_a, rows_b):
        s, n = blocks.starts[row], blocks.lengths[row]
        need.append(blocks.line[s:s + n])
    raw = full_data.raw_lines(str(d["log_path"]), d["offset"], np.concatenate(need) if need else [])
    base = X[np.random.default_rng(0).choice(train_rows, min(2000, len(train_rows)), replace=False)]
    ex_a = explain_forest(blocks, X, names, forest, base, rows_a, score_a, t_a, templates, raw) if len(rows_a) else []
    ex_b = explain_deeplog(blocks, model, vocab, all_pairs, position_rank, rows_b, k, templates, raw)
    coverage = {
        "isolation forest": sum(bool(x["top_features"] and x["z_breakdown"] and x["evidence"]) for x in ex_a) / max(len(rows_a), 1),
        "deeplog": sum(bool(x["expected_top_k"] and x["offending_line"]["raw_line"]) for x in ex_b) / max(len(rows_b), 1)}
    _log(f"explained {len(ex_a)} forest and {len(ex_b)} DeepLog flags", t0)

    latency = {m: _latency(m, blocks, X, forest, base, score_a, t_a, model, vocab, all_pairs, k, flag, test,
                           templates, raw, names, code) for m in flag}
    result = {
        "dataset": "hdfs", "unit": "one block id", "lines": int(len(d["time"])), "templates": len(templates),
        "events_in_normal_train": int(v), "unlabelled_blocks_left_out": blocks.unlabelled, "split": info,
        "selected": final,
        "validation": {"isolation forest": {"threshold": float(t_a), "val": m_a, "val_roc_auc": auc_a},
                       "deeplog": {"k": int(k), "val": m_b, "val_roc_auc": auc_b, "train_seconds": train_s}},
        "test": models, "xai_coverage": coverage, "latency": latency,
        "flagged": {"isolation forest": int(len(rows_a)), "deeplog": int(len(rows_b))},
    }
    if models_dir is not None:
        models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({"forest": forest, "threshold": float(t_a), "feature_names": names, "vocab": vocab,
                     "templates": templates}, models_dir / "hdfs_forest.joblib")
        torch.save({"state_dict": model.state_dict(), "vocab": vocab.tolist(), "k": int(k), "history": HISTORY},
                   models_dir / "hdfs_deeplog.pt")
    _log("done", t0)
    return result, ex_a + ex_b


def _latency(which, blocks, X, forest, base, score_a, t_a, model, vocab, all_pairs, k, flag, test, templates, raw,
             names, code):
    """Whole test batch (score + explain, features already built) and one new block at a time."""
    v = len(vocab)
    rows = test[flag[which][test]]
    t = time.perf_counter()
    if which == "isolation forest":
        forest.score_samples(X[test])
        if len(rows):
            explain_forest(blocks, X, names, forest, base, rows, score_a, t_a, templates, raw)
    else:
        mask = np.zeros(len(blocks.y), bool)
        mask[test] = True
        distinct, inverse, _ = unique_rows(all_pairs[mask[blocks.owner]])
        position_rank = np.zeros(len(blocks.owner), np.int16)
        position_rank[mask[blocks.owner]] = ranks(model, distinct, v)[inverse]
        explain_deeplog(blocks, model, vocab, all_pairs, position_rank, rows, k, templates, raw)
    batch = time.perf_counter() - t
    # One block at a time, worst of 50 flagged and 50 unflagged test blocks.
    sample = np.concatenate([rows[:50], test[~flag[which][test]][:50]])
    each = []
    for row in sample:
        s, n = blocks.starts[row], blocks.lengths[row]
        t = time.perf_counter()
        if which == "isolation forest":
            forest.score_samples(X[row:row + 1])
            if flag[which][row]:
                explain_forest(blocks, X, names, forest, base, [row], score_a, t_a, templates, raw)
        else:
            r = ranks(model, all_pairs[s:s + n], v)
            if flag[which][row]:
                position_rank = np.zeros(len(blocks.owner), np.int16)
                position_rank[s:s + n] = r
                explain_deeplog(blocks, model, vocab, all_pairs, position_rank, [row], k, templates, raw)
        each.append(time.perf_counter() - t)
    return {"batch_s": batch, "worst_new_sample_s": float(max(each)), "mean_new_sample_s": float(np.mean(each)),
            "test_samples": int(len(test)), "explained": int(len(rows))}
