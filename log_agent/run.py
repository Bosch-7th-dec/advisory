"""python -m log_agent.run --dataset bgl|openstack|hdfs|all"""
import argparse
import time

from . import cross as C
from . import early_warning, pipeline, report
from .data import SOURCES

TARGETS = [("precision", ">=", 0.80), ("recall", ">=", 0.75), ("f1", ">=", 0.77), ("fpr", "<=", 0.15)]


def table(results, cross):
    out = []
    for s, r in results.items():
        c, lat = r["config"], r["latency"]
        out += ["", f"== {s.upper()} == window {c['window']} lines, step {c['step']}, "
                    f"threshold {c['threshold']:.3f}, rolling baseline"]
        rows = []
        if "metrics" in r:
            m = r["metrics"]["test"]
            rows = [(k.upper() if k == "fpr" else k, f"{op} {t}", f"{m[k]:.3f}",
                     "met" if (m[k] >= t if op == ">=" else m[k] <= t) else "MISSED") for k, op, t in TARGETS]
        else:
            out.append("UNLABELLED source: no precision/recall; see the failure-pattern check below")
        rows += [("XAI coverage", "100%", f"{r['xai_coverage']:.0%}", "met" if r["xai_coverage"] == 1 else "MISSED"),
                 ("latency per window", "< 2 s", f"{lat['per_window_worst_s']:.2f} s",
                  "met (worst window)" if lat["per_window_worst_s"] < 2 else "MISSED"),
                 ("latency, whole batch", "(< 2 s)", f"{lat['total_s']:.2f} s",
                  "under 2 s" if lat["total_s"] < 2 else "over 2 s")]
        out.append(f"{'metric':<22}{'target':<10}{'actual':<10}status")
        out += [f"{a:<22}{b:<10}{c_:<10}{d}" for a, b, c_, d in rows]
        out.append(f"mean per window {lat['per_window_mean_s'] * 1000:.0f} ms, per line {lat['ms_per_line']:.2f} ms; batch = "
                   f"{lat['test_lines']} lines, {lat['test_windows']} windows (features {lat['features_s']:.2f} s, "
                   f"detect {lat['detection_s']:.2f} s, explain {lat['explain_s']:.2f} s)")
        out.append(f"flagged {int(r['flags'].sum())}/{len(r['flags'])} validation+test windows, "
                   f"{len(r['anomalies'])} anomalies")
        if "metrics" in r:
            m, v, ln = r["metrics"]["test"], r["metrics"]["val"], r["metrics"]["test_lines"]
            out.append(f"test confusion (windows): TP {m['tp']} FP {m['fp']} FN {m['fn']} TN {m['tn']}  "
                       f"ROC-AUC {m['roc_auc']:.3f}  PR-AUC {m['pr_auc']:.3f} "
                       f"(positive rate {m['positive_windows'] / m['windows']:.3f})")
            out.append(f"  forest alone ROC/PR {m['roc_auc_forest']:.3f}/{m['pr_auc_forest']:.3f}, "
                       f"spike alone {m['roc_auc_spike']:.3f}/{m['pr_auc_spike']:.3f}")
            out.append(f"validation: P {v['precision']:.3f} R {v['recall']:.3f} F1 {v['f1']:.3f} FPR {v['fpr']:.3f}")
            out.append(f"test line level: P {ln['precision']:.3f} R {ln['recall']:.3f} F1 {ln['f1']:.3f} FPR {ln['fpr']:.3f}")
            for name, a in r["ablations"].items():
                out.append(f"  ablation {name:<38} P {a['precision']:.3f} R {a['recall']:.3f} "
                           f"F1 {a['f1']:.3f} FPR {a['fpr']:.3f}")
        else:
            for x in r["unlabelled_check"]["signals"]:
                if x["flagged"] is not None:
                    out.append(f"  {x['signal']:<44} in {x['flagged']:.0%} of flagged vs "
                               f"{x['unflagged']:.0%} of unflagged windows")
                else:
                    out.append(f"  {x['signal']:<44} never occurs / no flags")
        e = r["early"]["summary"]
        out.append(f"early warning: {e['pre_flagged']}/{e['onsets_held_out']} held-out onsets pre-flagged "
                   f"(chance level {e['chance_pre_flag_rate']:.0%}), median lead {e['median_lead_lines']} lines / "
                   f"{e['median_lead_seconds']} s")
    if "bgl" in results:
        c, p_ = results["bgl"]["config"], cross["candidate"]
        out += ["", "== BGL FINAL MODEL: chosen on validation (FPR <= 0.15, then F1, then ROC-AUC) =="]
        for name, v, auc, t, cfg in [
                ("per-source ensemble", c["val"], c["val_roc_auc"], results["bgl"]["metrics"]["test"], c),
                ("pooled generic-feature forest", p_["val"], p_["val_roc_auc"], p_["test"], p_)]:
            mark = "SELECTED" if cross["selected"] == name else "not selected"
            out.append(f"{name:<32}{mark:<14}window {cfg['window']}/{cfg['step']}")
            for split, m in (("validation", v), ("test", t)):
                out.append(f"    {split:<11} P {m['precision']:.3f} R {m['recall']:.3f} F1 {m['f1']:.3f} FPR {m['fpr']:.3f}")
    out += ["", "== CROSS-SYSTEM: one forest on dataset-agnostic features pooled over BGL+OpenStack+HDFS =="]
    p = cross["sources"]["bgl"]
    for name, m in [("pooled, BGL test", p), ("BGL left out of training+threshold", cross["leave_bgl_out"])]:
        out.append(f"{name:<36} P {m['precision']:.3f} R {m['recall']:.3f} F1 {m['f1']:.3f} FPR {m['fpr']:.3f} "
                   f"ROC-AUC {m['roc_auc']:.3f} PR-AUC {m['pr_auc']:.3f}")
    for s, m in cross["sources"].items():
        out.append(f"  {s:<10} test flag rate pooled {m['test_flag_rate']:.0%} vs per-source "
                   f"{m['per_source_test_flag_rate']:.0%}; both flag {m['flagged_by_both']}; "
                   f"score rank correlation {m['spearman_with_per_source']:.2f}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=[*SOURCES, "all"], default="all")
    ap.add_argument("--data", choices=["sample", "full"], default="sample",
                    help="sample = Loghub 2k files (reports/); full = full BGL and HDFS_v1 (reports_full/)")
    args = ap.parse_args()
    wanted = list(SOURCES) if args.dataset == "all" else [args.dataset]
    if args.data == "full":
        from . import full
        return full.run(wanted)
    t0 = time.time()
    # All three are processed because the pooled cross-system model needs them.
    results = {}
    for s in SOURCES:
        print(f"running {s} ...", flush=True)
        results[s] = pipeline.run_source(s)
        r = results[s]
        r["early"] = early_warning.analyse(r)
        if "metrics" not in r:
            r["unlabelled_check"] = early_warning.unlabelled_check(r)
    cross = C.pooled(results)
    cross["candidate"] = C.pooled_candidate(results)
    cross["selected"] = C.select_model(results["bgl"]["config"], cross["candidate"])
    if cross["selected"] != "per-source ensemble":
        print("WARNING: the pooled forest won on validation, but the reports and explanations "
              "describe the per-source ensemble.")
    selected = {s: results[s] for s in wanted}
    for r in selected.values():
        report.write_source(r)
    report.comparison(results["bgl"], cross)
    report.write_combined(cross)
    text = table(selected, cross)
    (report.OUT / "m2_run_output.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nreports written to {report.OUT}  ({time.time() - t0:.0f} s total, incl. calibration)")


if __name__ == "__main__":
    main()
