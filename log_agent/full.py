"""Full-data runs. Writes ONLY to reports_full/ and models_full/, never to reports/.

python -m log_agent.run --data full --dataset bgl|hdfs|openstack|all
"""
import json

from . import early_warning, evaluate, full_bgl, full_hdfs, pipeline, report
from .data import ROOT

OUT = ROOT / "reports_full"
MODELS = ROOT / "models_full"


def _write(name, result, explanations):
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(result, default=report._num), encoding="utf-8")
    with open(OUT / f"{name}_explanations.jsonl", "w", encoding="utf-8") as f:
        for x in explanations:
            f.write(json.dumps(x, default=report._num) + "\n")


def text(name, r):
    out = [f"== {name.upper()} (full data) == unit: {r['unit']}; {r['lines']} lines, {r['templates']} Drain3 templates",
           f"split: {r['split']}", f"selected on validation: {r['selected']}"]
    for model, v in r["validation"].items():
        if model != "tried":
            m = v["val"]
            out.append(f"  validation {model}: P {m['precision']:.3f} R {m['recall']:.3f} F1 {m['f1']:.3f} "
                       f"FPR {m['fpr']:.3f} ROC-AUC {v['val_roc_auc']:.3f}")
    for model, m in r["test"].items():
        out += ["", evaluate.table(model + ("  [SELECTED]" if model == r["selected"] else ""), m)]
    out += ["", f"XAI coverage: {r['xai_coverage']}", f"flagged: {r['flagged']}", f"latency: {r['latency']}"]
    if "early_warning" in r:
        out.append(f"early warning: {r['early_warning']}")
    return "\n".join(out)


def run(datasets):
    texts = []
    for name in datasets:
        if name == "openstack":
            # No full labelled set: the unchanged 2k pipeline, written to the full-run folder.
            r = pipeline.run_source("openstack")
            r["early"] = early_warning.analyse(r)
            r["unlabelled_check"] = early_warning.unlabelled_check(r)
            previous, report.OUT = report.OUT, OUT
            try:
                report.write_source(r)
            finally:
                report.OUT = previous
            texts.append(f"== OPENSTACK == 2k sample, UNLABELLED: {int(r['flags'].sum())}/{len(r['flags'])} windows "
                         f"flagged, XAI coverage {r['xai_coverage']:.0%}")
        else:
            module = full_bgl if name == "bgl" else full_hdfs
            result, explanations = module.run(models_dir=MODELS / name)
            _write(name, result, explanations)
            texts.append(text(name, result))
        OUT.mkdir(exist_ok=True)
        (OUT / f"run_output_{name}.txt").write_text(texts[-1] + "\n", encoding="utf-8")
        print(texts[-1], flush=True)
    print(f"\nreports written to {OUT}, models to {MODELS}")
