"""RQ1 - predictive performance of the four detectors trained on 100% of the dataset's training set.

Outputs: predictions/<dataset>/rq1/<model>_{val,test}.json, results/<dataset>/rq1/* (tables and figures).
"""
from __future__ import annotations

import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import (F_ROOT, IMG_DIR, PRED_ROOT, R_ROOT, TEST_JSON, VAL_JSON, available_models,  # noqa: E402
                                cached_predictions, draw_examples, evaluate_and_save, label, pct, save_table)
from src.detectors import get, run_dir  # noqa: E402
from src.evaluation import load_gt  # noqa: E402
from src.categories import CLASSES, NAME  # noqa: E402
from src.plotting import MODEL_COLOR, MODEL_LS, MODEL_MARKER, save  # noqa: E402
from src.utils import p, read_json, write_json  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

R = R_ROOT / "rq1"
F = F_ROOT / "rq1"
PRED = PRED_ROOT / "rq1"


def run(models=None):
    models = available_models(1.0, models)
    if not models:
        return
    gt_test, gt_val = load_gt(TEST_JSON), load_gt(VAL_JSON)
    preds, res = {}, {}
    equiv = []
    for m in models:
        # validation: equivalence check between native validation metric and the common evaluator (val only)
        pv = cached_predictions(m, 1.0, VAL_JSON, IMG_DIR, PRED / f"{m}_val.json")
        rv = evaluate_and_save(gt_val, pv, R / "val", m)
        s = read_json(run_dir(m, 1.0) / "train_summary.json")
        equiv.append({"model": label(m), "native_val_mAP50_95": s["best_val_mAP50_95_native"],
                      "common_val_mAP50_95": rv["all"]["mAP50_95"],
                      "abs_diff_pp": 100 * (rv["all"]["mAP50_95"] - s["best_val_mAP50_95_native"]),
                      "native_metric": s["native_val_metric"]})
        # test
        preds[m] = cached_predictions(m, 1.0, TEST_JSON, IMG_DIR, PRED / f"{m}_test.json")
        res[m] = evaluate_and_save(gt_test, preds[m], R, m, keep_matches=True)
    save_table(pd.DataFrame(equiv), R / "evaluator_equivalence_val", "Native vs. common (pycocotools) validation "
               "mAP@50:95 of the selected checkpoints.", "tab:equiv")
    tables(models, res)
    pr_figure(models)
    training_curves(models)
    examples(models, gt_test, preds)
    write_json(R / "summary.json", {m: res[m]["all"] for m in models})


def tables(models, res):
    main = pd.DataFrame([{"Model": label(m), "mAP@50:95": pct(res[m]["all"]["mAP50_95"]),
                          "mAP@50": pct(res[m]["all"]["mAP50"]), "mAP@75": pct(res[m]["all"]["mAP75"]),
                          "AR@100": pct(res[m]["all"]["AR100"]),
                          "Out-of-vocab. preds": res[m]["all"]["n_pred_out_of_vocabulary"]} for m in models])
    save_table(main, R / "table_main", f"Test-set results ({len(CLASSES)} categories, %).", "tab:rq1_main")
    raw = pd.DataFrame([{"model": m, **{k: v for k, v in res[m]["all"].items() if k != "per_class"}} for m in models])
    raw.to_csv(R / "main_raw.csv", index=False)
    # per class
    rows = []
    for c in range(len(CLASSES)):
        r = {"Category": NAME[CLASSES[c]]}
        for m in models:
            pc = {d["category_id"]: d for d in res[m]["all"]["per_class"]}
            r["Test support"] = pc[c]["support"]
            r[label(m)] = pct(pc[c]["AP50_95"])
        rows.append(r)
    pcl = pd.DataFrame(rows).sort_values("Test support", ascending=False)
    save_table(pcl, R / "table_per_class_ap", "Per-category AP@50:95 on the test set (%), with test support.",
               "tab:rq1_class")
    rows = []
    for m in models:
        for c in range(len(CLASSES)):
            pc = {d["category_id"]: d for d in res[m]["all"]["per_class"]}[c]
            rows.append({"model": m, **pc})
    pd.DataFrame(rows).to_csv(R / "per_class_raw.csv", index=False)


def pr_figure(models):
    fig, ax = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
    for k, (key, ttl) in enumerate([("precision_iou50", "IoU = 0.50"), ("precision_iou75", "IoU = 0.75"),
                                    ("precision_iou50_95", "mean over IoU 0.50:0.95")]):
        for m in models:
            pr = read_json(R / f"{m}_pr.json")["all"]
            ax[k].plot(pr["recall"], pr[key], color=MODEL_COLOR[m], ls=MODEL_LS[m], lw=1.8, label=label(m))
        ax[k].set_title(ttl)
        ax[k].set_xlabel("recall")
        ax[k].set_xlim(0, 1)
        ax[k].set_ylim(0, 1.02)
    ax[0].set_ylabel("precision (mean over categories)")
    ax[0].legend(loc="lower left")
    save(fig, F / "pr_curves")


def training_curves(models):
    fig, ax = plt.subplots(figsize=(5, 3))
    for m in models:
        h = read_json(run_dir(m, 1.0) / "train_summary.json")
        ep = [x["epoch"] for x in h["history"]]
        ax.plot(ep, [100 * x["val_mAP50_95"] for x in h["history"]], color=MODEL_COLOR[m], ls=MODEL_LS[m], lw=1.6,
                label=label(m))
        ax.plot([h["best_epoch"]], [100 * h["best_val_mAP50_95_native"]], marker=MODEL_MARKER[m], color=MODEL_COLOR[m],
                ms=8, mec="white", mew=1.5)
    ax.set_xlabel("epoch")
    ax.set_ylabel("val mAP@50:95 (native, %)")
    ax.legend()
    save(fig, F / "val_curves_100pct")


def examples(models, gt, preds):
    rng = random.Random(42)  # fixed, result-independent selection of illustration images
    ids = rng.sample(sorted(i["id"] for i in gt["images"]), 6)
    draw_examples(gt, {m: preds[m] for m in models}, ids, F / "examples_fixed_sample.pdf", IMG_DIR)
    # failure cases: per model, the 3 test images with the most GT objects missed at IoU 0.50 (ties: lowest image id)
    for m in models:
        mt = pd.read_csv(R / f"{m}_matches.csv")
        vc = mt[~mt.m50].image_id.value_counts().rename("n").reset_index()
        missed = vc.sort_values(["n", "image_id"], ascending=[False, True]).image_id.head(3).tolist()
        draw_examples(gt, {m: preds[m]}, missed, F / f"examples_missed_{m}.pdf", IMG_DIR)


# ---------------------------------------------------------------------------------------------------- efficiency
def gpu_other_load() -> str:
    try:
        return subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
                                       text=True).strip()
    except Exception:
        return "n/a"


def efficiency(models=None):
    models = available_models(1.0, models)
    rows = []
    for m in models:
        out = R / "efficiency" / f"{m}_bench.json"
        rd = run_dir(m, 1.0)
        if not out.exists():
            load_before = gpu_other_load()
            get(m).bench(rd, TEST_JSON, IMG_DIR, out, warmup=50)
            b = read_json(out)
            b["gpu_load_before"] = load_before
            b["gpu_load_after"] = gpu_other_load()
            write_json(out, b)
        b = read_json(out)
        s = read_json(rd / "train_summary.json")
        fw, e2e = np.array(b["forward_ms"]), np.array(b["e2e_ms"])
        rows.append({"Model": label(m), "Params (M)": round(b["params"] / 1e6, 2),
                     "Forward (ms/img, mean)": round(fw.mean(), 2), "Forward (ms/img, median)": round(np.median(fw), 2),
                     "End-to-end (ms/img, mean)": round(e2e.mean(), 2), "End-to-end (ms/img, median)": round(np.median(e2e), 2),
                     "Throughput (img/s, e2e, bs=1)": round(1000 / e2e.mean(), 1),
                     "Throughput (img/s, forward, bs=1)": round(1000 / fw.mean(), 1),
                     "Inference peak GPU mem (MB)": round(b.get("peak_mem_mb", float("nan")), 0),
                     "Training peak GPU mem (MB)": round(s["peak_mem_mb"], 0),
                     "Training time (min)": round(s["train_time_s"] / 60, 1),
                     "Training time per epoch (s)": round(s["train_time_s"] / s["epochs_run"], 1), "Epochs run": s["epochs_run"],
                     "Best epoch": s["best_epoch"], "Optimizer updates": s["n_updates"],
                     "Physical batch": s["physical_batch"], "Grad. accumulation": s["grad_accumulation"],
                     "GPU load (other jobs) before bench": b.get("gpu_load_before")})
    df = pd.DataFrame(rows)
    save_table(df.drop(columns=["GPU load (other jobs) before bench"]), R / "table_efficiency",
               "Computational efficiency (FP32, batch 1, 512x512, native PyTorch implementations).", "tab:eff")
    df.to_csv(R / "efficiency_full.csv", index=False)
    return df


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--efficiency", action="store_true")
    a = ap.parse_args()
    run(a.models)
    if a.efficiency:
        efficiency(a.models)
