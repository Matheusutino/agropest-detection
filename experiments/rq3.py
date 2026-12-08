"""RQ3 - data efficiency: detectors fine-tuned independently (from the official checkpoints) on nested subsets.
100% results are reused from RQ1 (identical run directory)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import (CFG, F_ROOT, IMG_DIR, PRED_ROOT, R_ROOT, TEST_JSON, cached_predictions,  # noqa: E402
                                evaluate_and_save, label, pct, save_table)
from src.detectors import MODELS, finished, run_dir  # noqa: E402
from src.evaluation import load_gt  # noqa: E402
from src.metrics import recovered  # noqa: E402
from src.plotting import MODEL_COLOR, MODEL_LS, MODEL_MARKER, save  # noqa: E402
from src.utils import p, read_json, write_json  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

R = R_ROOT / "rq3"
F = F_ROOT / "rq3"
R.mkdir(parents=True, exist_ok=True)
F.mkdir(parents=True, exist_ok=True)


def tag(f):
    return f"f{int(round(100 * f)):03d}"


def run(models=None, fractions=None):
    models = models or MODELS
    fractions = fractions or CFG["train_fractions"]
    gt = load_gt(TEST_JSON)
    eff = pd.read_csv(R_ROOT / "audit" / "characterization" / "train_subsets.csv").set_index("nominal")["effective"]
    rows = []
    for m in models:
        for f in fractions:
            rd = run_dir(m, f)
            if not finished(rd):
                print(f"[skip] {m} {f}")
                continue
            if f == 1.0:  # reuse RQ1 predictions and metrics
                preds = cached_predictions(m, f, TEST_JSON, IMG_DIR, PRED_ROOT / "rq1" / f"{m}_test.json")
            else:
                preds = cached_predictions(m, f, TEST_JSON, IMG_DIR, PRED_ROOT / "rq3" / f"{m}_{tag(f)}_test.json")
            res = evaluate_and_save(gt, preds, R / "metrics", f"{m}_{tag(f)}")
            s = read_json(rd / "train_summary.json")
            r = res["all"]
            rows.append({"model": m, "fraction": f, "effective_fraction": float(eff.loc[f]),
                         "mAP50_95": r["mAP50_95"], "mAP50": r["mAP50"], "mAP75": r["mAP75"],
                         "AR100": r["AR100"], "epochs_run": s["epochs_run"], "best_epoch": s["best_epoch"],
                         "n_updates": s["n_updates"], "train_time_s": s["train_time_s"]})
    df = pd.DataFrame(rows)
    if df.empty:
        return
    # recovered performance relative to the same model's 100% run (same evaluation subset)
    full = df[df.fraction == 1.0].set_index("model")["mAP50_95"]
    df["recovered_pct"] = [recovered(r.mAP50_95, full.get(r.model, np.nan)) for _, r in df.iterrows()]
    df.to_csv(R / "rq3_raw.csv", index=False)
    write_json(R / "rq3_raw.json", df.to_dict("records"))
    tables(df, models, fractions)
    figures(df, models)


def tables(df, models, fractions):
    c = df
    cols = [f"{int(100 * f)}%" for f in fractions]
    for key, nm, fmt in [("mAP50_95", "mAP@50:95 (%)", pct), ("recovered_pct", "Recovered performance (% of 100% run)",
                                                                lambda v: "--" if pd.isna(v) else f"{v:.1f}")]:
        t = c.pivot(index="model", columns="fraction", values=key).reindex(index=[m for m in models if m in set(c.model)])
        t = t.reindex(columns=fractions).map(fmt)
        t.columns = cols
        t.insert(0, "Model", [label(m) for m in t.index])
        save_table(t, R / f"table_{key}", f"RQ3: {nm} on the test set per training fraction.", f"tab:rq3_{key}")
    # ranks per fraction (1 = best), ties share the minimum rank
    rk = c.pivot(index="model", columns="fraction", values="mAP50_95").rank(ascending=False, method="min")
    rk.columns = cols
    rk.insert(0, "Model", [label(m) for m in rk.index])
    save_table(rk, R / "table_ranks", "RQ3: rank by mAP@50:95 per training fraction (1 = highest).",
               "tab:rq3_ranks")
    up = c.pivot(index="model", columns="fraction", values="n_updates")
    ep = c.pivot(index="model", columns="fraction", values="epochs_run")
    be = c.pivot(index="model", columns="fraction", values="best_epoch")
    t = pd.DataFrame({"Model": [label(m) for m in up.index]})
    for f, col in zip(fractions, cols):
        t[f"{col} epochs (best)"] = [f"{int(ep.loc[m, f])} ({int(be.loc[m, f])})" if f in ep.columns and not pd.isna(ep.loc[m, f])
                                    else "--" for m in up.index]
        t[f"{col} updates"] = [int(up.loc[m, f]) if f in up.columns and not pd.isna(up.loc[m, f]) else "--" for m in up.index]
    save_table(t, R / "table_epochs_updates", "RQ3: epochs run (best epoch) and optimizer updates per regime.",
               "tab:rq3_updates")


def figures(df, models):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    c = df
    for m in models:
        s = c[c.model == m].sort_values("effective_fraction")
        if s.empty:
            continue
        ax[0].plot(100 * s.effective_fraction, 100 * s.mAP50_95, color=MODEL_COLOR[m], ls=MODEL_LS[m],
                   marker=MODEL_MARKER[m], label=label(m))
        ax[1].plot(100 * s.effective_fraction, s.recovered_pct, color=MODEL_COLOR[m], ls=MODEL_LS[m],
                   marker=MODEL_MARKER[m], label=label(m))
    ax[0].set_xlabel("training images used (% of training set, effective)")
    ax[0].set_ylabel("test mAP@50:95 (%)")
    ax[1].set_xlabel("training images used (% of training set, effective)")
    ax[1].set_ylabel("recovered performance (% of own 100% run)")
    ax[1].axhline(100, color="#999999", lw=1)
    ax[0].legend(loc="lower right")
    for a in ax:
        a.set_xticks([10, 25, 50, 75, 100])
    save(fig, F / "learning_curves")


if __name__ == "__main__":
    run()
