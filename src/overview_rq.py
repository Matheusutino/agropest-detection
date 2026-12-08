"""Cross-dataset RQ figures: one figure per research question, one panel (column) per dataset.

Reads only the per-dataset result tables written by the RQ stages (results/<dataset>/rqN/*_raw.csv); a dataset
whose table is missing is left out. Same model colours/markers/line styles as the per-dataset figures.
Outputs (results/overview):
  * rq1_main_all.pdf          test mAP@50:95 and mAP@50 per dataset (grouped bars)        + rq1_main_all.csv
  * rq1_pr_curves_all.pdf     precision-recall curves, IoU 0.50 and 0.50:0.95, per dataset (legend below)
  * rq1_accuracy_time_all.pdf mAP@50:95 vs inference latency and vs training time, per dataset
  * rq2_recall_by_size_all.pdf Recall@50 / Recall@75 per frozen size bin, per dataset     + rq2_recall_by_size_all.csv
  * rq3_learning_curves_all.pdf mAP@50:95 and recovered % vs training fraction             + rq3_learning_curves_all.csv
  * rq4_robustness_all.pdf    mAP@50:95 vs perturbation level, rows = datasets            + rq4_robustness_all.csv
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .plotting import MODEL_COLOR, MODEL_LABEL, MODEL_LS, MODEL_MARKER, MODEL_ORDER, save
from .utils import DATASETS, load_config, p

WIDTH = 7.0  # inches (double-column)
BIN_LABEL = {"very_small": "Very small", "small": "Small", "medium": "Medium", "large": "Large",
             "small_q": "Small (T1)", "medium_q": "Medium (T2)", "large_q": "Large (T3)"}
TYPES = {"resolution": ("Resolution reduction", "scale"), "gaussian_blur": ("Gaussian blur", "σ"),
         "brightness": ("Brightness reduction", "α")}
LEVELS = ["clean", "mild", "moderate", "severe"]


def _titles():
    cfg = load_config()
    # short names for panel titles (the full names are in the dataset tables)
    return {d: cfg["datasets"][d]["title"].replace(" Insect Image Dataset", "") for d in DATASETS}


def _load(rq, name):
    out = {}
    for d in DATASETS:
        f = p("results", d, rq, name)
        if f.exists():
            out[d] = pd.read_csv(f)
    return out


def _models(df):
    return [m for m in MODEL_ORDER if m in set(df.model)]


# dash patterns (on, off, ...) in units of line width, as matplotlib's defaults for the model line styles
DASHES = {"-": None, "--": (3.7, 1.6), "-.": (6.4, 1.6, 1.0, 1.6), ":": (1.0, 1.65)}
LEG_FS, LEG_HL, LEG_LW = 8, 3.0, 1.6  # legend font size, handle length (in font sizes), line width


def _handle(m, marker=True):
    """Legend handle whose dash pattern is centred on the handle (and on the marker), so it looks symmetric."""
    kw = {"color": MODEL_COLOR[m], "lw": LEG_LW, "label": MODEL_LABEL[m]}
    if marker:
        kw.update(marker=MODEL_MARKER[m], ms=5)
    pat = DASHES[MODEL_LS[m]]
    if pat is None:
        return plt.Line2D([], [], ls="-", **kw)
    pat = [v * LEG_LW for v in pat]  # points
    half = LEG_HL * LEG_FS / 2       # handle centre, points from its left end
    centre = pat[0] / 2 if len(pat) > 2 else pat[0] + pat[1] / 2  # long dash (dash-dot) or first gap
    off = (centre - half) % sum(pat)
    # matplotlib scales dash patterns and offsets by the line width (lines.scale_dashes): pass them unscaled
    return plt.Line2D([], [], ls=(off / LEG_LW, [v / LEG_LW for v in pat]), **kw)


def _legend(fig, handles):
    """One legend for the whole figure, centred below the panels (call after tight_layout)."""
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles), fontsize=LEG_FS,
               handlelength=LEG_HL, columnspacing=1.4, borderaxespad=0.2)


def rq1(titles, out):
    data = _load("rq1", "main_raw.csv")
    if not data:
        return
    ds = list(data)
    models = MODEL_ORDER
    rows = [{"dataset": titles[d], "model": MODEL_LABEL[m], **{k: 100 * data[d].set_index("model").loc[m, k]
                                                              for k in ["mAP50_95", "mAP50", "mAP75"]}}
            for d in ds for m in models if m in set(data[d].model)]
    pd.DataFrame(rows).to_csv(out / "rq1_main_all.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), sharey=True)
    w = 0.8 / len(models)
    x = np.arange(len(ds))
    for ax, key, nm in zip(axes, ["mAP50_95", "mAP50"], ["mAP@50:95", "mAP@50"]):
        for k, m in enumerate(models):
            v = [100 * data[d].set_index("model").loc[m, key] if m in set(data[d].model) else np.nan for d in ds]
            xs = x - 0.4 + w * (k + 0.5)
            ax.bar(xs, v, width=w * 0.92, color=MODEL_COLOR[m], label=MODEL_LABEL[m])
            for xi, vi in zip(xs, v):
                if vi == vi:
                    ax.text(xi, vi + 1, f"{vi:.1f}", ha="center", va="bottom", fontsize=5.5, color="#333333")
        ax.set_xticks(x, [titles[d] for d in ds])
        ax.set_title(f"Test {nm}", fontsize=9)
        ax.set_ylim(0, 100)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("%")
    fig.tight_layout()
    _legend(fig, [plt.Rectangle((0, 0), 1, 1, color=MODEL_COLOR[m], label=MODEL_LABEL[m]) for m in models])
    save(fig, out / "rq1_main_all")


def rq1_pr(titles, out):
    """Precision-recall curves on the test set (area all, maxDets 100, mean over categories), IoU 0.50 (top row)
    and mean over IoU 0.50:0.95 (bottom row); one column per dataset, legend below."""
    ds = [d for d in DATASETS if any(p("results", d, "rq1", f"{m}_pr.json").exists() for m in MODEL_ORDER)]
    if not ds:
        return
    keys = [("precision_iou50", "IoU = 0.50"), ("precision_iou50_95", "IoU = 0.50:0.95")]
    fig, axes = plt.subplots(2, len(ds), figsize=(WIDTH, 4.6), sharex=True, sharey=True, squeeze=False)
    models = []
    for j, d in enumerate(ds):
        for m in MODEL_ORDER:
            f = p("results", d, "rq1", f"{m}_pr.json")
            if not f.exists():
                continue
            models.append(m)
            pr = json.load(open(f))["all"]
            for i, (key, _) in enumerate(keys):
                axes[i, j].plot(pr["recall"], pr[key], color=MODEL_COLOR[m], ls=MODEL_LS[m], lw=1.6)
        axes[0, j].set_title(titles[d], fontsize=9)
        axes[1, j].set_xlabel("Recall")
    for i, (_, nm) in enumerate(keys):
        axes[i, 0].set_ylabel(f"Precision ({nm})")
    for a in axes.flat:
        a.set_xlim(0, 1)
        a.set_ylim(0, 1.02)
    fig.tight_layout()
    _legend(fig, [_handle(m, marker=False) for m in MODEL_ORDER if m in models])
    save(fig, out / "rq1_pr_curves_all")


def rq1_speed(titles, out):
    """Accuracy vs time: test mAP@50:95 against end-to-end inference latency (median ms/img, batch 1; top row) and
    against total training time (min, 100% run incl. early stopping; bottom row). One column per dataset."""
    ds = [d for d in DATASETS if p("results", d, "rq1", "table_efficiency.csv").exists()
          and p("results", d, "rq1", "main_raw.csv").exists()]
    if not ds:
        return
    xs = [("End-to-end (ms/img, median)", "Inference latency (ms/img)"), ("Training time (min)", "Training time (min)")]
    fig, axes = plt.subplots(2, len(ds), figsize=(WIDTH, 4.6), sharex="row", sharey=True, squeeze=False)
    rows, models = [], []
    for j, d in enumerate(ds):
        eff = pd.read_csv(p("results", d, "rq1", "table_efficiency.csv")).set_index("Model")
        acc = pd.read_csv(p("results", d, "rq1", "main_raw.csv")).set_index("model")
        for m in MODEL_ORDER:
            if m not in acc.index or MODEL_LABEL[m] not in eff.index:
                continue
            models.append(m)
            y = 100 * acc.loc[m, "mAP50_95"]
            for i, (col, _) in enumerate(xs):
                axes[i, j].plot(eff.loc[MODEL_LABEL[m], col], y, ls="none", marker=MODEL_MARKER[m],
                                ms=9 if MODEL_MARKER[m] == "^" else 8, color=MODEL_COLOR[m], mec="white", mew=1,
                                alpha=0.9)
            rows.append({"dataset": titles[d], "model": MODEL_LABEL[m], "mAP50_95": y,
                         "mAP50": 100 * acc.loc[m, "mAP50"], "mAP75": 100 * acc.loc[m, "mAP75"],
                         "AR100": 100 * acc.loc[m, "AR100"],
                         "latency_ms_median": eff.loc[MODEL_LABEL[m], xs[0][0]],
                         "training_time_min": eff.loc[MODEL_LABEL[m], xs[1][0]]})
        axes[0, j].set_title(titles[d], fontsize=9)
        for i, (_, nm) in enumerate(xs):
            axes[i, j].set_xlabel(nm, fontsize=8)
    vals = [r["mAP50_95"] for r in rows]
    lo, hi = 10 * np.floor(min(vals) / 10 - 0.5), 10 * np.ceil(max(vals) / 10 + 0.5)  # same y range in every panel
    for i in range(2):
        xmax = max(a.get_xlim()[1] for a in axes[i])
        for a in axes[i]:
            a.set_xlim(0, xmax * 1.05)
            a.set_ylim(lo, hi)
    for i in range(2):
        axes[i, 0].set_ylabel("Test mAP@50:95 (%)")
    pd.DataFrame(rows).to_csv(out / "rq1_accuracy_time_all.csv", index=False)
    fig.tight_layout()
    _legend(fig, [plt.Line2D([], [], ls="none", marker=MODEL_MARKER[m], ms=8, color=MODEL_COLOR[m], mec="white",
                             label=MODEL_LABEL[m]) for m in MODEL_ORDER if m in models])
    save(fig, out / "rq1_accuracy_time_all")


def rq2(titles, out):
    data = _load("rq2", "recall_by_size_raw.csv")
    if not data:
        return
    ds = list(data)
    fig, axes = plt.subplots(2, len(ds), figsize=(WIDTH, 4.4), sharey=True, squeeze=False)
    rows = []
    for j, d in enumerate(ds):
        df = data[d]
        bins = json.load(open(p("results", d, "rq2", "frozen_bins.json")))
        labels = bins["labels"]
        n = df.drop_duplicates("bin").set_index("bin").n
        for i, (key, nm) in enumerate([("recall50", "Recall@50"), ("recall75", "Recall@75")]):
            ax = axes[i, j]
            for m in _models(df):
                s = df[df.model == m].set_index("bin")
                v = [100 * s.loc[b, key] for b in labels]
                ax.plot(range(len(labels)), v, color=MODEL_COLOR[m], ls=MODEL_LS[m], marker=MODEL_MARKER[m],
                        lw=1.6, ms=5)
                if i == 0:
                    rows += [{"dataset": titles[d], "model": MODEL_LABEL[m], "bin": b, "n": int(n[b]),
                              "recall50": 100 * s.loc[b, "recall50"], "recall75": 100 * s.loc[b, "recall75"]}
                             for b in labels]
            ax.set_xticks(range(len(labels)),
                          [BIN_LABEL.get(b, b).replace(" (", "\n(") if i == 1 else ""
                           for b in labels], fontsize=6.5)
            ax.set_xlim(-0.3, len(labels) - 0.7)
            ax.set_ylim(0, 100)
            if i == 0:
                ax.set_title(titles[d], fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{nm} (%)")
    pd.DataFrame(rows).to_csv(out / "rq2_recall_by_size_all.csv", index=False)
    fig.tight_layout()
    _legend(fig, [_handle(m) for m in MODEL_ORDER])
    save(fig, out / "rq2_recall_by_size_all")


def rq3(titles, out):
    data = _load("rq3", "rq3_raw.csv")
    if not data:
        return
    ds = list(data)
    fig, axes = plt.subplots(2, len(ds), figsize=(WIDTH, 4.2), sharex=True, squeeze=False)
    rows = []
    for j, d in enumerate(ds):
        df = data[d]
        for m in _models(df):
            s = df[df.model == m].sort_values("effective_fraction")
            x = 100 * s.effective_fraction
            for i, (y, key) in enumerate([(100 * s.mAP50_95, "mAP"), (s.recovered_pct, "rec")]):
                axes[i, j].plot(x, y, color=MODEL_COLOR[m], ls=MODEL_LS[m], marker=MODEL_MARKER[m], lw=1.6, ms=5)
            rows += [{"dataset": titles[d], "model": MODEL_LABEL[m], "fraction_pct": round(100 * r.fraction),
                      "effective_fraction_pct": 100 * r.effective_fraction, "mAP50_95": 100 * r.mAP50_95,
                      "recovered_pct": r.recovered_pct} for r in s.itertuples()]
        axes[0, j].set_title(titles[d], fontsize=9)
        axes[1, j].axhline(100, color="#999999", lw=0.8)
        axes[1, j].set_xlabel("Training images (%)")
        for i in range(2):
            axes[i, j].set_xticks([10, 25, 50, 75, 100])
    top = max(a.get_ylim()[1] for a in axes[0])
    for a in axes[0]:
        a.set_ylim(0, top)
    rtop = max(a.get_ylim()[1] for a in axes[1])
    for a in axes[1]:
        a.set_ylim(0, max(rtop, 105))
    axes[0, 0].set_ylabel("Test mAP@50:95 (%)")
    axes[1, 0].set_ylabel("Recovered (% of 100% run)")
    pd.DataFrame(rows).to_csv(out / "rq3_learning_curves_all.csv", index=False)
    fig.tight_layout()
    _legend(fig, [_handle(m) for m in MODEL_ORDER])
    save(fig, out / "rq3_learning_curves_all")


def rq4(titles, out):
    data = _load("rq4", "rq4_raw.csv")
    if not data:
        return
    ds = list(data)
    fig, axes = plt.subplots(len(ds), 3, figsize=(WIDTH, 1.95 * len(ds) + 0.4), sharey=True, squeeze=False)
    rows = []
    for i, d in enumerate(ds):
        df = data[d]
        for k, (ty, (nm, unit)) in enumerate(TYPES.items()):
            ax = axes[i, k]
            for m in _models(df):
                s = df[df.model == m]
                sel = [s[s.condition == "clean"].iloc[0]] + [s[(s.type == ty) & (s.level == lv)].iloc[0]
                                                            for lv in LEVELS[1:]]
                ax.plot(range(4), [100 * r.mAP50_95 for r in sel], color=MODEL_COLOR[m], ls=MODEL_LS[m],
                        marker=MODEL_MARKER[m], lw=1.6, ms=5)
                rows += [{"dataset": titles[d], "model": MODEL_LABEL[m], "type": ty, "level": lv,
                          "param": r.param, "mAP50_95": 100 * r.mAP50_95, "abs_drop_pp": r.abs_drop_pp,
                          "rel_drop_pct": r.rel_drop_pct} for lv, r in zip(LEVELS, sel)]
            params = [s[(s.type == ty) & (s.level == lv)].param.iloc[0] for lv in LEVELS[1:]]
            ax.set_xticks(range(4), ["Clean"] + [f"{lv.capitalize()}\n{unit}={pv:g}" if i == len(ds) - 1 else ""
                                                 for lv, pv in zip(LEVELS[1:], params)], fontsize=6.5)
            if i == 0:
                ax.set_title(nm, fontsize=9)
            if k == 0:
                ax.set_ylabel(f"{titles[d]}\nmAP@50:95 (%)")
        for k in range(3):
            if i < len(ds) - 1:
                axes[i, k].set_xticklabels([])
    for a in axes.flat:
        a.set_ylim(0, a.get_ylim()[1])
    pd.DataFrame(rows).to_csv(out / "rq4_robustness_all.csv", index=False)
    fig.tight_layout()
    _legend(fig, [_handle(m) for m in MODEL_ORDER])
    save(fig, out / "rq4_robustness_all")


def run():
    titles = _titles()
    out = p("results", "overview")
    out.mkdir(parents=True, exist_ok=True)
    for f in (rq1, rq1_pr, rq1_speed, rq2, rq3, rq4):
        f(titles, out)


if __name__ == "__main__":
    run()
