"""RQ2 - object scale. Reuses the RQ1 COCO matches (no new training or inference).

Recall@IoU for a size bin = fraction of test GT objects in that bin matched (COCO greedy, same class, one-to-one,
score-ordered, maxDets=100, area range 'all') at that IoU threshold in the full-test-set evaluation.
Bins are the frozen bins derived from the training set (results/<dataset>/rq2/frozen_bins.json).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import F_ROOT, R_ROOT, available_models, label, pct, save_table  # noqa: E402
from src.categories import CLASSES, SHORT  # noqa: E402
from src.plotting import MODEL_COLOR, MODEL_LS, MODEL_MARKER, save  # noqa: E402
from src.utils import load_config, p, read_json, write_json  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

R = R_ROOT / "rq2"
F = F_ROOT / "rq2"
R.mkdir(parents=True, exist_ok=True)
F.mkdir(parents=True, exist_ok=True)
BASE = {"very_small": "Very small", "small": "Small", "medium": "Medium", "large": "Large",
        "small_q": "Small (T1)", "medium_q": "Medium (T2)", "large_q": "Large (T3)"}


def nice(bins: dict) -> dict:
    """Bin label with its relative-area range (from the frozen bins)."""
    out = {}
    for k, lab in enumerate(bins["labels"]):
        lo, hi = bins["bins"][k], min(bins["bins"][k + 1], 1.0)
        out[lab] = f"{BASE.get(lab, lab)} ({100 * lo:.3g}-{100 * hi:.3g}%)"
    return out


def load_objects() -> tuple[pd.DataFrame, dict]:
    cfg = load_config()
    bins = read_json(R / "frozen_bins.json")
    an = pd.read_csv(p(cfg["paths"]["annotations"], "annotations_manifest.csv"))
    sm = pd.read_csv(p(cfg["paths"]["splits"], "split_manifest.csv"))
    an = an[an.valid].merge(sm[["id", "split"]].rename(columns={"id": "image_id"}), on="image_id")
    te = an[an.split == "test"].copy()
    te["size_bin"] = pd.cut(te.relative_area, bins["bins"], right=False, labels=bins["labels"])
    return te, bins


def run(models=None):
    models = available_models(1.0, models)
    te, bins = load_objects()
    labels = bins["labels"]
    NICE = nice(bins)
    rows = []
    for m in models:
        mt = pd.read_csv(R_ROOT / "rq1" / f"{m}_matches.csv")
        d = te.merge(mt[["ann_id", "m50", "m75"]], left_on="id", right_on="ann_id", how="left")
        assert d.ann_id.notna().all(), "every test GT object must appear in the COCO matches"
        for b in labels:
            sub = d[d.size_bin == b]
            rows.append({"model": m, "bin": b, "n": len(sub), "recall50": sub.m50.mean() if len(sub) else np.nan,
                         "recall75": sub.m75.mean() if len(sub) else np.nan})
        rows.append({"model": m, "bin": "all", "n": len(d), "recall50": d.m50.mean(), "recall75": d.m75.mean()})
    raw = pd.DataFrame(rows)
    raw.to_csv(R / "recall_by_size_raw.csv", index=False)
    counts = te.size_bin.value_counts().reindex(labels)
    for key, nm in [("recall50", "Recall@50"), ("recall75", "Recall@75")]:
        t = raw[raw.bin != "all"].pivot(index="model", columns="bin", values=key).reindex(index=models, columns=labels)
        t = t.map(pct)
        t.columns = [f"{NICE[c]} (n={counts[c]})" for c in labels]
        t.insert(0, "Model", [label(m) for m in models])
        t["All"] = [pct(raw[(raw.model == m) & (raw.bin == "all")][key].iloc[0]) for m in models]
        save_table(t, R / f"table_{key}_by_size", f"{nm} by relative object size on the test set (%).", f"tab:rq2_{key}")
    comp_cls = pd.crosstab(te.category, te.size_bin).reindex(columns=labels, fill_value=0)
    comp_cls.to_csv(R / "test_class_by_size.csv")
    save_table(comp_cls.reset_index(), R / "table_test_class_by_size", "Test objects per size bin and category.",
               "tab:rq2_cls")
    write_json(R / "summary.json", {"bins": bins, "test_counts": counts.to_dict(), "recall": rows})
    figures(models, raw, labels, counts, comp_cls, NICE)


def figures(models, raw, labels, counts, comp_cls, NICE):
    x = np.arange(len(labels))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for k, key in enumerate(["recall50", "recall75"]):
        for m in models:
            v = [raw[(raw.model == m) & (raw.bin == b)][key].iloc[0] * 100 for b in labels]
            ax[k].plot(x, v, color=MODEL_COLOR[m], ls=MODEL_LS[m], marker=MODEL_MARKER[m], label=label(m))
        ax[k].set_xticks(x, [f"{NICE[b].split(' (')[0]}\n({NICE[b].split(' (', 1)[1]}\nn={counts[b]}" for b in labels])
        ax[k].set_title("Recall@50" if key == "recall50" else "Recall@75")
        ax[k].set_ylim(0, 100)
    ax[0].set_ylabel("Recall (%)")
    ax[0].legend(loc="lower right")
    save(fig, F / "recall_by_size")
    # composition of each bin by category
    fig, ax = plt.subplots(figsize=(5.5, max(2.5, 0.25 * len(comp_cls) + 0.8)))
    frac = comp_cls.div(comp_cls.sum(0), axis=1)
    im = ax.imshow(frac.values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_yticks(range(len(frac)), [SHORT.get(c, c) for c in frac.index], fontsize=7)
    ax.set_xticks(range(len(labels)), [NICE[b].split(" (")[0] for b in labels])
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="share of bin")
    save(fig, F / "size_bin_composition")


if __name__ == "__main__":
    run()
