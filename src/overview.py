"""Cross-dataset overview of the three independent benchmarks (descriptive only; no data is merged for training).

Reads the per-dataset audit/characterization outputs (run the ``audit`` stage of every dataset first) and writes:
  * results/overview/datasets_summary.{csv,tex}  one column per dataset (same rows as each dataset_summary.csv)
  * results/overview/classes_all.{csv,tex}       every category of every dataset: taxon, role, objects per partition
  * results/overview/class_examples_all.pdf      one training example per category, grouped by dataset
  * results/overview/class_distribution_all.pdf  annotated objects per category, one panel per dataset
  * results/overview/box_area_all.pdf            distribution of relative box area per dataset (object scale)
Also writes the cross-dataset RQ figures (src/overview_rq.py: rq1-rq4 *_all.pdf).
Examples are picked with the same deterministic rule as the per-dataset figures (characterization.pick_example);
results/overview/class_examples_all.csv lists them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .categories import VOCAB, short_display
from .characterization import BAR_COLOR, to_latex
from .plotting import save
from .utils import DATASETS, load_config, p

DATASET_COLOR = {"insect12c": "#257de0", "cotton": "#f47230", "wheat": "#00b894"}  # categorical slots 1-3
DATASET_STYLE = {"insect12c": "-", "cotton": "--", "wheat": ":"}                     # secondary encoding


def _info():
    cfg = load_config()
    return {d: cfg["datasets"][d]["title"] for d in DATASETS}


def _char(d, *parts):
    return p("results", d, "audit", "characterization", *parts)


def _frames(d):
    im = pd.read_csv(p("data", d, "annotations", "images_manifest.csv"))
    an = pd.read_csv(p("data", d, "annotations", "annotations_manifest.csv"))
    an = an[an.valid]
    return im, an


def summary_table(titles, out):
    cols = [pd.read_csv(_char(d, "dataset_summary.csv"), index_col=0).iloc[:, 0].rename(titles[d]) for d in DATASETS]
    df = pd.concat(cols, axis=1)
    df.index.name = "Characteristic"
    df.to_csv(out / "datasets_summary.csv")
    to_latex(df.reset_index(), out / "datasets_summary.tex", "Summary of the three benchmark datasets.",
             "tab:datasets_summary")
    return df


def classes_table(titles, out):
    rows = []
    for d in DATASETS:
        classes, _, _, tax, name = VOCAB[d]
        sc = pd.read_csv(_char(d, "split_objects_per_class.csv"), index_col=0)
        for c in classes:
            n = name[c]
            rows.append({"Dataset": titles[d], "Category": n, "Taxon": tax[c][1], "Role": tax[c][2],
                         "Train": int(sc.loc[n, "train"]), "Val": int(sc.loc[n, "val"]), "Test": int(sc.loc[n, "test"]),
                         "Total": int(sc.loc[n, ["train", "val", "test"]].sum())})
    df = pd.DataFrame(rows)
    df.to_csv(out / "classes_all.csv", index=False)
    to_latex(df, out / "classes_all.tex", "Categories of the three datasets, with annotated objects per partition.",
             "tab:classes_all")
    return df


# figure blocks: columns per block chosen so the rows close (INSECT12C 12 = 6x2; Cotton 19 + 1 note cell = 10x2);
# Wheat (1 category + 1 negative image) uses the INSECT12C cell size; every block has the same total width
BLOCK_COLS = {"insect12c": 6, "cotton": 10, "wheat": 6}
BLOCK_SUB = {"insect12c": "12 categories · soybean · field images",
             "cotton": "19 categories · cotton · mixed sources (field, close-up, web)",
             "wheat": "1 category + negative images · wheat · field images"}
STAGE_NOTE = "A = adult\nN = nymph\nL = larva"


def _dataset_frames(d):
    from .characterization import load_frames
    return load_frames({"paths": {"annotations": f"data/{d}/annotations", "splits": f"data/{d}/splits"}})


def class_examples_all(titles, fig_path, out, width=6.8):
    """One training example per category of every dataset (characterization.pick_example; same crop rule for all).
    Wheat (one category) also shows one negative image (training image without objects)."""
    from .characterization import draw_tile, example_candidates, load_tile, pick_example

    blocks, picked = [], []
    for d in DATASETS:
        classes, short, display, _, name = VOCAB[d]
        im, an = _dataset_frames(d)
        cand = example_candidates(im, an)
        cats = sorted(an.category_id.unique())
        items = [(c, None) for c in cats]
        neg = im[(im.split == "train") & ~im.id.isin(an.image_id)].sort_values("id")
        if len(cats) == 1 and len(neg):
            items.append((None, None))
        tiles, used = [], []
        for c, q in items:
            iid = int(neg.id.iloc[0]) if c is None else pick_example(cand, c, q, used)
            used.append(iid)
            t, tb = load_tile(im, an, iid, c)
            if c is None:
                title = "No object (negative)"
            elif q is None:
                title = short_display(short[classes[c]], display[classes[c]])
            else:
                title = f"P{int(round(100 * q))} size"
            tiles.append((t, tb, title))
            picked.append({"dataset": titles[d], "category": "none (negative image)" if c is None else name[classes[c]],
                           "global_image_id": im.set_index("id").global_image_id[iid], "n_boxes": len(tb),
                           "size_target": "negative" if c is None else "class median" if q is None else f"P{int(round(100 * q))}"})
        blocks.append((d, tiles))

    head_h, lab_h, gut, gap = 0.2, 0.15, 0.04, 0.1  # inches: block header, tile label band, gutter, gap between blocks
    geo, y = [], gap / 2
    for d, tiles in blocks:
        cols = BLOCK_COLS[d]
        cell = width / cols
        rows = -(-(len(tiles) + (1 if d == "cotton" else 0)) // cols)
        geo.append((d, tiles, cols, cell, rows, y))
        y += head_h + rows * (cell - gut + lab_h + gut) + gap
    H = y
    fig = plt.figure(figsize=(width, H))
    for d, tiles, cols, cell, rows, y0 in geo:
        t1 = fig.text(0.002, 1 - (y0 + head_h * 0.55) / H, titles[d], fontsize=7.5, fontweight="bold", va="center")
        fig.canvas.draw()
        x1 = t1.get_window_extent().transformed(fig.transFigure.inverted()).x1
        fig.text(x1 + 0.08 / width, 1 - (y0 + head_h * 0.55) / H, BLOCK_SUB[d], fontsize=6.5, va="center", color="0.3")
        tsz = cell - gut
        for k, (t, tb, title) in enumerate(tiles):
            r, c = divmod(k, cols)
            top = y0 + head_h + r * (tsz + lab_h + gut) + lab_h
            ax = fig.add_axes([(c * cell + gut / 2) / width, 1 - (top + tsz) / H, tsz / width, tsz / H])
            draw_tile(ax, t, tb, title, fontsize=6)
        if d == "cotton":  # the free cell carries the stage abbreviations used in the labels
            r, c = divmod(len(tiles), cols)
            top = y0 + head_h + r * (tsz + lab_h + gut) + lab_h
            fig.text((c * cell + gut / 2 + 0.06) / width, 1 - (top + tsz / 2) / H, STAGE_NOTE, fontsize=6,
                     va="center", ha="left", color="0.3", linespacing=1.6)
    fig.savefig(fig_path.with_suffix(".pdf"), bbox_inches=None)  # exact layout (no tight bbox)
    plt.close(fig)
    pd.DataFrame(picked).to_csv(out / "class_examples_all.csv", index=False)


def class_distribution_all(titles, cls_df, fig_path):
    n = [len(VOCAB[d][0]) for d in DATASETS]
    fig, axes = plt.subplots(len(DATASETS), 1, figsize=(5.5, 0.22 * sum(max(k, 2) for k in n) + 0.75 * len(DATASETS)),
                             gridspec_kw={"height_ratios": [max(k, 2) + 2.2 for k in n]})
    for ax, d in zip(axes, DATASETS):
        classes, short, display, _, name = VOCAB[d]
        sub = cls_df[cls_df.Dataset == titles[d]].set_index("Category")
        order = sorted(classes, key=lambda c: (sub.loc[name[c], "Total"], -classes.index(c)))
        v = np.array([sub.loc[name[c], "Total"] for c in order])
        ax.barh([short_display(short[c], display[c]) for c in order], v, color=BAR_COLOR, height=0.7)
        for k, x in enumerate(v):
            ax.text(x + v.max() * 0.01, k, str(int(x)), va="center", fontsize=6.5, color="black")
        ax.set_xlim(0, v.max() * 1.12)
        ax.set_title(f"{titles[d]}: {int(v.sum())} objects", fontsize=8, loc="left")
        ax.tick_params(axis="y", labelsize=7)
        pad = 0.6 + max(0, 2 - len(order)) / 2  # keep bar thickness similar across panels
        ax.set_ylim(-pad, len(order) - 1 + pad)
    axes[-1].set_xlabel("Annotated Objects")
    fig.tight_layout(h_pad=0.6)
    save(fig, fig_path)


def box_area_all(titles, fig_path, out):
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    bins = np.logspace(-5, 0, 51)
    rows = []
    for d in DATASETS:
        _, an = _frames(d)
        rel = an.relative_area.to_numpy()
        h, _ = np.histogram(rel, bins=bins)
        ax.stairs(100 * h / len(rel), bins, color=DATASET_COLOR[d], linestyle=DATASET_STYLE[d], linewidth=1.6,
                  label=f"{titles[d]} (median {100 * np.median(rel):.2g}%)")
        rows.append({"dataset": titles[d], "objects": len(rel), "median": np.median(rel),
                     "p10": np.quantile(rel, 0.1), "p90": np.quantile(rel, 0.9)})
    ax.set_xscale("log")
    ax.set_xlabel("Relative box area (box area / image area)")
    ax.set_ylabel("Objects (%)")
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, fig_path)
    pd.DataFrame(rows).to_csv(out / "box_area_all.csv", index=False)


def run():
    titles = _info()
    out = p("results", "overview")
    fig_dir = out
    out.mkdir(parents=True, exist_ok=True)
    for d in DATASETS:
        assert _char(d, "class_examples.csv").exists(), f"run the audit stage of {d} first"
    summary_table(titles, out)
    cls = classes_table(titles, out)
    class_examples_all(titles, fig_dir / "class_examples_all", out)
    class_distribution_all(titles, cls, fig_dir / "class_distribution_all")
    box_area_all(titles, fig_dir / "box_area_all", out)
    from .overview_rq import run as run_rq
    run_rq()  # cross-dataset RQ figures (src/overview_rq.py)
    print("wrote", out, fig_dir)


if __name__ == "__main__":
    run()
