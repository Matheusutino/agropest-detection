"""Dataset characterization of the active dataset (protocol §2.5, §3, §9.2, §10.2): tables (CSV + LaTeX) and figures."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .categories import CLASSES, DISPLAY, NAME, SHORT, TAXONOMY, short_display
from .plotting import save
from .utils import IMAGE_SIZE, load_config, p, read_json, write_json

BAR_COLOR = "#257de0"   # single-series figures (palette slot 1)
BOX_COLOR = "#e24d8b"   # ground-truth boxes on images: magenta (palette slot 5), drawn over a white halo, so it stays
                        # visible on green leaves and on orange/red insects


def to_latex(df: pd.DataFrame, path, caption: str, label: str, index=False, float_fmt="%.1f"):
    path.parent.mkdir(parents=True, exist_ok=True)
    tex = df.to_latex(index=index, escape=True, float_format=lambda x: float_fmt % x, caption=caption, label=label,
                      position="t")
    path.write_text(tex.replace("\\begin{table}[t]", "\\begin{table}[t]\n\\centering\\small"))


def load_frames(cfg):
    im = pd.read_csv(p(cfg["paths"]["annotations"], "images_manifest.csv"))
    an = pd.read_csv(p(cfg["paths"]["annotations"], "annotations_manifest.csv"))
    an = an[an.valid].copy()
    sp = pd.read_csv(p(cfg["paths"]["splits"], "split_manifest.csv"))[["id", "split"]]
    im = im.merge(sp, on="id")
    an = an.merge(sp.rename(columns={"id": "image_id"}), on="image_id")
    an = an.merge(im[["id", "width", "height"]].rename(columns={"id": "image_id"}), on="image_id")
    xywh = np.array([list(map(float, s.split())) for s in an.bbox_xywh])
    an["w"], an["h"] = xywh[:, 2], xywh[:, 3]
    # expected size at the detector input (512): letterbox (Ultralytics) and square stretch (D-FINE, RF-DETR)
    s_lb = IMAGE_SIZE / np.maximum(an.width, an.height)
    an["w_lb"], an["h_lb"] = an.w * s_lb, an.h * s_lb
    an["w_sq"], an["h_sq"] = an.w * IMAGE_SIZE / an.width, an.h * IMAGE_SIZE / an.height
    return im, an


TILE_PX = 240  # pixels per tile in the class-example figures
# Illustrative figures only: images never picked as examples because they carry a visible third-party watermark
# (inspected visually). They stay in the dataset and in every experiment.
EXAMPLE_EXCLUDE = set()


def example_candidates(im, an):
    """Per-image table of TRAINING images for picking illustrative examples (one row per image and category)."""
    tr = an[an.split == "train"].copy()
    xywh = np.array([list(map(float, x.split())) for x in tr.bbox_xywh])
    tr["x0"], tr["y0"], tr["x1"], tr["y1"] = xywh[:, 0], xywh[:, 1], xywh[:, 0] + xywh[:, 2], xywh[:, 1] + xywh[:, 3]
    tr["rel"] = tr.w * tr.h / (tr.width * tr.height)
    ncat = tr.groupby("image_id").category_id.nunique().rename("n_cat")
    g = tr.groupby(["image_id", "category_id"]).agg(rel=("rel", "mean"), n_box=("rel", "size"), x0=("x0", "min"),
                                                    y0=("y0", "min"), x1=("x1", "max"), y1=("y1", "max"),
                                                    width=("width", "first"), height=("height", "first")).reset_index()
    g = g.join(ncat, on="image_id")
    g["fits"] = np.maximum(g.x1 - g.x0, g.y1 - g.y0) <= np.minimum(g.width, g.height)
    gid = im.set_index("id").global_image_id
    g["global_image_id"] = g.image_id.map(gid)
    return g


def pick_example(cand, c, q=None, used=()):
    """Deterministic example for category c (no manual picking).

    Among training images, prefer in this order: only category c in the image; exactly one box; boxes fit in a square
    crop of the shorter image side (no white padding); not watermarked (EXAMPLE_EXCLUDE); then take the image whose mean
    relative box area is closest to the class median (or to quantile q); ties broken by image id."""
    d = cand[(cand.category_id == c) & ~cand.image_id.isin(used)]
    for rule in (lambda x: x.n_cat == 1, lambda x: x.n_box == 1, lambda x: x.fits,
                 lambda x: ~x.global_image_id.isin(EXAMPLE_EXCLUDE)):
        keep = rule(d)
        if keep.any():
            d = d[keep]
    ref = d.rel.median() if q is None else cand[cand.category_id == c].rel.quantile(q)
    d = d.assign(dist=(d.rel - ref).abs()).sort_values(["dist", "image_id"])
    return int(d.image_id.iloc[0])


def example_tile(img, bx: np.ndarray):
    """Square crop centred on the boxes ``bx`` (N x [x, y, w, h], pixels) of a PIL image, downsampled to TILE_PX.

    Same rule for every dataset: side = 3x the object extent, between 25% and 100% of the shorter image side (small
    insects stay visible; large ones keep their whole image); never cuts a box (pads with white only if a box is larger
    than the shorter side). Returns (tile, boxes in tile coordinates)."""
    from PIL import Image
    W, H = img.size
    if len(bx) == 0:  # negative image: central square crop
        side = min(W, H)
        tile = img.crop(((W - side) // 2, (H - side) // 2, (W - side) // 2 + side, (H - side) // 2 + side))
        return tile.resize((min(side, TILE_PX),) * 2, Image.LANCZOS), np.zeros((0, 4))
    ux0, uy0 = bx[:, 0].min(), bx[:, 1].min()
    ux1, uy1 = (bx[:, 0] + bx[:, 2]).max(), (bx[:, 1] + bx[:, 3]).max()
    ext = max(ux1 - ux0, uy1 - uy0)
    side = int(np.ceil(max(ext, min(min(W, H), max(3 * ext, 0.25 * min(W, H))))))
    cx, cy = (ux0 + ux1) / 2, (uy0 + uy1) / 2
    x0 = int(round(np.clip(cx - side / 2, min(0, W - side), max(0, W - side))))
    y0 = int(round(np.clip(cy - side / 2, min(0, H - side), max(0, H - side))))
    if W - side < 0:
        x0 = (W - side) // 2
    if H - side < 0:
        y0 = (H - side) // 2
    tile = Image.new("RGB", (side, side), "white")
    tile.paste(img, (-x0, -y0))
    k = min(1.0, TILE_PX / side)
    tile = tile.resize((max(1, round(side * k)),) * 2, Image.LANCZOS)
    return tile, np.array([[(x - x0) * k, (y - y0) * k, w * k, h * k] for x, y, w, h in bx])


def draw_tile(ax, tile, boxes, title: str, fontsize=6):
    from matplotlib.patches import Rectangle
    ax.imshow(tile)
    m = 0.015 * tile.width  # small margin so boxes on the tile border stay visible
    ax.set_xlim(-m, tile.width + m); ax.set_ylim(tile.height + m, -m)
    # thin coloured line with a white line just outside it (double stroke): visible on any background
    fig = ax.figure
    ax_pt = ax.get_position().width * fig.get_figwidth() * 72  # axes width in points
    o = 0.8 * (tile.width + 2 * m) / ax_pt                     # 0.8 pt in data units
    for x, y, w, h in boxes:
        ax.add_patch(Rectangle((x - o, y - o), w + 2 * o, h + 2 * o, fill=False, edgecolor="white", linewidth=0.8))
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=BOX_COLOR, linewidth=0.8))
    ax.set_title(title, fontsize=fontsize, pad=1.5, color="black")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


def load_tile(im, an, iid, c):
    """Example tile of image ``iid`` with the boxes of category ``c`` (c=None: no boxes)."""
    from PIL import Image, ImageOps
    img = ImageOps.exif_transpose(Image.open(p(im.set_index("id").image_file[iid]))).convert("RGB")
    sel = an[(an.image_id == iid) & (an.category_id == c)] if c is not None else an.iloc[:0]
    bx = np.array([list(map(float, x.split())) for x in sel.bbox_xywh]).reshape(-1, 4)
    return example_tile(img, bx)


def class_examples(im, an, fig_path, csv_path, tile=1.0):
    """One illustrative training image per category (pick_example), with its boxes. Single-category datasets with
    negative images also show one negative image (lowest-id training image without objects)."""
    cand = example_candidates(im, an)
    order = sorted(an.category_id.unique())
    items = []  # (category or None, quantile or None)
    items = [(c, None) for c in order]
    neg = im[(im.split == "train") & ~im.id.isin(an.image_id)].sort_values("id")
    if len(order) == 1 and len(neg):
        items.append((None, None))
    cols = len(items) if len(items) <= 7 else (6 if len(items) <= 12 else 7)
    rows = (len(items) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(tile * cols, (tile + 0.2) * rows), squeeze=False)
    picked, used = [], []
    for ax, (c, q) in zip(axes.flat, items):
        iid = int(neg.id.iloc[0]) if c is None else pick_example(cand, c, q, used)
        used.append(iid)
        t, tb = load_tile(im, an, iid, c)
        title = ("No object (negative)" if c is None else
                 short_display(SHORT[CLASSES[c]], DISPLAY[CLASSES[c]]) if q is None else f"P{int(round(100 * q))} size")
        draw_tile(ax, t, tb, title)
        picked.append({"category": "none (negative image)" if c is None else CLASSES[c], "image_id": iid,
                       "global_image_id": im.set_index("id").global_image_id[iid], "n_boxes": len(tb),
                       "size_target": "negative" if c is None else "class median" if q is None else f"P{int(round(100 * q))}"})
    for ax in list(axes.flat)[len(items):]:
        ax.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.94, bottom=0.005, wspace=0.04, hspace=0.22)
    save(fig, fig_path)
    pd.DataFrame(picked).to_csv(csv_path, index=False)


def run():
    cfg = load_config()
    out = p(cfg["paths"]["results"], "audit", "characterization")
    fig_dir = out  # figures next to the characterization tables
    out.mkdir(parents=True, exist_ok=True)
    im, an = load_frames(cfg)
    title = cfg["dataset_info"]["title"]

    # ---------------- dataset summary (human-readable) + machine-readable overview
    npi = an.groupby("image_id").size()
    cpi = an.groupby("image_id").category_id.nunique()
    cc = an.groupby("category_id").size()
    rel = an.w * an.h / (an.width * an.height)
    long_side = np.maximum(im.width, im.height)
    sp = im.split.value_counts()
    summ = pd.Series({
        "Images": f"{len(im)}",
        "Annotated objects": f"{len(an)}",
        "Classes": f"{an.category_id.nunique()}",
        "Objects per image (mean / max)": f"{npi.mean():.2f} / {int(npi.max())}",
        "Images without objects": f"{int((~im.id.isin(npi.index)).sum())}",
        "Images with >1 object": f"{int((npi > 1).sum())} ({100 * (npi > 1).sum() / len(im):.1f}%)",
        "Images with >1 class": f"{int((cpi > 1).sum())}",
        "Image size, median (W x H)": f"{int(im.width.median())} x {int(im.height.median())}",
        "Image long side (min-max)": f"{int(long_side.min())}-{int(long_side.max())}",
        "Relative box area, median": f"{rel.median():.4f}",
        "Objects per class (min-max)": f"{int(cc.min())}-{int(cc.max())}",
        "Imbalance ratio (max/min)": f"{cc.max() / cc.min():.2f}",
        "Train / Val / Test images": f"{sp.get('train', 0)} / {sp.get('val', 0)} / {sp.get('test', 0)}",
    }, name=title)
    summ.index.name = "Characteristic"
    summ.to_csv(out / "dataset_summary.csv")
    to_latex(summ.reset_index(), out / "dataset_summary.tex", f"Summary of the {title} dataset.", "tab:dataset_summary")
    overview = pd.Series({"images": len(im), "objects": len(an), "classes": an.category_id.nunique(),
                          "objects_per_image_mean": round(npi.mean(), 3), "objects_per_image_max": int(npi.max()),
                          "images_multi_object": int((npi > 1).sum()), "images_multi_class": int((cpi > 1).sum()),
                          "imbalance_ratio_max_min": round(cc.max() / cc.min(), 2)})
    overview.to_csv(out / "overview.csv", header=["value"])

    # ---------------- class distribution (+ role)
    cd = pd.DataFrame({"objects": an.groupby("category_id").size(), "images": an.groupby("category_id").image_id.nunique()})
    cd.index = [CLASSES[i] for i in cd.index]
    cd["granularity"] = [TAXONOMY[c][0] for c in cd.index]
    cd["agronomic_role"] = [TAXONOMY[c][2] for c in cd.index]
    cd.index = [NAME[c] for c in cd.index]
    cd = cd.sort_values("objects", ascending=False)
    cd.loc["Total"] = [cd.objects.sum(), len(im), "", ""]
    cd.to_csv(out / "class_distribution.csv")
    to_latex(cd[["objects", "images", "agronomic_role"]].reset_index().rename(columns={"index": "Category"}),
             out / "class_distribution.tex", "Annotated objects and images per category.", "tab:classes")

    # ---------------- split distribution
    sd = im.split.value_counts().reindex(["train", "val", "test"]).rename("images").to_frame()
    sd["objects"] = an.split.value_counts().reindex(["train", "val", "test"])
    sd["proportion"] = (sd.images / sd.images.sum()).round(4)
    sd.to_csv(out / "split_images.csv")
    to_latex(sd.reset_index(), out / "split_images.tex", "Images and objects per partition.", "tab:split", float_fmt="%.3f")
    sc = pd.crosstab(an.category_id, an.split)[["train", "val", "test"]]
    sc.index = [NAME[CLASSES[i]] for i in sc.index]
    sc["test_fraction"] = (sc.test / sc.sum(1)).round(3)
    sc.to_csv(out / "split_objects_per_class.csv")
    to_latex(sc.reset_index().rename(columns={"index": "Category"}), out / "split_objects_per_class.tex",
             "Objects per category in each partition (class support).", "tab:split_classes", float_fmt="%.3f")
    if "original_split" in im.columns and im.original_split.notna().any():  # authors' split vs. protocol split
        osx = pd.crosstab(im.original_split, im.split).reindex(index=["train", "val", "test"], columns=["train", "val", "test"],
                                                              fill_value=0)
        osx.to_csv(out / "original_vs_protocol_split.csv")

    # ---------------- image sizes
    sizes = im.groupby(["width", "height"]).size().rename("n").reset_index().sort_values("n", ascending=False)
    sizes.to_csv(out / "image_sizes.csv", index=False)
    im[["width", "height"]].describe().to_csv(out / "image_dims_summary.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
    ax[0].hist(np.log10(im.width * im.height / 1e6), bins=40, color=BAR_COLOR)
    ax[1].hist(im.width / im.height, bins=40, color=BAR_COLOR)
    ax[0].set_xlabel("log10(megapixels)"); ax[0].set_ylabel("Images")
    ax[1].set_xlabel("aspect ratio (width / height)")
    save(fig, fig_dir / "image_sizes")

    # ---------------- objects per image
    opi = npi.value_counts().sort_index()
    opi.rename("images").to_csv(out / "objects_per_image.csv")
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ax.bar(opi.index, opi.values, width=0.7, color=BAR_COLOR)
    ax.set_yscale("log"); ax.set_xlabel("objects per image"); ax.set_ylabel("Images (log)")
    ax.set_xticks(opi.index)
    save(fig, fig_dir / "objects_per_image")

    # ---------------- class distribution figure
    order = an.groupby("category_id").size().sort_values().index
    v = np.array([(an.category_id == c).sum() for c in order])
    fig, ax = plt.subplots(figsize=(5.5, max(2.5, 0.27 * len(order) + 0.6)))
    ax.barh([SHORT[CLASSES[c]] for c in order], v, color=BAR_COLOR, height=0.7)
    for k, n in enumerate(v):
        ax.text(n + 0.01 * v.max(), k, str(int(n)), va="center", fontsize=7)
    ax.set_xlabel("Annotated Objects"); ax.grid(axis="y", visible=False)
    ax.set_title(f"{title}: {int(v.sum())} objects", fontsize=9)
    save(fig, fig_dir / "class_distribution")
    class_examples(im, an, fig_dir / "class_examples", out / "class_examples.csv")

    # ---------------- box sizes
    fig, ax = plt.subplots(1, 3, figsize=(9, 2.6))
    ax[0].hist(np.log10(an.w), bins=40, color=BAR_COLOR)
    ax[1].hist(np.log10(an.h), bins=40, color=BAR_COLOR)
    ax[2].hist(np.log10(an.relative_area), bins=50, color=BAR_COLOR)
    ax[0].set_xlabel("log10 box width (px, original)"); ax[1].set_xlabel("log10 box height (px, original)")
    ax[2].set_xlabel("log10 relative area")
    for t in np.log10([0.01, 0.05, 0.20]):
        ax[2].axvline(t, color="#666666", lw=1, ls="--")
    ax[0].set_ylabel("Objects")
    save(fig, fig_dir / "box_sizes")

    # ---------------- expected sizes at 512 input
    rows = []
    for mode, wc, hc in [("letterbox (YOLO)", "w_lb", "h_lb"), ("square resize (D-FINE, RF-DETR)", "w_sq", "h_sq"),
                         ("original resolution", "w", "h")]:
        ms = np.minimum(an[wc], an[hc])
        rows.append({"preprocessing": mode, "objects": len(an), "min_side_lt4": int((ms < 4).sum()),
                     "min_side_lt8": int((ms < 8).sum()), "min_side_lt16": int((ms < 16).sum()),
                     "pct_lt16": round(100 * (ms < 16).mean(), 2), "median_w": round(an[wc].median(), 1),
                     "median_h": round(an[hc].median(), 1), "median_area_px2": round((an[wc] * an[hc]).median(), 1)})
    e512 = pd.DataFrame(rows)
    e512["median_relative_area"] = round(an.relative_area.median(), 5)
    e512.to_csv(out / "box_sizes_at_512.csv", index=False)
    to_latex(e512, out / "box_sizes_at_512.tex", "Expected object sizes at the 512-pixel network input.",
             "tab:box512", float_fmt="%.2f")
    fig, ax = plt.subplots(figsize=(4.5, 2.6))
    ax.hist(np.log2(np.minimum(an.w_lb, an.h_lb)), bins=40, color=BAR_COLOR)
    for t in [4, 8, 16]:
        ax.axvline(np.log2(t), color="#666666", lw=1, ls="--")
    ax.set_xlabel("log2 shorter box side at 512 input (letterbox), px"); ax.set_ylabel("Objects")
    save(fig, fig_dir / "box_min_side_512")

    # ---------------- RQ2 bins (training set only) -> frozen before test evaluation
    tr = an[an.split == "train"]
    bins, labels = cfg["rq2"]["bins"], cfg["rq2"]["labels"]
    bt = pd.cut(tr.relative_area, bins, right=False, labels=labels).value_counts().reindex(labels, fill_value=0)
    use_initial = bool((bt >= cfg["rq2"]["min_objects_per_bin_train"]).all())
    if use_initial:
        frozen = {"bins": bins, "labels": labels, "rule": "initial bins (all >= min objects in train)"}
    else:  # fallback: tertiles of the training distribution
        q = tr.relative_area.quantile([1 / 3, 2 / 3]).tolist()
        frozen = {"bins": [0.0, *q, 1.0000001], "labels": ["small_q", "medium_q", "large_q"],
                  "rule": "training tertiles (initial bins insufficient)"}
    frozen["initial_bin_train_counts"] = {k: int(v) for k, v in bt.items()}
    frozen["train_counts"] = {k: int(v) for k, v in pd.cut(tr.relative_area, frozen["bins"], right=False,
                                                           labels=frozen["labels"]).value_counts().items()}
    fb = p(cfg["paths"]["results"], "rq2", "frozen_bins.json")
    if fb.exists():  # frozen before any test evaluation: never overwritten
        assert read_json(fb)["bins"] == frozen["bins"], "recomputed bins differ from the frozen ones"
    else:
        write_json(fb, frozen)
    bt.rename("train_objects").to_csv(out / "rq2_initial_bins_train.csv")
    allb = pd.cut(an.relative_area, frozen["bins"], right=False, labels=frozen["labels"])
    pd.crosstab(an.category_id.map(lambda c: CLASSES[c]), allb).to_csv(out / "class_by_size_bin_all.csv")

    # ---------------- RQ3 subsets table
    sub = pd.read_csv(p(cfg["paths"]["splits"], "train_subsets_manifest.csv"))
    n100 = int(sub.in_f100.sum())
    rows = []
    for f in cfg["train_fractions"]:
        col = f"in_f{int(round(100 * f)):03d}"
        ids = set(sub.id[sub[col]])
        a = an[an.image_id.isin(ids)]
        r = {"nominal": f, "effective": round(len(ids) / n100, 4), "images": len(ids), "objects": len(a),
             "classes": a.category_id.nunique()}
        for c in range(len(CLASSES)):
            r[SHORT[CLASSES[c]]] = int((a.category_id == c).sum())
        rows.append(r)
    st = pd.DataFrame(rows)
    st.to_csv(out / "train_subsets.csv", index=False)
    to_latex(st[["nominal", "effective", "images", "objects", "classes"]], out / "train_subsets.tex",
             "Nested training subsets (RQ3).", "tab:subsets", float_fmt="%.3f")
    to_latex(st.drop(columns=["objects", "classes"]).set_index("nominal").T.reset_index(),
             out / "train_subsets_per_class.tex", "Objects per category in each training subset.", "tab:subsets_cls",
             float_fmt="%.3f")
    print(summ.to_string()); print(e512.to_string()); print(frozen["rule"], frozen["train_counts"])
    print(st[["nominal", "effective", "images", "objects", "classes"]].to_string())


if __name__ == "__main__":
    run()
