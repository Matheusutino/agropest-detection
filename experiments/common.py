"""Shared experiment helpers: cached predictions, evaluation persistence, table/figure helpers."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detectors import MODELS, finished, get, run_dir  # noqa: E402
from src.evaluation import evaluate_all, gt_matches, load_gt, pr_curves  # noqa: E402
from src.plotting import MODEL_LABEL  # noqa: E402
from src.utils import fmt_pct, load_config, p, read_json, write_json  # noqa: E402

CFG = load_config()
TEST_JSON = p(CFG["paths"]["splits"], "coco", "test.json")
VAL_JSON = p(CFG["paths"]["splits"], "coco", "val.json")
IMG_DIR = p(CFG["paths"]["images"])
R_ROOT = p(CFG["paths"]["results"])
F_ROOT = p(CFG["paths"]["figures"])
PRED_ROOT = p(CFG["paths"]["predictions"])


def available_models(fraction: float, models=None) -> list[str]:
    out = []
    for m in models or MODELS:
        if finished(run_dir(m, fraction)):
            out.append(m)
        else:
            print(f"[skip] {m} f={fraction}: training not finished")
    return out


def cached_predictions(model: str, fraction: float, ann: Path, img_folder: Path, out: Path) -> list[dict]:
    """Run official inference once; reuse when the stored checkpoint hash matches the current best checkpoint."""
    rd = run_dir(model, fraction)
    summ = read_json(rd / "train_summary.json")
    if out.exists():
        d = read_json(out)
        if d.get("meta", {}).get("checkpoint_sha256") == summ["best_checkpoint_sha256"] and d["meta"].get("ann_file") == str(ann) \
                and d["meta"].get("img_folder") == str(img_folder):
            return d["predictions"]
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = get(model).predict(rd, ann, img_folder, out)
    d = read_json(out)
    d["meta"] = {**meta, "checkpoint": summ["best_checkpoint"], "checkpoint_sha256": summ["best_checkpoint_sha256"],
                 "ann_file": str(ann), "img_folder": str(img_folder), "model": model, "fraction": fraction}
    write_json(out, d)
    return d["predictions"]


def evaluate_and_save(gt: dict, preds: list[dict], out_dir: Path, tag: str, keep_matches: bool = False) -> dict:
    res, evals = evaluate_all(gt, preds)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / f"{tag}_metrics.json", res)
    write_json(out_dir / f"{tag}_pr.json", {k: pr_curves(E) for k, E in evals.items()})
    if keep_matches:
        gt_matches(evals["all"]).to_csv(out_dir / f"{tag}_matches.csv", index=False)
    return res


def pct(x, nd=1):
    return fmt_pct(x, nd)


def to_latex(df: pd.DataFrame, path: Path, caption: str, label: str, index=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    tex = df.to_latex(index=index, escape=True, caption=caption, label=label, position="t")
    path.write_text(tex.replace("\\begin{table}[t]", "\\begin{table}[t]\n\\centering\\small"))


def save_table(df: pd.DataFrame, stem: Path, caption: str, label: str, index=False):
    stem.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(stem.with_suffix(".csv"), index=index)
    to_latex(df, stem.with_suffix(".tex"), caption, label, index=index)


def label(m):
    return MODEL_LABEL[m]


def draw_examples(gt: dict, preds_by_model: dict[str, list], image_ids: list[int], out: Path, img_folder: Path,
                  score_thr: float = 0.3):
    """GT (green) and predictions with score >= score_thr: correct class & IoU>=0.5 (blue) or incorrect (red)."""
    from PIL import Image, ImageDraw

    from src.audit import montage
    from src.categories import CLASSES, SHORT

    imgs = {i["id"]: i for i in gt["images"]}
    A = {}
    for a in gt["annotations"]:
        A.setdefault(a["image_id"], []).append(a)

    def iou(a, b):
        ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
        iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
        i = ix * iy
        return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)

    tiles, caps = [], []
    for m, P in preds_by_model.items():
        byimg = {}
        for q in P:
            byimg.setdefault(q["image_id"], []).append(q)
        for iid in image_ids:
            im = Image.open(img_folder / imgs[iid]["file_name"]).convert("RGB")
            d = ImageDraw.Draw(im)
            lw = max(2, im.width // 250)
            for a in A.get(iid, []):
                x, y, w, h = a["bbox"]
                d.rectangle([x, y, x + w, y + h], outline=(0, 200, 0), width=lw)
            for q in sorted(byimg.get(iid, []), key=lambda q: -q["score"]):
                if q["score"] < score_thr:
                    break
                ok = any(a["category_id"] == q["category_id"] and iou(a["bbox"], q["bbox"]) >= 0.5 for a in A.get(iid, []))
                col = (40, 90, 255) if ok else (230, 30, 30)
                x, y, w, h = q["bbox"]
                d.rectangle([x, y, x + w, y + h], outline=col, width=lw)
                d.text((x + 3, y + 3), f"{SHORT[CLASSES[q['category_id']]] if q['category_id'] < len(CLASSES) else 'out-of-vocab'} {q['score']:.2f}", fill=col)
            tiles.append(im)
            caps.append(f"{label(m)} | {imgs[iid]['global_image_id'][-18:]}")
    montage(tiles, len(image_ids), 260, out, caps)
