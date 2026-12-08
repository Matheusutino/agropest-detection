"""Common evaluator (pycocotools) used for every detector, regime and condition.

All metrics are kept in [0, 1]. Standard COCO parameters: 10 IoU thresholds 0.50:0.05:0.95, 101 recall points,
maxDets = [1, 10, 100] (COCO applies maxDets per image *per category* during matching and per image for AR).
"""
from __future__ import annotations

import contextlib
import copy
import io
from pathlib import Path

import numpy as np
import pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .categories import CLASSES
from .utils import read_json


def _coco_from_dict(d: dict) -> COCO:
    c = COCO()
    c.dataset = copy.deepcopy(d)
    with contextlib.redirect_stdout(io.StringIO()):
        c.createIndex()
    return c


def restrict_gt(gt: dict, image_ids: set[int] | None = None, cat_ids: list[int] | None = None) -> dict:
    imgs = [i for i in gt["images"] if image_ids is None or i["id"] in image_ids]
    keep = {i["id"] for i in imgs}
    cats = [c for c in gt["categories"] if cat_ids is None or c["id"] in cat_ids]
    kc = {c["id"] for c in cats}
    anns = [a for a in gt["annotations"] if a["image_id"] in keep and a["category_id"] in kc]
    return {**gt, "images": imgs, "annotations": anns, "categories": cats}


def run_cocoeval(gt: dict, preds: list[dict]) -> tuple[COCOeval, dict]:
    """Evaluate predictions restricted to gt images/categories; returns COCOeval (with evalImgs kept) + summary."""
    keep_img = {i["id"] for i in gt["images"]}
    keep_cat = {c["id"] for c in gt["categories"]}
    p_in = [p for p in preds if p["image_id"] in keep_img]
    p_eval = [p for p in p_in if p["category_id"] in keep_cat]
    info = {"n_images": len(keep_img), "n_gt": len(gt["annotations"]), "n_pred_total": len(p_in),
            "n_pred_evaluated": len(p_eval), "n_pred_out_of_vocabulary": len(p_in) - len(p_eval)}
    cg = _coco_from_dict(gt)
    with contextlib.redirect_stdout(io.StringIO()):
        cd = cg.loadRes(copy.deepcopy(p_eval)) if p_eval else _empty_res(cg)
        E = COCOeval(cg, cd, "bbox")
        E.params.maxDets = [1, 10, 100]
        E.evaluate()
        E.accumulate()
        E.summarize()
    s = E.stats
    out = {"mAP50_95": float(s[0]), "mAP50": float(s[1]), "mAP75": float(s[2]),
           "AR1": float(s[6]), "AR10": float(s[7]), "AR100": float(s[8]), **info}
    out["per_class"] = per_class_ap(E)
    return E, out


def _empty_res(cg: COCO) -> COCO:
    c = COCO()
    c.dataset = {"images": cg.dataset["images"], "categories": cg.dataset["categories"], "annotations": []}
    c.createIndex()
    return c


def per_class_ap(E: COCOeval) -> list[dict]:
    """AP@[.5:.95], AP50, AP75, AR100 per category; classes without GT in the evaluated set get NaN
    (COCO marks them -1 and excludes them from the mean)."""
    prec = E.eval["precision"]  # [T, R, K, A, M]
    rec = E.eval["recall"]      # [T, K, A, M]
    a_all = E.params.areaRngLbl.index("all")
    m100 = E.params.maxDets.index(100)
    rows = []
    gt_count = {}
    for a in E.cocoGt.dataset["annotations"]:
        gt_count[a["category_id"]] = gt_count.get(a["category_id"], 0) + 1
    for k, cid in enumerate(E.params.catIds):
        pk = prec[:, :, k, a_all, m100]
        def ap(x):
            x = x[x > -1]
            return float(x.mean()) if x.size else float("nan")
        r = rec[:, k, a_all, m100]
        rows.append({"category_id": cid, "category": CLASSES[cid], "support": gt_count.get(cid, 0),
                     "AP50_95": ap(pk), "AP50": ap(pk[0]), "AP75": ap(pk[5]),
                     "AR100": float(r[r > -1].mean()) if (r > -1).any() else float("nan")})
    return rows


def pr_curves(E: COCOeval) -> dict:
    """Precision at the 101 recall points (area=all, maxDet=100): mean over classes, IoU=.50 and mean over IoUs."""
    a_all = E.params.areaRngLbl.index("all")
    m100 = E.params.maxDets.index(100)
    prec = E.eval["precision"][:, :, :, a_all, m100]  # T, R, K
    x = np.where(prec > -1, prec, np.nan)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        p50 = np.nanmean(x[0], axis=1)                      # R (mean over classes)
        p75 = np.nanmean(x[5], axis=1)
        p5095 = np.nanmean(np.nanmean(x, axis=0), axis=1)    # mean over IoUs, then classes
    return {"recall": E.params.recThrs.tolist(),
            "precision_iou50": p50.tolist(),
            "precision_iou75": p75.tolist(),
            "precision_iou50_95": p5095.tolist(),
            "per_class_iou50": {CLASSES[c]: np.where(prec[0, :, k] > -1, prec[0, :, k], np.nan).tolist()
                                for k, c in enumerate(E.params.catIds)}}


def gt_matches(E: COCOeval) -> pd.DataFrame:
    """Per-GT match flags reused from the full COCO evaluation (area=all, maxDet=100, same-class, one-to-one,
    greedy by score). Columns: ann_id, matched@IoU for each of the 10 thresholds, matched score."""
    T = E.params.iouThrs
    a_all = E.params.areaRng[E.params.areaRngLbl.index("all")]
    rows = []
    for e in E.evalImgs:
        if e is None or e["aRng"] != a_all or e["maxDet"] != 100:
            continue
        gtm = e["gtMatches"]  # [T, G] matched dt id (0 = unmatched)
        for g, gid in enumerate(e["gtIds"]):
            if e["gtIgnore"][g]:
                continue
            r = {"ann_id": gid, "image_id": e["image_id"], "category_id": e["category_id"]}
            for t, thr in enumerate(T):
                r[f"m{int(round(thr * 100))}"] = bool(gtm[t, g] > 0)
            rows.append(r)
    return pd.DataFrame(rows)


def evaluate_all(gt: dict, preds: list[dict]) -> tuple[dict, dict[str, COCOeval]]:
    """Evaluation over all test images and all categories of the dataset (key "all")."""
    E, res = run_cocoeval(gt, preds)
    return {"all": res}, {"all": E}


def load_gt(path: Path) -> dict:
    return read_json(path)
