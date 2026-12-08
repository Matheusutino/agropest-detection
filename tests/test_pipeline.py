"""Sanity tests for the active dataset (no test-set metric is computed here). Run:
    AGROPEST_DATASET=<insect12c|cotton> uv run python tests/test_pipeline.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation import evaluate_all, gt_matches, load_gt  # noqa: E402
from src.metrics import absolute_drop, recovered, relative_drop  # noqa: E402
from src.utils import load_config, p, read_json  # noqa: E402

P = load_config()["paths"]


def _val():
    return load_gt(p(P["splits"], "coco", "val.json"))


def _perfect(gt, shift=0.0):
    out = []
    for a in gt["annotations"]:
        x, y, w, h = a["bbox"]
        out.append({"image_id": a["image_id"], "category_id": a["category_id"], "bbox": [x + shift * w, y, w, h],
                    "score": 0.99})
    return out


def test_perfect_predictions():
    gt = _val()
    res, ev = evaluate_all(gt, _perfect(gt))
    assert abs(res["all"]["mAP50_95"] - 1.0) < 1e-9, res["all"]["mAP50_95"]
    m = gt_matches(ev["all"])
    assert len(m) == len(gt["annotations"]) and m.m50.all() and m.m95.all()


def test_shifted_predictions():
    gt = _val()
    res, _ = evaluate_all(gt, _perfect(gt, 0.3))  # IoU = 0.7/1.3 = 0.538
    assert abs(res["all"]["mAP50"] - 1.0) < 1e-9 and res["all"]["mAP75"] == 0.0


def test_empty_predictions():
    gt = _val()
    res, ev = evaluate_all(gt, [])
    assert res["all"]["mAP50_95"] == 0.0
    assert not gt_matches(ev["all"]).m50.any()


def test_derived_metrics():
    assert recovered(0.3, 0.6) == 50.0 and math.isnan(recovered(0.3, 0.0))
    assert abs(absolute_drop(0.5, 0.4) - 10.0) < 1e-9 and absolute_drop(0.4, 0.5) < 0
    assert abs(relative_drop(0.5, 0.4) - 20.0) < 1e-9 and math.isnan(relative_drop(0.0, 0.1))


def test_split_integrity():
    sm = pd.read_csv(p(P["splits"], "split_manifest.csv"))
    assert sm.id.is_unique and set(sm.split) == {"train", "val", "test"}
    # duplicate / sequence groups never cross partitions
    assert (sm.groupby("group_id").split.nunique() == 1).all()
    sub = pd.read_csv(p(P["splits"], "train_subsets_manifest.csv"))
    tr = set(sm[sm.split == "train"].id)
    cols = sorted([c for c in sub.columns if c.startswith("in_f")])
    prev = None
    for c in cols:  # nested subsets of the training set
        s = set(sub[sub[c]].id)
        assert s <= tr
        if prev is not None:
            assert prev <= s
        prev = s


def test_rq4_reference_gt():
    gt = read_json(p(P["rq4_images"], "gt_reference.json"))
    test = read_json(p(P["splits"], "coco", "test.json"))
    assert len(gt["images"]) == len(test["images"]) and len(gt["annotations"]) == len(test["annotations"])
    ims = {i["id"]: i for i in gt["images"]}
    for i in gt["images"]:
        assert max(i["width"], i["height"]) == 512
    for a in gt["annotations"]:
        x, y, w, h = a["bbox"]
        im = ims[a["image_id"]]
        assert x >= -1e-6 and y >= -1e-6 and x + w <= im["width"] + 1e-6 and y + h <= im["height"] + 1e-6


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:
                fails += 1
                print(f"FAIL {name}: {e!r}")
    sys.exit(1 if fails else 0)
