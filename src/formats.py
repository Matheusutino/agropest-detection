"""Detector-specific dataset views built from the dataset's single annotation file (symlinks, no image copies).

  data/<dataset>/splits/coco/{train_f010..train_f100,val,test}.json   COCO (category ids 0..K-1), file_name relative
                                                                      to data/<dataset>/images -> D-FINE + evaluator
  data/<dataset>/formats/yolo/<split>/{images,labels}/ + data_fXXX.yaml  -> Ultralytics
  data/<dataset>/formats/rfdetr/fXXX/{train,valid,test}/_annotations.coco.json + image symlinks -> rfdetr
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import yaml

from .categories import CLASSES
from .utils import load_config, p, read_json, write_json


def frac_tag(f: float) -> str:
    return f"f{int(round(100 * f)):03d}"


def split_image_ids(cfg) -> dict[str, set[int]]:
    sm = pd.read_csv(p(cfg["paths"]["splits"], "split_manifest.csv"))
    sub = pd.read_csv(p(cfg["paths"]["splits"], "train_subsets_manifest.csv"))
    out = {"val": set(sm.id[sm.split == "val"]), "test": set(sm.id[sm.split == "test"])}
    for f in cfg["train_fractions"]:
        out[f"train_{frac_tag(f)}"] = set(sub.id[sub[f"in_{frac_tag(f)}"]])
    assert out["train_f100"] == set(sm.id[sm.split == "train"])
    return out


def subset_coco(coco: dict, ids: set[int]) -> dict:
    return {**coco, "images": [i for i in coco["images"] if i["id"] in ids],
            "annotations": [a for a in coco["annotations"] if a["image_id"] in ids]}


def _link(src: Path, dst: Path):
    if dst.is_symlink() or dst.exists():
        return
    os.symlink(os.path.relpath(src, dst.parent), dst)


def build_all() -> None:
    cfg = load_config()
    coco = read_json(p(cfg["paths"]["annotations"], "dataset_coco.json"))
    img_root = p(cfg["paths"]["images"])
    ids = split_image_ids(cfg)
    coco_dir = p(cfg["paths"]["splits"], "coco")
    for name, s in ids.items():
        write_json(coco_dir / f"{name}.json", subset_coco(coco, s))

    by_img = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    imgs = {i["id"]: i for i in coco["images"]}

    # ---- YOLO
    yroot = p(cfg["paths"]["formats"], "yolo")
    for name, s in ids.items():
        idir, ldir = yroot / name / "images", yroot / name / "labels"
        idir.mkdir(parents=True, exist_ok=True)
        ldir.mkdir(parents=True, exist_ok=True)
        for iid in sorted(s):
            im = imgs[iid]
            _link(img_root / im["file_name"], idir / im["file_name"])
            W, H = im["width"], im["height"]
            lines = []
            for a in by_img.get(iid, []):
                x, y, w, h = a["bbox"]
                lines.append(f"{a['category_id']} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
            (ldir / (Path(im["file_name"]).stem + ".txt")).write_text("\n".join(lines) + "\n")
    for f in cfg["train_fractions"]:
        t = frac_tag(f)
        data = {"path": str(yroot), "train": f"train_{t}/images", "val": "val/images", "test": "test/images",
                "names": {i: c for i, c in enumerate(CLASSES)}}
        with open(yroot / f"data_{t}.yaml", "w") as fh:
            yaml.safe_dump(data, fh, sort_keys=False)

    # ---- RF-DETR (Roboflow COCO layout)
    rroot = p(cfg["paths"]["formats"], "rfdetr")
    for f in cfg["train_fractions"]:
        t = frac_tag(f)
        for split, key in [("train", f"train_{t}"), ("valid", "val"), ("test", "test")]:
            d = rroot / t / split
            d.mkdir(parents=True, exist_ok=True)
            sc = subset_coco(coco, ids[key])
            write_json(d / "_annotations.coco.json", sc)
            for im in sc["images"]:
                _link(img_root / im["file_name"], d / im["file_name"])
    print("formats built:", {k: len(v) for k, v in ids.items()})


if __name__ == "__main__":
    build_all()
