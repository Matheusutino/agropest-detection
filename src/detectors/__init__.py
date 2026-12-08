"""Thin adapters over the official implementations. Every adapter exposes:

    train(fraction, device, smoke=False) -> Path            run dir with train_summary.json and the best checkpoint
    predict(run_dir, ann_file, img_folder, out_json)        COCO-format predictions in the evaluated image coordinates
    bench(run_dir, ann_file, img_folder, out_json)          latency/throughput (batch 1, FP32)
"""
from __future__ import annotations

import json
from pathlib import Path

from ..utils import load_config, p, sha256_file, write_json

MODELS = ["yolov8s", "yolo26s", "dfine_s", "rfdetr_s"]


def get(name: str):
    if name in ("yolov8s", "yolo26s"):
        from . import yolo
        return yolo.Adapter(name)
    if name == "dfine_s":
        from . import dfine
        return dfine.Adapter()
    if name == "rfdetr_s":
        from . import rfdetr
        return rfdetr.Adapter()
    raise KeyError(name)


def run_dir(model: str, fraction: float, smoke: bool = False) -> Path:
    tag = f"f{int(round(100 * fraction)):03d}"
    cfg = load_config()
    return p(cfg["paths"]["smoke_runs" if smoke else "runs"], model, tag)


def finished(rd: Path) -> bool:
    f = rd / "train_summary.json"
    return f.exists() and json.load(open(f)).get("status") == "finished"


def finalize_summary(rd: Path, summary: dict) -> dict:
    ck = Path(summary["best_checkpoint"])
    summary["best_checkpoint_sha256"] = sha256_file(ck)
    summary["status"] = "finished"
    write_json(rd / "train_summary.json", summary)
    return summary


def common_train_cfg() -> dict:
    cfg = load_config()
    return {"epochs": cfg["training"]["max_epochs"], "patience": cfg["training"]["patience"],
            "batch": cfg["training"]["effective_batch_size"], "imgsz": cfg["image_size"], "seed": cfg["seed"]}
