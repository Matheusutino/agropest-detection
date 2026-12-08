"""Protocol freeze: records every methodological decision (with file hashes) before the first test evaluation."""
from __future__ import annotations

import datetime as dt

from .categories import CLASSES
from .utils import environment_info, load_config, p, read_json, sha256_file, write_json


def freeze(overwrite: bool = False) -> dict:
    cfg = load_config()
    out = p(cfg["paths"]["results"], "protocol_freeze.json")
    if out.exists() and not overwrite:
        return read_json(out)
    files = [p(cfg["paths"]["annotations"], "dataset_coco.json"), p(cfg["paths"]["splits"], "split_manifest.csv"),
             p(cfg["paths"]["splits"], "train_subsets_manifest.csv"), p("configs", "experiment.yaml"),
             p(cfg["paths"]["results"], "rq2", "frozen_bins.json")]
    ck = {m: {"path": v["checkpoint"], "sha256": sha256_file(p(v["checkpoint"]))} for m, v in cfg["models"].items()}
    rec = {
        "dataset": cfg["dataset"], "dataset_info": cfg["dataset_info"],
        "frozen_at": dt.datetime.now().isoformat(timespec="seconds"),
        "note": "Frozen after audit/splitting/smoke tests and before any training of the main runs and any test "
                "evaluation. Smoke tests used only train/val data.",
        "file_sha256": {str(f.relative_to(p())): sha256_file(f) for f in files},
        "pretrained_checkpoints": ck,
        "seed": cfg["seed"], "image_size": cfg["image_size"], "training": cfg["training"],
        "train_fractions": cfg["train_fractions"], "rq2_bins": read_json(files[-1]), "rq4": cfg["rq4"],
        "evaluation": cfg["evaluation"],
        "detector_settings": {
            "yolov8s/yolo26s": {
                "interface": "ultralytics YOLO(...).train/predict", "imgsz": 512, "epochs": 100, "patience": 15,
                "batch": 16, "nbs": 16, "optimizer": "MuSGD (resolved from optimizer=auto at 100% regime)",
                "lr0": 0.01, "momentum": 0.9, "warmup_bias_lr": 0.0, "other_hyp": "library defaults (lrf=0.01 linear, "
                "warmup_epochs=3, weight_decay=5e-4, close_mosaic=10, mosaic=1.0, hsv 0.015/0.7/0.4, translate 0.1, "
                "scale 0.5, fliplr 0.5, randaugment n/a for detect, erasing n/a)", "amp": True, "deterministic": True,
                "selection": "Ultralytics fitness = val mAP50-95, strict improvement",
                "postprocess": "conf 0.001, NMS IoU 0.7 (YOLOv8), max_det 300; YOLO26 nms=False (NMS-free one-to-one head)",
                "test_letterbox": "rect=False -> 512x512 square letterbox"},
            "dfine_s": {
                "interface": "official repo DetSolver via tools/dfine_entry.py (isolated env envs/dfine)", "num_classes": len(CLASSES),
                "config": "configs/dfine/custom/dfine_hgnetv2_s_custom.yml + overrides", "tuning_checkpoint": "dfine_s_coco.pth",
                "resolution": "Resize 512x512 train/val, eval_spatial_size [512,512], collate base_size 512, multi-scale off",
                "batch": 16, "lr": 1e-4, "backbone_lr": 5e-5, "lr_rule": "linear scaling from official 64/4e-4",
                "warmup_iters": "round(500 x data fraction) (official 500 at 100%)", "ema": "decay 0.9999, round(1000 x data fraction) warm-up updates (official 1000 at 100%)", "epochs": 100,
                "aug_stop_epoch": 90, "amp": True, "selection": "val AP50:95 (faster-coco-eval), EMA weights, strict improvement",
                "postprocess": "DFINEPostProcessor top-300, no NMS"},
            "rfdetr_s": {
                "interface": "rfdetr.RFDETRSmall(resolution=512).train/predict", "batch": "4 x grad_accum 4 = 16",
                "multi_scale": False, "scale_jitter": True, "early_stopping": "patience 15, min_delta 0, EMA",
                "eval_max_dets": 100, "other": "library defaults (lr 1e-4, lr_encoder 1.5e-4, wd 1e-4, EMA 0.993, step "
                "scheduler lr_drop 100, AMP auto)", "postprocess": "top-300 (num_select), no NMS, threshold 0.001"},
        },
        "environment": environment_info(),
    }
    write_json(out, rec)
    return rec


if __name__ == "__main__":
    freeze()
