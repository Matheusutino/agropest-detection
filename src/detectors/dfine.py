"""D-FINE adapter: writes a run-specific YAML that includes the official custom S config and overrides only what the
protocol requires, then runs tools/dfine_entry.py in a subprocess (official solver, transforms, criterion,
post-processor).

Overrides relative to configs/dfine/custom/dfine_hgnetv2_s_custom.yml (all documented in the README):
  * data paths, num_classes=<number of dataset categories>, remap_mscoco_category=False
  * resolution 512: train/val Resize [512,512], collate base_size=512, eval_spatial_size=[512,512]
  * multi-scale training disabled (collate base_size_repeat=None -> no random scales)
  * batch 16 (official 64): lr scaled linearly (README "Customizing Batch Size" rule): 4e-4 -> 1e-4,
    backbone 2e-4 -> 5e-5. EMA decay 0.9999 (official).
  * warm-ups scaled by the training-data fraction f (LR LinearWarmup round(500 f) iterations, EMA round(1000 f)
    updates), so they span the same number of epochs in every data regime; f = 1 gives the official 500 / 1000.
    The official values are counted in iterations, and with 10-25 % of a small dataset they exceed the whole
    early-stopping horizon (e.g. 1 iteration/epoch), so the LR never reaches its target.
  * epochs 220 -> 100; strong-augmentation/stage switch (policy.epoch, collate.stop_epoch) 200 -> 90
    (last 10 epochs without RandomPhotometricDistort/ZoomOut/IoUCrop, like the official last-20-of-220).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

from ..categories import NUM_CLASSES
from ..utils import ROOT, load_config, p, write_json
from . import common_train_cfg, finalize_summary, finished, run_dir

REPO = ROOT / "third_party" / "dfine"
ENTRY = ROOT / "tools" / "dfine_entry.py"
PYTHON = ROOT / "envs" / "dfine" / ".venv" / "bin" / "python"  # isolated env (faster-coco-eval 1.6.x API)
LR_SCALE = 16 / 64


def _train_ops(sz):
    return [
        {"type": "RandomPhotometricDistort", "p": 0.5},
        {"type": "RandomZoomOut", "fill": 0},
        {"type": "RandomIoUCrop", "p": 0.8},
        {"type": "SanitizeBoundingBoxes", "min_size": 1},
        {"type": "RandomHorizontalFlip"},
        {"type": "Resize", "size": [sz, sz]},
        {"type": "SanitizeBoundingBoxes", "min_size": 1},
        {"type": "ConvertPILImage", "dtype": "float32", "scale": True},
        {"type": "ConvertBoxes", "fmt": "cxcywh", "normalize": True},
    ]


def make_config(rd: Path, train_json: Path, val_json: Path, img_folder: Path, epochs: int, stop_epoch: int,
                fraction: float = 1.0) -> Path:
    c = common_train_cfg()
    sz = c["imgsz"]
    official = REPO / load_config()["models"]["dfine_s"]["config"]
    off = yaml.safe_load(open(official))
    groups = off["optimizer"]["params"]
    new_groups = []
    for g in groups:
        g = dict(g)
        if "lr" in g:
            g["lr"] = g["lr"] * LR_SCALE
        new_groups.append(g)
    y = {
        "__include__": [str(official)],
        "output_dir": str(rd),
        "num_classes": NUM_CLASSES,
        "remap_mscoco_category": False,
        "eval_spatial_size": [sz, sz],
        "epochs": epochs,
        "print_freq": 50,
        "checkpoint_freq": 10000,
        "lr_warmup_scheduler": {"type": "LinearWarmup", "warmup_duration": int(round(500 * fraction))},
        "ema": {"type": "ModelEMA", "decay": 0.9999, "warmups": int(round(1000 * fraction)), "start": 0},
        "optimizer": {"type": "AdamW", "params": new_groups, "lr": off["optimizer"]["lr"] * LR_SCALE,
                      "betas": off["optimizer"]["betas"], "weight_decay": off["optimizer"]["weight_decay"]},
        "train_dataloader": {
            "total_batch_size": c["batch"], "num_workers": 8, "shuffle": True,
            "dataset": {"img_folder": str(img_folder), "ann_file": str(train_json),
                        "transforms": {"ops": _train_ops(sz),
                                       "policy": {"name": "stop_epoch", "epoch": stop_epoch,
                                                  "ops": ["RandomPhotometricDistort", "RandomZoomOut", "RandomIoUCrop"]}}},
            "collate_fn": {"type": "BatchImageCollateFunction", "base_size": sz, "base_size_repeat": None,
                           "stop_epoch": stop_epoch, "ema_restart_decay": 0.9999},
        },
        "val_dataloader": {
            "total_batch_size": 32, "num_workers": 8,
            "dataset": {"img_folder": str(img_folder), "ann_file": str(val_json),
                        "transforms": {"ops": [{"type": "Resize", "size": [sz, sz]},
                                               {"type": "ConvertPILImage", "dtype": "float32", "scale": True}]}},
        },
    }
    rd.mkdir(parents=True, exist_ok=True)
    path = rd / "config.yml"
    with open(path, "w") as f:
        yaml.safe_dump(y, f, sort_keys=False)
    return path


def _run(args: list[str], log: Path | None = None):
    env = {**os.environ, "PYTHONHASHSEED": "42", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}  # allocator only (shared GPU); no numerical effect
    cmd = [str(PYTHON), str(ENTRY), *args]
    if log:
        with open(log, "a") as fh:
            r = subprocess.run(cmd, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT)
    else:
        r = subprocess.run(cmd, cwd=REPO, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"D-FINE subprocess failed ({r.returncode}): {' '.join(cmd)} (see {log})")


class Adapter:
    name = "dfine_s"

    def train(self, fraction: float, device: str = "cuda", smoke: bool = False) -> Path:
        rd = run_dir(self.name, fraction, smoke)
        if finished(rd):
            return rd
        cfg = load_config()
        c = common_train_cfg()
        tag = f"f{int(round(100 * fraction)):03d}"
        coco = p(cfg["paths"]["splits"], "coco")
        epochs = 2 if smoke else c["epochs"]
        stop = 1 if smoke else 90
        conf = make_config(rd, coco / f"train_{tag}.json", coco / "val.json", p(cfg["paths"]["images"]),
                           epochs, stop, fraction)
        _run(["train", "--config", str(conf), "--output-dir", str(rd), "--tune", str(p(cfg["models"]["dfine_s"]["checkpoint"])),
              "--seed", str(c["seed"]), "--patience", str(c["patience"])], rd / "train.log")
        es = json.load(open(rd / "es_state.json"))
        hist = es["history"]
        summary = {
            "model": self.name, "fraction": fraction, "run_dir": str(rd), "history": hist,
            "epochs_run": len(hist), "best_epoch": es["best_epoch"] + 1,
            "best_val_mAP50_95_native": es["best_score"], "stopped_early": es["stopped_early"],
            "n_updates": es["n_updates"], "physical_batch": c["batch"], "effective_batch": c["batch"],
            "grad_accumulation": 1, "train_time_s": es["train_time_s"], "peak_mem_mb": es["peak_mem_mb"],
            "n_parameters": es.get("n_parameters"), "best_checkpoint": str(rd / "best.pth"),
            "config": yaml.safe_load(open(conf)),
            "native_val_metric": "D-FINE CocoEvaluator (faster-coco-eval) AP@[.50:.95], EMA weights, maxDets 100, 300 top queries",
        }
        return Path(finalize_summary(rd, summary)["run_dir"])

    def predict(self, rd: Path, ann_file: Path, img_folder: Path, out_json: Path, batch: int = 16) -> dict:
        rd, ann_file, img_folder, out_json = (Path(x).resolve() for x in (rd, ann_file, img_folder, out_json))
        tmp = Path(str(out_json) + ".raw.json")
        _run(["predict", "--config", str(Path(rd) / "config.yml"), "--checkpoint", str(Path(rd) / "best.pth"),
              "--ann-file", str(ann_file), "--img-folder", str(img_folder), "--out", str(tmp), "--batch", str(batch)])
        d = json.load(open(tmp))
        tmp.unlink()
        meta = {**d["meta"], "postprocess": "official DFINEPostProcessor (sigmoid focal scores, top-300 over "
                "queries x classes, no NMS); boxes scaled to original image size", "resize": "512x512 (no letterbox)"}
        write_json(out_json, {"predictions": d["predictions"], "meta": meta})
        return meta

    def bench(self, rd: Path, ann_file: Path, img_folder: Path, out_json: Path, warmup: int = 50) -> dict:
        rd, ann_file, img_folder, out_json = (Path(x).resolve() for x in (rd, ann_file, img_folder, out_json))
        _run(["bench", "--config", str(Path(rd) / "config.yml"), "--checkpoint", str(Path(rd) / "best.pth"),
              "--ann-file", str(ann_file), "--img-folder", str(img_folder), "--out", str(out_json),
              "--warmup", str(warmup)])
        return json.load(open(out_json))
