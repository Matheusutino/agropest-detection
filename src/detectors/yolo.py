"""Ultralytics adapter (YOLOv8-S, YOLO26-S). Training, preprocessing (letterbox, BGR->RGB, /255), augmentation,
loss, NMS / end-to-end decoding and coordinate restoration are entirely done by the official library.

Resolved optimisation settings (frozen for all data regimes, see README / protocol_freeze.json):
  * nbs=16 so that the effective batch is 16 (Ultralytics' default nbs=64 would accumulate gradients to 64).
  * optimizer='auto' resolves to MuSGD(lr0=0.01, momentum=0.9, warmup_bias_lr=0) for the 100% regime
    (iterations = ceil(2317/16)*100 = 14,500 > 10,000) but to AdamW for regimes with <=10,000 iterations;
    the 100%-resolved values are pinned explicitly so the optimiser does not change across RQ3 regimes.
  * all other hyper-parameters (lrf, warmup_epochs, weight_decay, close_mosaic, augmentation) = library defaults.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import torch

from ..utils import load_config, p, write_json
from . import common_train_cfg, finalize_summary, finished, run_dir

PINNED = {"optimizer": "MuSGD", "lr0": 0.01, "momentum": 0.9, "warmup_bias_lr": 0.0, "nbs": 16}
PRED = {"conf": 0.001, "iou": 0.7, "max_det": 300, "rect": False}  # Ultralytics' official validation post-processing settings
# YOLO26 is an NMS-free (end-to-end, one-to-one head) design. In ultralytics 8.4.226 the default nms=None runs the
# one-to-many head + NMS; nms=False selects the NMS-free one-to-one head. We use the NMS-free head for YOLO26 both in
# training-time validation (checkpoint selection) and at test time, and keep NMS for YOLOv8 (no one-to-one head).
NMS = {"yolov8s": None, "yolo26s": False}


class Adapter:
    def __init__(self, name: str):
        self.name = name
        self.ckpt = p(load_config()["models"][name]["checkpoint"])

    # ------------------------------------------------------------------------------------------------ train
    def train(self, fraction: float, device: str = "cuda", smoke: bool = False) -> Path:
        from ultralytics import YOLO

        rd = run_dir(self.name, fraction, smoke)
        if finished(rd):
            return rd
        c = common_train_cfg()
        tag = f"f{int(round(100 * fraction)):03d}"
        data = p(load_config()["paths"]["formats"], "yolo", f"data_{tag}.yaml")
        rec = {"peak_mem_mb": 0.0, "n_updates": 0, "epoch_n_batches": []}

        def on_epoch_end(tr):
            rec["peak_mem_mb"] = max(rec["peak_mem_mb"], torch.cuda.max_memory_allocated() / 2**20)
            rec["n_updates"] += len(tr.train_loader)  # accumulate == 1 (nbs == batch) -> one step per batch
            rec["epoch_n_batches"].append(len(tr.train_loader))
            torch.cuda.reset_peak_memory_stats()
            write_json(rd / "adapter_records.json", rec)

        last = rd / "weights" / "last.pt"
        t0 = time.time()
        if last.exists():
            if (rd / "adapter_records.json").exists():
                rec.update(json.load(open(rd / "adapter_records.json")))
            model = YOLO(str(last))
            model.add_callback("on_train_epoch_end", on_epoch_end)
            model.train(resume=True)
        else:
            model = YOLO(str(self.ckpt))
            model.add_callback("on_train_epoch_end", on_epoch_end)
            model.train(data=str(data), imgsz=c["imgsz"], epochs=2 if smoke else c["epochs"], patience=c["patience"],
                        batch=c["batch"], seed=c["seed"], deterministic=True, device=0 if device == "cuda" else device,
                        project=str(rd.parent), name=rd.name, exist_ok=True, amp=True, workers=8, plots=True,
                        val=True, cache=False, nms=NMS[self.name], **PINNED)
        elapsed = time.time() - t0
        tr = model.trainer
        res = pd.read_csv(rd / "results.csv")
        res.columns = [c_.strip() for c_ in res.columns]
        hist = []
        for r in res.to_dict("records"):
            h = {"epoch": int(r["epoch"]), "val_mAP50_95": float(r["metrics/mAP50-95(B)"]),
                 "val_mAP50": float(r["metrics/mAP50(B)"]), "lr": float(r.get("lr/pg0", float("nan")))}
            h["train_loss"] = float(sum(v for k, v in r.items() if k.startswith("train/")))
            h["val_loss"] = float(sum(v for k, v in r.items() if k.startswith("val/")))
            h.update({k: float(v) for k, v in r.items() if k.startswith(("train/", "val/", "lr/"))})
            hist.append(h)
        best_i = max(range(len(hist)), key=lambda i: (hist[i]["val_mAP50_95"], -i))  # strict-improvement rule
        summary = {
            "model": self.name, "fraction": fraction, "run_dir": str(rd), "history": hist,
            "epochs_run": len(hist), "best_epoch": hist[best_i]["epoch"],
            "best_val_mAP50_95_native": hist[best_i]["val_mAP50_95"],
            "stopped_early": len(hist) < (2 if smoke else c["epochs"]),
            "n_updates": rec["n_updates"], "physical_batch": c["batch"], "effective_batch": c["batch"],
            "grad_accumulation": 1, "train_time_s": float(res["time"].iloc[-1]) if "time" in res else elapsed,
            "peak_mem_mb": rec["peak_mem_mb"], "best_checkpoint": str(rd / "weights" / "best.pt"),
            "train_args": {k: (str(v) if not isinstance(v, (int, float, bool, str, type(None))) else v)
                           for k, v in vars(tr.args).items()},
            "native_val_metric": "Ultralytics DetMetrics fitness = mAP50-95 (w=[0,0,0,1]); val conf=0.001 iou=0.7, rect val batches",
        }
        return Path(finalize_summary(rd, summary)["run_dir"])

    # ------------------------------------------------------------------------------------------------ predict
    @torch.no_grad()
    def predict(self, rd: Path, ann_file: Path, img_folder: Path, out_json: Path, batch: int = 16) -> dict:
        from ultralytics import YOLO

        model = YOLO(str(Path(rd) / "weights" / "best.pt"))
        imgs = json.load(open(ann_file))["images"]
        preds, shapes = [], set()
        hook = model.model.register_forward_pre_hook(lambda m, a: shapes.add(tuple(a[0].shape[1:])))
        for i in range(0, len(imgs), batch):
            chunk = imgs[i:i + batch]
            results = model.predict([str(Path(img_folder) / im["file_name"]) for im in chunk], imgsz=512,
                                    augment=False, verbose=False, device=0, batch=batch, nms=NMS[self.name], **PRED)
            for im, r in zip(chunk, results):
                assert tuple(r.orig_shape) == (im["height"], im["width"]), (r.orig_shape, im)
                b = r.boxes
                for (x1, y1, x2, y2), c_, s in zip(b.xyxy.tolist(), b.cls.tolist(), b.conf.tolist()):
                    preds.append({"image_id": im["id"], "category_id": int(c_), "bbox": [x1, y1, x2 - x1, y2 - y1],
                                  "score": float(s)})
        hook.remove()
        meta = {**PRED, "nms_arg": NMS[self.name], "imgsz": 512, "network_input_shapes": sorted(shapes), "end2end": bool(getattr(model.predictor.model, "end2end", False)),
                "letterbox": "LetterBox(auto=False): long side 512, padded to 512x512",
                "postprocess": "official (NMS for YOLOv8; end-to-end top-k without NMS for YOLO26)"}
        write_json(out_json, {"predictions": preds, "meta": meta})
        return meta

    # ------------------------------------------------------------------------------------------------ bench
    @torch.no_grad()
    def bench(self, rd: Path, ann_file: Path, img_folder: Path, out_json: Path, warmup: int = 50) -> dict:
        import cv2
        from ultralytics import YOLO

        model = YOLO(str(Path(rd) / "weights" / "best.pt"))
        imgs = json.load(open(ann_file))["images"]
        arrs = [cv2.imread(str(Path(img_folder) / im["file_name"])) for im in imgs]  # disk excluded (BGR, as official)
        kw = dict(imgsz=512, verbose=False, device=0, nms=NMS[self.name], **PRED)
        for k in range(warmup):
            model.predict(arrs[k % len(arrs)], **kw)
        res = {"forward_ms": [], "e2e_ms": [], "pre_ms": [], "post_ms": []}
        torch.cuda.reset_peak_memory_stats()
        for a in arrs:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            r = model.predict(a, **kw)[0]
            torch.cuda.synchronize()
            res["e2e_ms"].append(1000 * (time.perf_counter() - t0))
            res["forward_ms"].append(r.speed["inference"])  # Ultralytics Profile (CUDA-synchronised)
            res["pre_ms"].append(r.speed["preprocess"])
            res["post_ms"].append(r.speed["postprocess"])
        res["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20
        res["params"] = sum(x.numel() for x in model.model.parameters())
        shapes = set()
        h = model.model.register_forward_pre_hook(lambda m, a: shapes.add(tuple(a[0].shape)))
        model.predict(arrs[0], **kw)
        h.remove()
        res["input_shape"] = sorted(shapes)
        write_json(out_json, res)
        return res
