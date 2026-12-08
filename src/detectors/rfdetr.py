"""RF-DETR adapter (official `rfdetr` package: RFDETRSmall, train(), predict()).

Settings: resolution 512 (native for Small), batch_size 4 x grad_accum_steps 4 = effective 16 (the library's
historical default effective batch), multi_scale off (fixed 512 tensor; scale_jitter crop branch still ends at 512),
early stopping on val mAP@50:95 (max of regular and EMA, library default early_stopping_use_ema=False; patience 15,
min_delta 0 -> strict improvement), eval_max_dets 100 (COCO).
lr / lr_encoder / weight decay / EMA / scheduler / augmentation = library defaults.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import torch

from ..utils import load_config, p, write_json
from . import common_train_cfg, finalize_summary, finished, run_dir

PHYS_BATCH, ACCUM = 4, 4
THRESH = 0.001


def _train_kwargs(c, smoke):
    return dict(epochs=2 if smoke else c["epochs"], batch_size=PHYS_BATCH, grad_accum_steps=ACCUM,
                early_stopping=True, early_stopping_patience=c["patience"], early_stopping_min_delta=0.0,
                multi_scale=False, seed=c["seed"], num_workers=8, tensorboard=False, progress_bar=None,
                eval_max_dets=100, checkpoint_interval=1000)


class Adapter:
    name = "rfdetr_s"

    def train(self, fraction: float, device: str = "cuda", smoke: bool = False) -> Path:
        from rfdetr import RFDETRSmall

        rd = run_dir(self.name, fraction, smoke)
        if finished(rd):
            return rd
        cfg = load_config()
        c = common_train_cfg()
        tag = f"f{int(round(100 * fraction)):03d}"
        ds = p(cfg["paths"]["formats"], "rfdetr", tag)
        rd.mkdir(parents=True, exist_ok=True)
        kw = _train_kwargs(c, smoke)
        last = rd / "last.ckpt"
        if last.exists():
            kw["resume"] = str(last)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        model = RFDETRSmall(pretrain_weights=str(p(cfg["models"]["rfdetr_s"]["checkpoint"])), resolution=c["imgsz"])
        model.train(dataset_dir=str(ds), output_dir=str(rd), **kw)
        elapsed = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 2**20
        prev = json.load(open(rd / "adapter_records.json")) if (rd / "adapter_records.json").exists() else {}
        rec = {"train_time_s": prev.get("train_time_s", 0.0) + elapsed, "peak_mem_mb": max(prev.get("peak_mem_mb", 0), peak)}
        write_json(rd / "adapter_records.json", rec)
        hist = self._history(rd)
        best_i = max(range(len(hist)), key=lambda i: (hist[i]["val_mAP50_95"], -i))
        n_train = len(json.load(open(ds / "train" / "_annotations.coco.json"))["images"])
        steps_per_epoch = -(-(-(-n_train // PHYS_BATCH)) // ACCUM)
        summary = {
            "model": self.name, "fraction": fraction, "run_dir": str(rd), "history": hist,
            "epochs_run": len(hist), "best_epoch": hist[best_i]["epoch"],
            "best_val_mAP50_95_native": hist[best_i]["val_mAP50_95"],
            "stopped_early": len(hist) < kw["epochs"], "n_updates": hist[-1].get("step", steps_per_epoch * len(hist)),
            "n_updates_formula": steps_per_epoch * len(hist),
            "physical_batch": PHYS_BATCH, "effective_batch": PHYS_BATCH * ACCUM, "grad_accumulation": ACCUM,
            "train_time_s": rec["train_time_s"], "peak_mem_mb": rec["peak_mem_mb"],
            "best_checkpoint": str(rd / "checkpoint_best_total.pth"),
            "train_kwargs": kw, "best_total_source": self._best_source(rd / "checkpoint_best_total.pth"),
            "native_val_metric": "rfdetr COCOEvalCallback mAP@50:95 (EMA weights), eval_max_dets=100",
        }
        return Path(finalize_summary(rd, summary)["run_dir"])

    @staticmethod
    def _best_source(ck: Path):
        try:
            import torch
            return torch.load(ck, map_location="cpu", weights_only=False).get("best_total_source")
        except Exception as e:  # informative only
            return f"unknown ({e!r})"

    @staticmethod
    def _history(rd: Path) -> list[dict]:
        m = pd.read_csv(rd / "metrics.csv")
        hist = []
        for ep, g in m.groupby("epoch"):
            def last(col):
                s = g[col].dropna() if col in g else pd.Series(dtype=float)
                return float(s.iloc[-1]) if len(s) else float("nan")
            map_col = "val/mAP_50_95" if "val/mAP_50_95" in g else "val/ema_mAP_50_95"
            if g[map_col].dropna().empty:
                continue
            # checkpoint_best_total = best of the regular and the EMA tracks -> use the max of both per epoch
            reg, ema = last("val/mAP_50_95"), last("val/ema_mAP_50_95")
            both = [v for v in (reg, ema) if v == v]
            h = {"epoch": int(ep) + 1, "val_mAP50_95": max(both), "val_mAP50_95_regular": reg, "val_mAP50_95_ema": ema,
                 "val_mAP50": last(map_col.replace("50_95", "50")),
                 "train_loss": last("train/loss_epoch") if "train/loss_epoch" in g else last("train/loss"),
                 "step": int(g["step"].max())}  # the LR is not logged by rfdetr 1.12.1 (no LR monitor callback)
            for col in g.columns:
                if col.startswith(("train/", "val/", "lr")) and col not in h:
                    h[col] = last(col)
            hist.append(h)
        return hist

    def _load(self, rd: Path):
        from rfdetr import RFDETRSmall

        m = RFDETRSmall(pretrain_weights=str(Path(rd) / "checkpoint_best_total.pth"), resolution=512)
        assert next(m.model.model.parameters()).dtype == torch.float32  # FP32 native PyTorch inference
        return m

    @torch.no_grad()
    def predict(self, rd: Path, ann_file: Path, img_folder: Path, out_json: Path, batch: int = 16) -> dict:
        from PIL import Image

        model = self._load(rd)
        imgs = json.load(open(ann_file))["images"]
        preds = []
        shapes = set()
        net = model.model.model
        h = net.register_forward_pre_hook(lambda m, a: shapes.add(tuple(a[0].shape[1:]) if hasattr(a[0], "shape")
                                                                   else tuple(a[0].tensors.shape[1:])))
        for i in range(0, len(imgs), batch):
            chunk = imgs[i:i + batch]
            pil = [Image.open(Path(img_folder) / im["file_name"]).convert("RGB") for im in chunk]
            dets = model.predict(pil, threshold=THRESH)
            if not isinstance(dets, list):
                dets = [dets]
            for im, pi, d in zip(chunk, pil, dets):
                assert pi.size == (im["width"], im["height"])
                for (x1, y1, x2, y2), c_, s in zip(d.xyxy.tolist(), d.class_id.tolist(), d.confidence.tolist()):
                    preds.append({"image_id": im["id"], "category_id": int(c_), "bbox": [x1, y1, x2 - x1, y2 - y1],
                                  "score": float(s)})
        h.remove()
        meta = {"threshold": THRESH, "num_select": 300, "network_input_shapes": sorted(shapes),
                "postprocess": "official rfdetr PostProcess (sigmoid, top-300 over queries x classes, no NMS)",
                "resize": "square 512x512 (no letterbox), ImageNet mean/std normalisation (official)"}
        write_json(out_json, {"predictions": preds, "meta": meta})
        return meta

    @torch.no_grad()
    def bench(self, rd: Path, ann_file: Path, img_folder: Path, out_json: Path, warmup: int = 50) -> dict:
        from PIL import Image

        model = self._load(rd)
        imgs = json.load(open(ann_file))["images"]
        pil = [Image.open(Path(img_folder) / im["file_name"]).convert("RGB") for im in imgs]  # disk excluded
        for im in pil:
            im.load()
        net = model.model.model
        fw = []
        state = {}

        def pre(m, a):
            torch.cuda.synchronize()
            state["t"] = time.perf_counter()

        def post(m, a, o):
            torch.cuda.synchronize()
            fw.append(1000 * (time.perf_counter() - state["t"]))

        for k in range(warmup):
            model.predict(pil[k % len(pil)], threshold=THRESH)
        h1, h2 = net.register_forward_pre_hook(pre), net.register_forward_hook(post)
        fw.clear()
        torch.cuda.reset_peak_memory_stats()
        e2e = []
        for im in pil:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model.predict(im, threshold=THRESH)
            torch.cuda.synchronize()
            e2e.append(1000 * (time.perf_counter() - t0))
        h1.remove(); h2.remove()
        res = {"forward_ms": fw, "e2e_ms": e2e, "params": sum(x.numel() for x in net.parameters()),
               "peak_mem_mb": torch.cuda.max_memory_allocated() / 2**20}
        write_json(out_json, res)
        return res
