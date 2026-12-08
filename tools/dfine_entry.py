"""D-FINE entry point, executed in a subprocess with the official repository first on sys.path
(the official package is also called ``src`` and would clash with this project's package).

Modes
  train    official DetSolver (tuning from the COCO checkpoint) + patience early stopping + best-checkpoint selection
  predict  official val transforms + model (EMA weights) + official DFINEPostProcessor -> COCO json (original coords)
  bench    latency / throughput (batch 1, FP32)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1] / "third_party" / "dfine"
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from src.core import YAMLConfig  # noqa: E402
from src.misc import dist_utils, stats  # noqa: E402
from src.solver import TASKS  # noqa: E402
from src.solver.det_engine import evaluate, train_one_epoch  # noqa: E402


def _cfg(config: str, **kw) -> YAMLConfig:
    cfg = YAMLConfig(config, **kw)
    if "HGNetv2" in cfg.yaml_cfg:  # official train.py does this when resuming/tuning
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    return cfg


# ----------------------------------------------------------------------------------------------------------- train
def train(a):
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dist_utils.setup_distributed(0, "builtin", seed=a.seed)
    resume = out / "resume.pth"
    kw = dict(seed=a.seed, use_amp=True, output_dir=str(out), device="cuda")
    if resume.exists():
        kw["resume"] = str(resume)
    else:
        kw["tuning"] = a.tune
    cfg = _cfg(a.config, **kw)
    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    solver.train()  # builds model (+ tuning state), optimizer, schedulers, loaders; loads resume state
    es_path = out / "es_state.json"
    es = json.load(open(es_path)) if es_path.exists() and resume.exists() else {
        "best_score": -1.0, "best_epoch": -1, "history": [], "n_updates": 0, "stopped_early": False,
        "top1": 0.0, "best_stat": {"epoch": -1}, "train_time_s": 0.0, "peak_mem_mb": 0.0}
    if es.get("finished"):
        print("already finished")
        return
    n_parameters, _ = stats(cfg)
    es["n_parameters"] = n_parameters
    stop_epoch = solver.train_dataloader.collate_fn.stop_epoch
    k = "coco_eval_bbox"
    top1, best_stat = es["top1"], es["best_stat"]
    for epoch in range(solver.last_epoch + 1, cfg.epochs):
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        solver.train_dataloader.set_epoch(epoch)
        if epoch == stop_epoch:  # official stage switch: reload best stage-1 state, restart EMA decay
            solver.load_resume_state(str(out / "best_stg1.pth"))
            if solver.ema:
                solver.ema.decay = solver.train_dataloader.collate_fn.ema_restart_decay
        train_stats = train_one_epoch(
            solver.model, solver.criterion, solver.train_dataloader, solver.optimizer, solver.device, epoch,
            epochs=cfg.epochs, max_norm=cfg.clip_max_norm, print_freq=cfg.print_freq, ema=solver.ema,
            scaler=solver.scaler, lr_warmup_scheduler=solver.lr_warmup_scheduler, writer=solver.writer,
            use_wandb=False, output_dir=None)
        lrs = [g["lr"] for g in solver.optimizer.param_groups]
        if solver.lr_warmup_scheduler is None or solver.lr_warmup_scheduler.finished():
            solver.lr_scheduler.step()
        solver.last_epoch += 1
        es["n_updates"] += len(solver.train_dataloader)
        train_time = time.time() - t0
        module = solver.ema.module if solver.ema else solver.model
        test_stats, _ = evaluate(module, solver.criterion, solver.postprocessor, solver.val_dataloader,
                                 solver.evaluator, solver.device, epoch, False, output_dir=None)
        ap = float(test_stats[k][0])
        # ---- official stage bookkeeping (verbatim logic of DetSolver.fit, single metric key)
        if k in best_stat:
            best_stat["epoch"] = epoch if ap > best_stat[k] else best_stat["epoch"]
            best_stat[k] = max(best_stat[k], ap)
        else:
            best_stat["epoch"] = epoch
            best_stat[k] = ap
        if best_stat[k] > top1:
            top1 = best_stat[k]
            dist_utils.save_on_master(solver.state_dict(),
                                      out / ("best_stg2.pth" if epoch >= stop_epoch else "best_stg1.pth"))
        if best_stat["epoch"] == epoch:
            if epoch >= stop_epoch:
                if ap > top1:
                    top1 = ap
                    dist_utils.save_on_master(solver.state_dict(), out / "best_stg2.pth")
            else:
                top1 = max(ap, top1)
                dist_utils.save_on_master(solver.state_dict(), out / "best_stg1.pth")
        elif epoch >= stop_epoch:
            best_stat = {"epoch": -1}
            if solver.ema:
                solver.ema.decay -= 0.0001
                solver.load_resume_state(str(out / "best_stg1.pth"))
        # ---- protocol: global best on val mAP@50:95 (strict improvement -> earliest epoch wins ties)
        improved = ap > es["best_score"]
        if improved:
            es["best_score"], es["best_epoch"] = ap, epoch
            torch.save({"model": module.state_dict(), "epoch": epoch, "val_mAP50_95": ap}, out / "best.pth")
        es["peak_mem_mb"] = max(es["peak_mem_mb"], torch.cuda.max_memory_allocated() / 2**20)
        es["train_time_s"] += time.time() - t0
        es["history"].append({
            "epoch": epoch + 1, "train_loss": float(train_stats["loss"]),
            **{f"train_{kk}": float(v) for kk, v in train_stats.items() if kk.startswith("loss_")},
            "lr": lrs[-1], "lr_groups": lrs, "val_mAP50_95": ap, "val_mAP50": float(test_stats[k][1]),
            "val_mAP75": float(test_stats[k][2]), "epoch_train_s": train_time, "epoch_total_s": time.time() - t0,
            "n_updates": es["n_updates"], "ema_decay": float(solver.ema.decay) if solver.ema else None,
            "improved": improved})
        es["top1"], es["best_stat"] = top1, best_stat
        torch.save(solver.state_dict(), resume)
        with open(es_path, "w") as f:
            json.dump(es, f, indent=1)
        print(f"[es] epoch {epoch + 1}: val AP50:95={ap:.4f} best={es['best_score']:.4f}@{es['best_epoch'] + 1}")
        if epoch - es["best_epoch"] >= a.patience:
            es["stopped_early"] = True
            break
    es["finished"] = True
    es["epochs_run"] = len(es["history"])
    with open(es_path, "w") as f:
        json.dump(es, f, indent=1)
    resume.unlink(missing_ok=True)
    for f in ["best_stg1.pth", "best_stg2.pth", "last.pth"]:
        (out / f).unlink(missing_ok=True)


# ----------------------------------------------------------------------------------------------------------- predict
def _model(a, ann_file=None, img_folder=None):
    upd = {}
    if ann_file:
        upd = {"val_dataloader": {"dataset": {"ann_file": ann_file, "img_folder": img_folder},
                                  "total_batch_size": a.batch, "num_workers": 4}}
    cfg = _cfg(a.config, **upd)
    ck = torch.load(a.checkpoint, map_location="cpu")
    model = cfg.model
    model.load_state_dict(ck["model"])
    return cfg, model.cuda().eval(), cfg.postprocessor.cuda().eval()


@torch.no_grad()
def predict(a):
    cfg, model, post = _model(a, a.ann_file, a.img_folder)
    loader = cfg.val_dataloader
    preds = []
    for samples, targets in loader:
        samples = samples.cuda()
        orig = torch.stack([t["orig_size"] for t in targets]).cuda()
        outputs = model(samples)
        results = post(outputs, orig)  # boxes in original image coords (xyxy)
        for t, r in zip(targets, results):
            iid = int(t["image_id"].item())
            for lab, box, sc in zip(r["labels"].tolist(), r["boxes"].tolist(), r["scores"].tolist()):
                if sc < a.conf:
                    continue
                x1, y1, x2, y2 = box
                preds.append({"image_id": iid, "category_id": int(lab), "bbox": [x1, y1, x2 - x1, y2 - y1],
                              "score": float(sc)})
    meta = {"input_shape": list(samples.shape), "num_top_queries": int(post.num_top_queries),
            "use_focal_loss": bool(post.use_focal_loss)}
    with open(a.out, "w") as f:
        json.dump({"predictions": preds, "meta": meta}, f)


# ----------------------------------------------------------------------------------------------------------- bench
@torch.no_grad()
def bench(a):
    a.batch = 1
    cfg, model, post = _model(a, a.ann_file, a.img_folder)
    ds = cfg.val_dataloader.dataset
    items = [ds.load_item(i) for i in range(len(ds))]  # decoded PIL images + targets; disk access excluded
    pil = [it[0] for it in items]
    sizes = [torch.tensor([[im.width, im.height]]).cuda() for im in pil]

    def prep(i):  # official val transforms (Resize 512x512 + ConvertPILImage scale=True), then to GPU
        x, _, _ = ds._transforms(pil[i], items[i][1], ds)
        return x[None].cuda()

    res = {"forward_ms": [], "e2e_ms": []}
    n = len(pil)
    for i in range(a.warmup):
        post(model(prep(i % n)), sizes[i % n])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for i in range(n):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        x = prep(i)
        torch.cuda.synchronize(); t1 = time.perf_counter()
        out = model(x)
        torch.cuda.synchronize(); t2 = time.perf_counter()
        post(out, sizes[i])
        torch.cuda.synchronize(); t3 = time.perf_counter()
        res["forward_ms"].append(1000 * (t2 - t1))
        res["e2e_ms"].append(1000 * (t3 - t0))
    res["input_shape"] = list(x.shape)
    res["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20
    res["params"] = sum(p.numel() for p in model.parameters())
    with open(a.out, "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "predict", "bench"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--output-dir")
    ap.add_argument("--tune")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--checkpoint")
    ap.add_argument("--ann-file")
    ap.add_argument("--img-folder")
    ap.add_argument("--out")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--conf", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=50)
    a = ap.parse_args()
    os.chdir(REPO)
    {"train": train, "predict": predict, "bench": bench}[a.mode](a)
