"""Single entry point for the whole study. Each dataset is an independent benchmark: pass --dataset (default
insect12c); every stage reads and writes only that dataset's folders (data/<d>, checkpoints/runs/<d>, predictions/<d>,
results/<d>; figures are saved next to the tables of their stage).

    uv run python reproduce.py --dataset cotton --stage audit        # data audit, characterization, split, formats, RQ4 images, freeze
    uv run python reproduce.py --stage smoke-test   # 2-epoch runs on the 10% subset, validation-only checks
    uv run python reproduce.py --stage rq1          # train 4 detectors (100%), evaluate on test, efficiency
    uv run python reproduce.py --stage rq2          # recall by frozen size bins (reuses RQ1 matches)
    uv run python reproduce.py --stage rq3          # train 16 extra runs (10/25/50/75%), learning curves
    uv run python reproduce.py --stage rq4          # robustness on perturbed test images (RQ1 checkpoints)
    uv run python reproduce.py --stage report       # consolidated tables / summaries
    uv run python reproduce.py --stage overview     # cross-dataset tables and figures (results/overview)
    uv run python reproduce.py --stage all

Options: --dataset insect12c|cotton  --model <name ...>  --fraction <f ...>  --device cuda|cuda:N|cpu

Every stage is resumable: finished training runs are skipped (train_summary.json status == finished),
predictions are cached and re-used only when the checkpoint hash and the inputs match, and existing frozen
artifacts (split, bins, protocol freeze) are never overwritten.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def _dataset_from_argv() -> str:
    """The dataset must be known before any project module is imported (module-level vocabularies and paths)."""
    for k, a in enumerate(sys.argv):
        if a == "--dataset" and k + 1 < len(sys.argv):
            return sys.argv[k + 1]
        if a.startswith("--dataset="):
            return a.split("=", 1)[1]
    return os.environ.get("AGROPEST_DATASET", "insect12c")


os.environ["AGROPEST_DATASET"] = _dataset_from_argv()

from src.detectors import MODELS  # noqa: E402
from src.utils import DATASETS, load_config, p, read_json, seed_everything  # noqa: E402

STAGES = ["audit", "smoke-test", "rq1", "rq2", "rq3", "rq4", "report", "overview", "all"]


def stage_audit(a):
    from src import audit, characterization, formats, perturbations, protocol, splitting
    cfg = load_config()
    P = cfg["paths"]
    # the audit is deterministic (duplicate cache in data/<d>/cache); re-run when its reports are missing
    if not p(P["annotations"], "dataset_coco.json").exists() or not p(P["results"], "audit", "audit_summary.json").exists():
        audit.run_audit()
    if not p(P["splits"], "split_manifest.csv").exists():  # the split is frozen once created
        splitting.make_splits()
    characterization.run()
    formats.build_all()
    if not p(P["rq4_images"], "meta.json").exists():
        perturbations.build()
    elif not p(P["figures"], "rq4", "perturbation_examples.pdf").exists():
        perturbations.examples(p(P["rq4_images"]), read_json(p(P["rq4_images"], "gt_reference.json")))
    if not p(P["results"], "protocol_freeze.json").exists():
        protocol.freeze()


def stage_smoke(a):
    """Pipeline check only: 2 epochs on the 10% subset, predictions/metrics on the VALIDATION set. Never test."""
    from experiments.common import VAL_JSON, IMG_DIR, evaluate_and_save
    from src.detectors import get, run_dir
    from src.evaluation import load_gt
    gt = load_gt(VAL_JSON)
    for m in a.model:
        rd = run_dir(m, 0.10, smoke=True)
        get(m).train(0.10, device=a.device, smoke=True)
        out = p(load_config()["paths"]["results"], "smoke", f"{m}_val_pred.json")
        if not out.exists():
            get(m).predict(rd, VAL_JSON, IMG_DIR, out)
        res = evaluate_and_save(gt, read_json(out)["predictions"], p(load_config()["paths"]["results"], "smoke"), m)
        print(f"[smoke] {m}: val mAP@50:95={res['all']['mAP50_95']:.4f} (2 epochs, 10% subset; not a result)")


def stage_train(a, fractions):
    from experiments.train_queue import run_queue
    recs = run_queue(a.model, fractions, a.device)
    failed = [r for r in recs if r.get("status") == "failed"]
    if failed:
        print(f"[warn] {len(failed)} training run(s) failed; see results/train_log.jsonl")


def stage_rq1(a):
    from experiments import rq1
    stage_train(a, [1.0])
    rq1.run(a.model)
    rq1.efficiency(a.model)


def stage_rq2(a):
    from experiments import rq2
    rq2.run(a.model)


def stage_rq3(a):
    from experiments import rq3
    fr = a.fraction or [f for f in load_config()["train_fractions"] if f != 1.0]
    stage_train(a, [f for f in fr if f != 1.0])
    rq3.run(a.model)


def stage_rq4(a):
    from experiments import rq4
    rq4.run(a.model)


def stage_report(a):
    from experiments import report
    report.run()


def stage_overview(a):  # cross-dataset tables and figures (needs the audit stage of every dataset)
    from src import overview
    overview.run()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=STAGES, required=True)
    ap.add_argument("--dataset", choices=DATASETS, default=os.environ["AGROPEST_DATASET"])
    ap.add_argument("--model", nargs="+", choices=MODELS, default=MODELS)
    ap.add_argument("--fraction", nargs="+", type=float)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.device.startswith("cuda:"):
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", a.device.split(":")[1])
        a.device = "cuda"
    seed_everything(42)
    order = ["audit", "rq1", "rq2", "rq3", "rq4", "report"] if a.stage == "all" else [a.stage]
    fn = {"audit": stage_audit, "smoke-test": stage_smoke, "rq1": stage_rq1, "rq2": stage_rq2, "rq3": stage_rq3, "overview": stage_overview,
          "rq4": stage_rq4, "report": stage_report}
    for s in order:
        print(f"===== dataset {a.dataset} | stage {s} =====", flush=True)
        fn[s](a)


if __name__ == "__main__":
    main()
