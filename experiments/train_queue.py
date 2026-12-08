"""Sequential training queue (resumable; finished runs are skipped, failures are recorded and the queue continues)."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detectors import MODELS, finished, get, run_dir  # noqa: E402
from src.utils import load_config, p, seed_everything  # noqa: E402


def run_queue(models: list[str], fractions: list[float], device: str = "cuda") -> list[dict]:
    log = p(load_config()["paths"]["results"], "train_log.jsonl")
    log.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for f in fractions:
        for m in models:
            rd = run_dir(m, f)
            if finished(rd):
                out.append({"model": m, "fraction": f, "status": "already_finished"})
                continue
            seed_everything(42)
            t0 = dt.datetime.now()
            rec = {"model": m, "fraction": f, "start": t0.isoformat(timespec="seconds")}
            try:
                get(m).train(f, device=device)
                rec["status"] = "finished"
            except Exception as e:  # record and continue; technical failures are documented, not hidden
                rec["status"] = "failed"
                rec["error"] = repr(e)
                rec["traceback"] = traceback.format_exc()
            rec["end"] = dt.datetime.now().isoformat(timespec="seconds")
            with open(log, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            out.append(rec)
            print(json.dumps({k: v for k, v in rec.items() if k != "traceback"}), flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--fractions", nargs="+", type=float, default=[1.0])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    run_queue(a.models, a.fractions, a.device)
