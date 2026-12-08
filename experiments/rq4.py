"""RQ4 - robustness to resolution loss, Gaussian blur and brightness reduction (test set only, RQ1 checkpoints).

Baseline = clean *reference* images (long side 512), not the RQ1 numbers."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import (F_ROOT, PRED_ROOT, R_ROOT, available_models, cached_predictions,  # noqa: E402
                                evaluate_and_save, label, pct, save_table)
from src.evaluation import load_gt  # noqa: E402
from src.metrics import absolute_drop, relative_drop  # noqa: E402
from src.perturbations import conditions  # noqa: E402
from src.plotting import MODEL_COLOR, MODEL_LS, MODEL_MARKER, save  # noqa: E402
from src.utils import load_config, p, write_json  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

R = R_ROOT / "rq4"
F = F_ROOT / "rq4"
ROOT4 = p(load_config()["paths"]["rq4_images"])
TYPES = {"resolution": "Resolution reduction", "gaussian_blur": "Gaussian blur", "brightness": "Brightness reduction"}
LEVELS = ["clean", "mild", "moderate", "severe"]
R.mkdir(parents=True, exist_ok=True)
F.mkdir(parents=True, exist_ok=True)


def run(models=None):
    models = available_models(1.0, models)
    gt_json = ROOT4 / "gt_reference.json"
    gt = load_gt(gt_json)
    conds = conditions()
    rows = []
    for m in models:
        for c in conds:
            preds = cached_predictions(m, 1.0, gt_json, ROOT4 / c["name"], PRED_ROOT / "rq4" / f"{m}_{c['name']}.json")
            res = evaluate_and_save(gt, preds, R / "metrics", f"{m}_{c['name']}")
            r = res["all"]
            rows.append({"model": m, "condition": c["name"], "type": c["type"], "level": c["level"],
                         "param": c["param"], "mAP50_95": r["mAP50_95"], "mAP50": r["mAP50"], "AR100": r["AR100"]})
    df = pd.DataFrame(rows)
    clean = df[df.condition == "clean"].set_index("model")["mAP50_95"]
    df["abs_drop_pp"] = [absolute_drop(clean[r.model], r.mAP50_95) for _, r in df.iterrows()]
    df["rel_drop_pct"] = [relative_drop(clean[r.model], r.mAP50_95) for _, r in df.iterrows()]
    df.to_csv(R / "rq4_raw.csv", index=False)
    write_json(R / "rq4_raw.json", df.to_dict("records"))
    tables(df, models, conds)
    figures(df, models)


def tables(df, models, conds):
    c = df
    names = [x["name"] for x in conds]
    nice = {x["name"]: ("Clean" if x["type"] == "clean" else f"{TYPES[x['type']].split()[0]} {x['level']} ({x['param']})")
            for x in conds}
    t = c.pivot(index="model", columns="condition", values="mAP50_95").reindex(index=models, columns=names).map(pct)
    t.columns = [nice[n] for n in names]
    t.insert(0, "Model", [label(m) for m in models])
    save_table(t, R / "table_map_all_conditions", "RQ4: test mAP@50:95 (%) under each condition.",
               "tab:rq4_map")
    rows = []
    for m in models:
        for x in conds:
            if x["type"] == "clean":
                continue
            r = c[(c.model == m) & (c.condition == x["name"])].iloc[0]
            cl = c[(c.model == m) & (c.condition == "clean")].iloc[0]
            rows.append({"Model": label(m), "Perturbation": TYPES[x["type"]], "Level": x["level"], "Param": x["param"],
                         "Clean mAP": pct(cl.mAP50_95), "Degraded mAP": pct(r.mAP50_95),
                         "Abs. drop (pp)": f"{r.abs_drop_pp:.1f}", "Rel. drop (%)": f"{r.rel_drop_pct:.1f}"})
    save_table(pd.DataFrame(rows), R / "table_drops", "RQ4: absolute (percentage points) and relative mAP@50:95 drops "
               "with respect to each model's clean reference baseline.", "tab:rq4_drops")
    # mean drop per perturbation type (across the three levels), descriptive
    agg = c[c.type != "clean"].groupby(["model", "type"])[["abs_drop_pp", "rel_drop_pct"]].mean().reset_index()
    agg["model"] = agg.model.map(label)
    agg["type"] = agg.type.map(TYPES)
    save_table(agg.round(2), R / "table_mean_drop_by_type", "RQ4: mean drop across the three intensities.",
               "tab:rq4_mean")


def figures(df, models):
    for ev in ["all"]:
        d = df
        fig, ax = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
        for k, (ty, nm) in enumerate(TYPES.items()):
            for m in models:
                s = d[d.model == m]
                v = [s[s.condition == "clean"].mAP50_95.iloc[0]] + [s[(s.type == ty) & (s.level == lv)].mAP50_95.iloc[0]
                                                                    for lv in LEVELS[1:]]
                ax[k].plot(range(4), 100 * np.array(v), color=MODEL_COLOR[m], ls=MODEL_LS[m], marker=MODEL_MARKER[m],
                           label=label(m))
            params = [s[(s.type == ty) & (s.level == lv)].param.iloc[0] for lv in LEVELS[1:]]
            unit = {"resolution": "scale", "gaussian_blur": "σ", "brightness": "α"}[ty]
            ax[k].set_xticks(range(4), ["Clean"] + [f"{lv.capitalize()}\n{unit}={pv:g}" for lv, pv in zip(LEVELS[1:], params)])
            ax[k].set_title(nm)
        ax[0].set_ylabel("mAP@50:95 (%)")
        ax[0].legend(loc="lower left")
        save(fig, F / "robustness_curves")


if __name__ == "__main__":
    run()
