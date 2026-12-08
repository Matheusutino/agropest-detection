"""Grouped multi-label stratified 70/10/20 split and nested stratified training subsets (seed 42).

Sampling unit = duplicate/capture group (connected component of exact/near-duplicate pairs, see audit.py);
singleton groups are single photographs. All boxes of an image stay with the image.

Stratification labels per group (binary, used by iterative stratification, Sechidis et al. 2011):
  * class present (one label per category)
  * class count levels: >=2 and >=4 objects of the class in the group (approximate object-count stratification)

The split is computed independently for each dataset. Original splits shipped with a dataset (cotton) are not used.
"""
from __future__ import annotations

import collections
import json
import math

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

from .categories import CLASSES
from .utils import SEED, load_config, p, read_json, write_json

N_CLS = len(CLASSES)


def _group_table(coco: dict, group_of: dict[int, int]) -> pd.DataFrame:
    cnt = collections.defaultdict(lambda: np.zeros(N_CLS, int))
    for a in coco["annotations"]:
        cnt[a["image_id"]][a["category_id"]] += 1
    rows = collections.defaultdict(lambda: {"image_ids": [], "counts": np.zeros(N_CLS, int)})
    for im in coco["images"]:
        g = group_of[im["id"]]
        r = rows[g]
        r["image_ids"].append(im["id"])
        r["counts"] = r["counts"] + cnt[im["id"]]
    out = []
    for g, r in sorted(rows.items()):
        out.append({"group_id": g, "image_ids": sorted(r["image_ids"]), "n_images": len(r["image_ids"]),
                    "counts": r["counts"]})
    return pd.DataFrame(out)


def _labels(gt: pd.DataFrame) -> np.ndarray:
    C = np.stack(gt["counts"].values)
    Y = np.concatenate([C >= 1, C >= 2, C >= 4], axis=1).astype(int)
    keep = Y.sum(0) > 0
    return Y[:, keep]


def _strat_select(gt: pd.DataFrame, frac: float, seed: int) -> np.ndarray:
    """Boolean mask selecting ~frac of the groups (iterative stratification)."""
    if frac <= 0:
        return np.zeros(len(gt), bool)
    if frac >= 1:
        return np.ones(len(gt), bool)
    Y = _labels(gt)
    sss = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
    _, sel = next(sss.split(np.zeros(len(gt)), Y))
    m = np.zeros(len(gt), bool)
    m[sel] = True
    return m


def _adjust_to_n(gt: pd.DataFrame, mask: np.ndarray, n_target: int, rng: np.random.Generator,
                 protect: np.ndarray | None = None) -> np.ndarray:
    """Move whole groups in/out (seeded random order) to approach n_target images."""
    mask = mask.copy()
    protect = np.zeros(len(gt), bool) if protect is None else protect
    sizes = gt["n_images"].values
    order = rng.permutation(len(gt))
    for _ in range(10000):
        n = int(sizes[mask].sum())
        if n == n_target:
            break
        if n > n_target:  # remove a group
            cand = [i for i in order if mask[i] and not protect[i] and sizes[i] <= n - n_target]
        else:  # add a group
            cand = [i for i in order if not mask[i] and sizes[i] <= n_target - n]
        if not cand:
            break
        mask[cand[0]] = not mask[cand[0]]
    return mask


def _ensure_classes(gt: pd.DataFrame, masks: dict[str, np.ndarray], rng) -> list[str]:
    """Make sure every class appears in every partition when feasible, by swapping a smallest group in."""
    log = []
    C = np.stack(gt["counts"].values)
    for c in range(N_CLS):
        for name in masks:
            if C[masks[name], c].sum() > 0:
                continue
            # donor partition with most groups containing c
            donors = sorted((n for n in masks if n != name), key=lambda n: -((C[masks[n], c] > 0).sum()))
            for d in donors:
                idx = [i for i in np.where(masks[d] & (C[:, c] > 0))[0]]
                if len(idx) >= 2:
                    i = min(idx, key=lambda i: (gt["n_images"].values[i], C[i].sum(), i))
                    masks[d][i] = False
                    masks[name][i] = True
                    log.append(f"moved group {gt['group_id'].values[i]} ({CLASSES[c]}) {d}->{name}")
                    break
            else:
                log.append(f"class {CLASSES[c]} cannot be represented in {name}")
    return log


def make_splits() -> dict:
    cfg = load_config()
    seed = cfg["seed"]
    rng = np.random.default_rng(seed)
    coco = read_json(p(cfg["paths"]["annotations"], "dataset_coco.json"))
    man = pd.read_csv(p(cfg["paths"]["annotations"], "images_manifest.csv"))
    group_of = dict(zip(man["id"], man["group_id"]))
    gt = _group_table(coco, group_of)
    n_img = int(gt["n_images"].sum())
    n_test, n_val = round(cfg["split"]["test"] * n_img), round(cfg["split"]["val"] * n_img)
    n_train = n_img - n_test - n_val

    # 1) test (20%) vs rest; 2) val (10% of total) from rest
    test = _strat_select(gt, cfg["split"]["test"], seed)
    test = _adjust_to_n(gt, test, n_test, rng)
    rest_idx = np.where(~test)[0]
    rest = gt.iloc[rest_idx].reset_index(drop=True)
    vm = _strat_select(rest, n_val / rest["n_images"].sum(), seed)
    val = np.zeros(len(gt), bool)
    val[rest_idx[vm]] = True
    # adjust val size using only non-test groups
    sub = ~test
    val_sub = _adjust_to_n(gt[sub].reset_index(drop=True), val[sub], n_val, rng)
    val = np.zeros(len(gt), bool)
    val[np.where(sub)[0][val_sub]] = True
    train = ~(test | val)
    masks = {"train": train, "val": val, "test": test}
    log = _ensure_classes(gt, masks, rng)
    assert not (masks["train"] & masks["val"]).any() and not (masks["train"] & masks["test"]).any()
    assert not (masks["val"] & masks["test"]).any() and (masks["train"] | masks["val"] | masks["test"]).all()

    split_of = {}
    for name, m in masks.items():
        for ids in gt["image_ids"].values[m]:
            for i in ids:
                split_of[i] = name
    out_dir = p(cfg["paths"]["splits"])
    out_dir.mkdir(parents=True, exist_ok=True)
    man["split"] = man["id"].map(split_of)
    man[["id", "global_image_id", "original_image_id", "original_split", "group_id", "split"]].to_csv(
        out_dir / "split_manifest.csv", index=False)

    # ----- nested training subsets
    tr = gt[masks["train"]].reset_index(drop=True)
    subsets, sub_log = nested_subsets(tr, cfg["train_fractions"], seed)
    rows = []
    for gidx, g in enumerate(tr.itertuples()):
        for i in g.image_ids:
            rows.append({"id": i, **{f"in_f{int(round(100 * f)):03d}": bool(subsets[f][gidx]) for f in cfg["train_fractions"]}})
    sdf = pd.DataFrame(rows).merge(man[["id", "global_image_id", "group_id"]], on="id")
    sdf.sort_values("id").to_csv(out_dir / "train_subsets_manifest.csv", index=False)
    info = {"seed": seed, "n_images": n_img, "targets": {"train": n_train, "val": n_val, "test": n_test},
            "class_coverage_log": log, "subset_log": sub_log}
    write_json(out_dir / "split_info.json", info)
    return info


def nested_subsets(tr: pd.DataFrame, fractions: list[float], seed: int):
    """Train10 ⊂ Train25 ⊂ ... ⊂ Train100. Coverage seeding (rarest class first), then stratified increments."""
    rng = np.random.default_rng(seed)
    n_tr = int(tr["n_images"].sum())
    C = np.stack(tr["counts"].values)
    sel = np.zeros(len(tr), bool)
    log = []
    # coverage seed: for each class (rarest first) add one group containing it if not covered yet
    totals = C.sum(0)
    for c in np.argsort(totals, kind="stable"):
        if C[sel, c].sum() > 0:
            continue
        cand = np.where(C[:, c] > 0)[0]
        if len(cand) == 0:
            log.append(f"class {CLASSES[c]} absent from training set")
            continue
        # prefer single-image groups dominated by the class, random tie-break (seeded)
        rnd = rng.random(len(cand))
        best = min(range(len(cand)), key=lambda k: (tr["n_images"].values[cand[k]], -C[cand[k], c] / C[cand[k]].sum(), rnd[k]))
        sel[cand[best]] = True
        log.append(f"coverage seed: group {tr['group_id'].values[cand[best]]} for {CLASSES[c]}")
    subsets = {}
    prev = sel.copy()
    for f in sorted(fractions):
        target = math.floor(f * n_tr + 0.5)
        if f >= 1:
            subsets[f] = np.ones(len(tr), bool)
            continue
        cur = int(tr["n_images"].values[prev].sum())
        need = target - cur
        pool = np.where(~prev)[0]
        if need > 0:
            sub = tr.iloc[pool].reset_index(drop=True)
            m = _strat_select(sub, need / sub["n_images"].sum(), seed)
            new = prev.copy()
            new[pool[m]] = True
        else:
            new = prev.copy()
        new = _adjust_to_n(tr, new, target, rng, protect=prev)
        assert (new | ~prev).all(), "nesting violated"
        subsets[f] = new
        prev = new
        got = int(tr["n_images"].values[new].sum())
        if got != target:
            log.append(f"fraction {f}: target {target} images, obtained {got} (group constraints)")
    return subsets, log


if __name__ == "__main__":
    print(json.dumps(make_splits(), indent=1))
