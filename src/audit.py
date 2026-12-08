"""Stage 1: dataset audit and normalized image view of the active dataset.

Outputs (results/<dataset>/audit/, data/<dataset>/annotations/, data/<dataset>/images/):
  - image/annotation manifests with original + global ids, original class, category, sizes, boxes
  - issues.csv (label-file problems, txt/xml mismatches, invalid boxes, EXIF orientation, ...)
  - exact / near-duplicate pairs and duplicate groups (used to group the split)
  - class-mapping table, visual check montages, audit_report.md
"""
from __future__ import annotations

import collections
import hashlib
import os
import pickle
import random
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

from .datasets import load_all
from .categories import CLASSES, SHORT, mapping_table
from .utils import DATASET, ROOT, load_config, p, write_json

ORB_MIN_INLIERS = 10        # chosen by visual inspection of verified pairs (results/audit/near_dup_*.jpg)
PHASH_CAND = 16             # candidate generation thresholds (Hamming distance on 64-bit hashes)
DHASH_CAND = 12
# Numbered captures: also ORB-verify every pair whose file numbers differ by <= window. INSECT12C: consecutive field
# shots. Wheat: repeated shots of the same insect/plant appear ~56-63 and ~83-85 numbers apart (found by a diagnostic
# ORB pass over all pairs within 100 numbers, before any training; see results/wheat/audit/audit_report.md).
SEQ_WINDOW = {"insect12c": 5, "wheat": 100}
BOX_TOL = 1.0               # px tolerance for out-of-bounds boxes


# ----------------------------------------------------------------------------------------- hashing / duplicates
def _open_display(path: str) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(ROOT / path)).convert("RGB")


def _hash_one(path: str):
    with open(ROOT / path, "rb") as f:
        b = f.read()
    im = _open_display(path)
    return (hashlib.md5(b).hexdigest(), hashlib.md5(np.asarray(im).tobytes()).hexdigest(),
            str(imagehash.phash(im)), str(imagehash.dhash(im)))


def _hamming_matrix(hexes: list[str]) -> np.ndarray:
    v = np.array([int(h, 16) for h in hexes], dtype=np.uint64)
    x = v[:, None] ^ v[None, :]
    d = np.zeros(x.shape, np.uint8)
    for k in range(64):
        d += ((x >> np.uint64(k)) & np.uint64(1)).astype(np.uint8)
    return d


def _gray512(path: str) -> np.ndarray:
    im = _open_display(path).convert("L")
    im.thumbnail((512, 512))
    return np.asarray(im)


def _single_thread():
    cv2.setNumThreads(1)  # one OpenCV thread per worker process (avoids CPU oversubscription)


def _orb_verify(args):
    a, b, pa, pb = args
    orb = cv2.ORB_create(1500)
    cv2.setRNGSeed(0)
    ka, da = orb.detectAndCompute(_gray512(pa), None)
    kb, db = orb.detectAndCompute(_gray512(pb), None)
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return a, b, 0, 0
    m = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [q[0] for q in m if len(q) == 2 and q[0].distance < 0.75 * q[1].distance]
    if len(good) < 8:
        return a, b, len(good), 0
    src = np.float32([ka[g.queryIdx].pt for g in good])
    dst = np.float32([kb[g.trainIdx].pt for g in good])
    _, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    return a, b, len(good), int(mask.sum()) if mask is not None else 0


def _num(s: str) -> int | None:
    m = re.findall(r"\d+", s)
    return int(m[-1]) if m else None


def find_duplicates(images: list[dict], cache_dir: Path) -> tuple[pd.DataFrame, list[list[int]]]:
    cache = cache_dir / "dup_cache.pkl"
    files = [im["file_name"] for im in images]
    if cache.exists():
        hashes, cand, verified = pickle.load(open(cache, "rb"))
        assert len(hashes) == len(files)
    else:
        with ProcessPoolExecutor(min(16, os.cpu_count() or 4)) as ex:
            hashes = list(ex.map(_hash_one, files, chunksize=32))
        dp = _hamming_matrix([h[2] for h in hashes])
        dd = _hamming_matrix([h[3] for h in hashes])
        n = len(images)
        cand = set()
        iu = np.triu_indices(n, 1)
        sel = (dp[iu] <= PHASH_CAND) | (dd[iu] <= DHASH_CAND)
        cand |= set(zip(iu[0][sel].tolist(), iu[1][sel].tolist()))
        # capture-sequence candidates (consecutive file numbering = consecutive field shots)
        if DATASET in SEQ_WINDOW:
            i12 = [(k, _num(im["original_image_id"])) for k, im in enumerate(images)]
            num2k = {nmb: k for k, nmb in i12}
            for k, nmb in i12:
                for dlt in range(1, SEQ_WINDOW[DATASET] + 1):
                    if nmb + dlt in num2k:
                        cand.add(tuple(sorted((k, num2k[nmb + dlt]))))
        cand = sorted(cand)
        with ProcessPoolExecutor(min(12, os.cpu_count() or 4), initializer=_single_thread) as ex:
            verified = list(ex.map(_orb_verify, [(a, b, files[a], files[b]) for a, b in cand], chunksize=64))
        hashes = list(hashes)
        pickle.dump((hashes, cand, verified), open(cache, "wb"))

    dp = _hamming_matrix([h[2] for h in hashes])
    dd = _hamming_matrix([h[3] for h in hashes])
    rows = []
    for a, b, good, inl in verified:
        exact_bytes = hashes[a][0] == hashes[b][0]
        exact_pixels = hashes[a][1] == hashes[b][1]
        rows.append({
            "image_id_a": images[a]["id"], "image_id_b": images[b]["id"],
            "global_image_id_a": images[a]["global_image_id"], "global_image_id_b": images[b]["global_image_id"],
            "phash_dist": int(dp[a, b]), "dhash_dist": int(dd[a, b]),
            "orb_good_matches": good, "orb_inliers": inl,
            "exact_bytes": exact_bytes, "exact_pixels": exact_pixels,
            "grouped": bool(exact_pixels or inl >= ORB_MIN_INLIERS),
        })
    # exact duplicates not among candidates cannot exist (phash distance 0), but be safe:
    by_pix = collections.defaultdict(list)
    for k, h in enumerate(hashes):
        by_pix[h[1]].append(k)
    known = {(r["image_id_a"], r["image_id_b"]) for r in rows}
    for ks in by_pix.values():
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                a, b = ks[i], ks[j]
                if (images[a]["id"], images[b]["id"]) not in known:
                    rows.append({"image_id_a": images[a]["id"], "image_id_b": images[b]["id"],
                                 "global_image_id_a": images[a]["global_image_id"],
                                 "global_image_id_b": images[b]["global_image_id"],
                                 "phash_dist": 0, "dhash_dist": 0, "orb_good_matches": -1, "orb_inliers": -1,
                                 "exact_bytes": hashes[a][0] == hashes[b][0], "exact_pixels": True, "grouped": True})
    pairs = pd.DataFrame(rows)
    # union-find over grouped pairs
    parent = {im["id"]: im["id"] for im in images}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in pairs[pairs.grouped].itertuples():
        ra, rb = find(r.image_id_a), find(r.image_id_b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    comp = collections.defaultdict(list)
    for im in images:
        comp[find(im["id"])].append(im["id"])
    groups = sorted(comp.values(), key=lambda g: g[0])
    for k, im in enumerate(images):
        im["md5_bytes"], im["md5_pixels"], im["phash"], im["dhash"] = hashes[k]
    return pairs, groups


# ----------------------------------------------------------------------------------------- box validity
def check_boxes(images: list[dict], anns: list[dict]) -> list[dict]:
    """Flag invalid boxes; produce a clipped COCO box. Boxes that are degenerate after clipping are excluded."""
    by_id = {im["id"]: im for im in images}
    issues = []
    for a in anns:
        im = by_id[a["image_id"]]
        W, H = im["width"], im["height"]
        x, y, w, h = a["bbox"]
        flags = []
        if a["bbox_original_format"] == "yolo_cxcywh_normalized":
            cx, cy, nw, nh = a["bbox_original"]
            if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < nw <= 1 and 0 < nh <= 1):
                flags.append("normalized_out_of_range")
        if w <= 0 or h <= 0:
            flags.append("non_positive_size")
        if x < -BOX_TOL or y < -BOX_TOL or x + w > W + BOX_TOL or y + h > H + BOX_TOL:
            flags.append("out_of_bounds")
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(float(W), x + w), min(float(H), y + h)
        cw, ch = x2 - x1, y2 - y1
        if cw < 1 or ch < 1:
            flags.append("degenerate_after_clip")
        a["bbox"] = [x1, y1, max(cw, 0.0), max(ch, 0.0)]
        a["area"] = a["bbox"][2] * a["bbox"][3]
        a["relative_area"] = a["area"] / (W * H)
        a["valid"] = "degenerate_after_clip" not in flags and "non_positive_size" not in flags
        a["box_flags"] = ";".join(flags)
        for f in flags:
            issues.append({"original_image_id": a["original_image_id"],
                           "issue": f"box_{f}", "detail": f"ann={a['original_annotation_id']} bbox={a['bbox_original']}"})
    # duplicated boxes inside the same image (same class, IoU > 0.95)
    per_img = collections.defaultdict(list)
    for a in anns:
        if a["valid"]:
            per_img[a["image_id"]].append(a)
    for lst in per_img.values():
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                if lst[i]["category_id"] == lst[j]["category_id"] and _iou(lst[i]["bbox"], lst[j]["bbox"]) > 0.95:
                    issues.append({"original_image_id": lst[i]["original_image_id"],
                                   "issue": "box_duplicate_in_image",
                                   "detail": f"{lst[i]['original_annotation_id']} ~ {lst[j]['original_annotation_id']}"})
    return issues


def _iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0, min(ax2, bx2) - max(a[0], b[0])), max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-12)


# ----------------------------------------------------------------------------------------- visual checks
def _draw(im: Image.Image, boxes, color=(255, 0, 0), labels=None):
    d = ImageDraw.Draw(im)
    lw = max(2, im.width // 200)
    for k, b in enumerate(boxes):
        d.rectangle([b[0], b[1], b[0] + b[2], b[1] + b[3]], outline=color, width=lw)
        if labels:
            d.text((b[0] + 2, b[1] + 2), labels[k], fill=color)
    return im


def montage(tiles: list[Image.Image], cols: int, tile: int, out: Path, captions: list[str] | None = None):
    rows = (len(tiles) + cols - 1) // cols
    can = Image.new("RGB", (cols * tile, rows * (tile + 14)), "white")
    d = ImageDraw.Draw(can)
    for k, t in enumerate(tiles):
        t = t.copy()
        t.thumbnail((tile, tile))
        x, y = (k % cols) * tile, (k // cols) * (tile + 14)
        can.paste(t, (x, y + 14))
        if captions:
            d.text((x + 2, y + 1), captions[k][:40], fill=(0, 0, 0))
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".pdf":
        can.save(out, resolution=200)
    else:
        can.save(out, quality=90)


def visual_checks(images, anns, pairs, out_dir: Path, seed: int):
    rng = random.Random(seed)
    by_id = {im["id"]: im for im in images}
    anns_by_img = collections.defaultdict(list)
    for a in anns:
        anns_by_img[a["image_id"]].append(a)
    # (1) class check: random crops per category (labels vs. visual appearance)
    tiles, caps = [], []
    for c in range(len(CLASSES)):
        lst = [a for a in anns if a["category_id"] == c and a.get("valid", True)]
        for a in rng.sample(lst, min(6, len(lst))):
            im = _open_display(by_id[a["image_id"]]["file_name"])
            x, y, w, h = a["bbox"]
            m = 0.15 * max(w, h)
            tiles.append(im.crop((max(0, x - m), max(0, y - m), x + w + m, y + h + m)))
            caps.append(f"{SHORT[CLASSES[c]]} | {a['original_class']}")
    montage(tiles, 6, 160, out_dir / "class_crops.jpg", caps)
    # (2) full-image samples with GT (annotation completeness inspection)
    tiles, caps = [], []
    for iid in rng.sample([im["id"] for im in images], 24):
        im = _open_display(by_id[iid]["file_name"])
        al = anns_by_img[iid]
        _draw(im, [a["bbox"] for a in al], labels=[SHORT[CLASSES[a["category_id"]]] for a in al])
        tiles.append(im)
        caps.append(by_id[iid]["global_image_id"])
    montage(tiles, 6, 260, out_dir / "gt_samples.jpg", caps)
    # (3) near-duplicate pairs near/below the grouping threshold
    for name, sel in [("grouped", pairs[pairs.grouped]), ("rejected_close", pairs[(~pairs.grouped) & (pairs.orb_inliers >= 6)])]:
        sel = sel.sample(min(16, len(sel)), random_state=seed) if len(sel) else sel
        tiles, caps = [], []
        for r in sel.itertuples():
            for iid in (r.image_id_a, r.image_id_b):
                tiles.append(_open_display(by_id[iid]["file_name"]))
                caps.append(f"inl={r.orb_inliers} {by_id[iid]['global_image_id'][-14:]}")
        if tiles:
            montage(tiles, 4, 200, out_dir / f"near_dup_{name}.jpg", caps)


# ----------------------------------------------------------------------------------------- normalized image view + COCO
def needs_normalized_copy(im: dict) -> str | None:
    """Reason to store a normalized copy instead of a symlink, so that every detector reads identical pixels
    regardless of how its loader treats EXIF orientation, alpha channels or less common formats."""
    if (im.get("exif_orientation") or 1) != 1:
        return "EXIF orientation applied"
    if im.get("mode") != "RGB":
        return f"mode {im.get('mode')} converted to RGB"
    if im.get("format") not in ("JPEG", "PNG"):
        return f"format {im.get('format')} converted"
    return None


def build_image_view(images: list[dict], img_dir: Path) -> None:
    """data/<dataset>/images/<global_image_id>.<ext>: symlink to the original file, or a lossless RGB PNG written
    once with the EXIF orientation applied when the original is rotated, not RGB, or not JPEG/PNG (labels refer to
    the displayed orientation)."""
    img_dir.mkdir(parents=True, exist_ok=True)
    for im in images:
        why = needs_normalized_copy(im)
        if why:
            dst = img_dir / f"{im['global_image_id']}.png"
            if not dst.exists():
                _open_display(im["file_name"]).save(dst, format="PNG")
            im["image_note"] = f"{why}; lossless RGB PNG copy"
        else:
            ext = Path(im["file_name"]).suffix.lower()
            dst = img_dir / f"{im['global_image_id']}{ext}"
            if not dst.is_symlink() and not dst.exists():
                os.symlink(os.path.relpath(ROOT / im["file_name"], img_dir), dst)
            im["image_note"] = "symlink to original"
        im["image_file"] = str(dst.relative_to(ROOT))


def to_coco(images: list[dict], anns: list[dict], image_ids: set[int] | None = None, category_ids=None) -> dict:
    cats = [{"id": i, "name": c, "supercategory": "organism"} for i, c in enumerate(CLASSES)
            if category_ids is None or i in category_ids]
    keep_img = [im for im in images if image_ids is None or im["id"] in image_ids]
    kid = {im["id"] for im in keep_img}
    out_imgs = [{"id": im["id"], "file_name": Path(im["image_file"]).name, "width": im["width"], "height": im["height"],
                 "original_image_id": im["original_image_id"], "global_image_id": im["global_image_id"],
                 **({"original_split": im["original_split"]} if "original_split" in im else {})} for im in keep_img]
    out_anns = []
    for a in anns:
        if a["image_id"] in kid and a["valid"] and (category_ids is None or a["category_id"] in category_ids):
            out_anns.append({"id": a["id"], "image_id": a["image_id"], "category_id": a["category_id"],
                             "bbox": [round(v, 3) for v in a["bbox"]], "area": round(a["area"], 3), "iscrowd": 0,
                             "original_annotation_id": a["original_annotation_id"],
                             "original_class": a["original_class"]})
    return {"info": {"description": f"{load_config()['dataset_info']['title']} benchmark (dataset={DATASET})"}, "images": out_imgs,
            "annotations": out_anns, "categories": cats}


# ----------------------------------------------------------------------------------------- main
def run_audit() -> None:
    cfg = load_config()
    out = p(cfg["paths"]["results"], "audit")
    out.mkdir(parents=True, exist_ok=True)
    cache = p(cfg["paths"]["cache"])
    cache.mkdir(parents=True, exist_ok=True)

    images, anns, issues = load_all(cfg)
    for im in images:
        if not im["readable"]:
            issues.append({"original_image_id": im["original_image_id"],
                           "issue": "corrupted_image", "detail": im["error"]})
        if (im.get("exif_orientation") or 1) != 1:
            issues.append({"original_image_id": im["original_image_id"],
                           "issue": "exif_orientation_not_1",
                           "detail": f"orientation={im['exif_orientation']}; labels match displayed orientation"})
    issues += check_boxes(images, anns)
    n_by_img = collections.Counter(a["image_id"] for a in anns if a["valid"])
    for im in images:
        im["n_objects"] = n_by_img.get(im["id"], 0)
        if im["n_objects"] == 0:  # kept as a negative image (evaluated: false positives count)
            issues.append({"original_image_id": im["original_image_id"],
                           "issue": "image_without_valid_annotations",
                           "detail": f"label_file={'present' if im['label_file'] else 'missing'}"})

    pairs, groups = find_duplicates(images, cache)
    gid = {}
    for k, g in enumerate(groups):
        for iid in g:
            gid[iid] = k
    for im in images:
        im["group_id"] = gid[im["id"]]
    # label consistency across exact-pixel duplicates
    by_id = {im["id"]: im for im in images}
    anns_by_img = collections.defaultdict(list)
    for a in anns:
        if a["valid"]:
            anns_by_img[a["image_id"]].append(a)
    for r in pairs[pairs.exact_pixels].itertuples():
        la = sorted(a["category_id"] for a in anns_by_img[r.image_id_a])
        lb = sorted(a["category_id"] for a in anns_by_img[r.image_id_b])
        if la != lb:
            issues.append({"original_image_id": by_id[r.image_id_a]["original_image_id"],
                           "issue": "exact_duplicate_label_conflict",
                           "detail": f"{r.global_image_id_a}:{la} vs {r.global_image_id_b}:{lb}"})

    build_image_view(images, p(cfg["paths"]["images"]))
    visual_checks(images, anns, pairs, out, cfg["seed"])

    # ---- persist
    ann_dir = p(cfg["paths"]["annotations"])
    ann_dir.mkdir(parents=True, exist_ok=True)
    img_cols = ["id", "global_image_id", "original_image_id", "original_split", "file_name", "image_file",
                "label_file", "annotation_format", "format", "mode", "stored_width", "stored_height", "width", "height",
                "exif_orientation", "readable", "n_objects", "group_id", "md5_bytes", "md5_pixels", "phash", "dhash",
                "image_note"]
    pd.DataFrame(images).reindex(columns=img_cols).to_csv(ann_dir / "images_manifest.csv", index=False)
    da = pd.DataFrame(anns)
    da["original_bbox"] = da["bbox_original"].map(lambda b: " ".join(f"{v:.6g}" for v in b))
    da["category"] = da["category_id"].map(lambda c: CLASSES[c])
    da["global_image_id"] = da["image_id"].map(lambda i: by_id[i]["global_image_id"])
    da["bbox_xywh"] = da["bbox"].map(lambda b: " ".join(f"{v:.3f}" for v in b))
    da[["id", "image_id", "global_image_id", "original_annotation_id", "original_image_id",
        "original_class", "original_class_name", "category_id", "category", "bbox_original_format",
        "original_bbox", "bbox_xywh", "area", "relative_area", "valid", "box_flags"]].to_csv(
        ann_dir / "annotations_manifest.csv", index=False)
    write_json(ann_dir / "dataset_coco.json", to_coco(images, anns))
    pd.DataFrame(mapping_table()).to_csv(ann_dir / "class_mapping.csv", index=False)
    pd.DataFrame(mapping_table()).to_csv(out / "class_mapping.csv", index=False)
    pd.DataFrame(issues).to_csv(out / "issues.csv", index=False)
    pairs.sort_values(["grouped", "orb_inliers"], ascending=False).to_csv(out / "near_duplicate_pairs.csv", index=False)
    grp = [{"group_id": k, "size": len(g), "image_ids": " ".join(map(str, g)),
            "global_image_ids": " ".join(by_id[i]["global_image_id"] for i in g),
            "original_splits": " ".join(str(by_id[i].get("original_split", "")) for i in g)}
           for k, g in enumerate(groups) if len(g) > 1]
    pd.DataFrame(grp).to_csv(out / "duplicate_groups.csv", index=False)

    summary = summarize(images, anns, issues, pairs, groups)
    write_json(out / "audit_summary.json", summary)
    print(pd.Series({k: v for k, v in summary.items() if not isinstance(v, (dict, list))}).to_string())


def summarize(images, anns, issues, pairs, groups) -> dict:
    di, da, dx = pd.DataFrame(images), pd.DataFrame(anns), pd.DataFrame(issues)
    s = {
        "n_images": len(di), "n_annotations_raw": len(da), "n_annotations_valid": int(da.valid.sum()),
        "n_classes": int(da[da.valid].category_id.nunique()),
        "n_corrupted_images": int((~di.readable).sum()),
        "n_images_without_annotations": int((di.n_objects == 0).sum()),
        "n_exif_rotated": int((di.exif_orientation.fillna(1) != 1).sum()),
        "n_exact_duplicate_pairs": int(pairs.exact_pixels.sum()),
        "n_near_duplicate_pairs_grouped": int((pairs.grouped & ~pairs.exact_pixels).sum()),
        "n_groups_size_gt1": int(sum(len(g) > 1 for g in groups)),
        "n_images_in_groups": int(sum(len(g) for g in groups if len(g) > 1)),
        "largest_group": int(max(len(g) for g in groups)),
        "orb_min_inliers": ORB_MIN_INLIERS,
        "dataset": DATASET,
        "n_normalized_image_copies": int((di.image_note != "symlink to original").sum()),
        "issues_by_type": dx.groupby("issue").size().rename("n").reset_index().to_dict("records") if len(dx) else [],
        "class_counts": da[da.valid].groupby("original_class").size().rename("n").reset_index().to_dict("records"),
    }
    return s


if __name__ == "__main__":
    run_audit()
