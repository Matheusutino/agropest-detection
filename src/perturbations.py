"""RQ4 image degradations, applied only to the test set.

Reference image: longest side resized to 512 px (aspect ratio preserved; Pillow LANCZOS, antialiased; images whose
longest side is < 512 are upsampled). Boxes are scaled with the same per-axis factors. Every degraded image is
derived independently from the clean reference and stored losslessly (PNG). Detector-specific preprocessing is then
applied by each detector's official pipeline.

  resolution s in {0.75, 0.50, 0.25}: Pillow BILINEAR downscale (Pillow's resize is convolution-based, i.e.
      antialiased when reducing) to round(s*w) x round(s*h), then Pillow BILINEAR upscale back to the reference size.
  gaussian blur sigma in {1, 2, 4} px (reference pixel space): cv2.GaussianBlur, explicit kernel 2*ceil(3*sigma)+1
      (7, 13, 25), borderType=BORDER_REFLECT_101.
  brightness alpha in {0.8, 0.6, 0.4}: clip(alpha * RGB, 0, 255) in uint8 RGB space (rounded).
"""
from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .utils import ROOT, load_config, p, read_json, write_json

LEVELS = ["mild", "moderate", "severe"]


def conditions(cfg=None) -> list[dict]:
    cfg = cfg or load_config()
    r = cfg["rq4"]
    out = [{"name": "clean", "type": "clean", "level": "clean", "param": None}]
    for lvl, s in zip(LEVELS, r["resolution_scales"]):
        out.append({"name": f"res{int(round(100 * s)):03d}", "type": "resolution", "level": lvl, "param": s})
    for lvl, s in zip(LEVELS, r["gaussian_sigmas"]):
        out.append({"name": f"blur{s}", "type": "gaussian_blur", "level": lvl, "param": s})
    for lvl, a in zip(LEVELS, r["brightness_factors"]):
        out.append({"name": f"bright{int(round(100 * a)):03d}", "type": "brightness", "level": lvl, "param": a})
    return out


def reference(im: Image.Image, long_side: int = 512) -> tuple[Image.Image, float, float]:
    W, H = im.size
    s = long_side / max(W, H)
    w, h = max(1, round(W * s)), max(1, round(H * s))
    return im.resize((w, h), Image.Resampling.LANCZOS), w / W, h / H


def degrade(ref: Image.Image, c: dict) -> Image.Image:
    if c["type"] == "clean":
        return ref
    if c["type"] == "resolution":
        w, h = ref.size
        small = ref.resize((max(1, round(w * c["param"])), max(1, round(h * c["param"]))), Image.Resampling.BILINEAR)
        return small.resize((w, h), Image.Resampling.BILINEAR)
    a = np.asarray(ref)
    if c["type"] == "gaussian_blur":
        sig = float(c["param"])
        k = 2 * math.ceil(3 * sig) + 1
        return Image.fromarray(cv2.GaussianBlur(a, (k, k), sigmaX=sig, sigmaY=sig, borderType=cv2.BORDER_REFLECT_101))
    if c["type"] == "brightness":
        return Image.fromarray(np.clip(np.rint(c["param"] * a.astype(np.float32)), 0, 255).astype(np.uint8))
    raise ValueError(c)


def _one(args):
    src, gid, out_root, conds = args
    im = Image.open(src).convert("RGB")
    ref, sx, sy = reference(im)
    for c in conds:
        dst = Path(out_root) / c["name"] / f"{gid}.png"
        if not dst.exists():
            degrade(ref, c).save(dst, format="PNG")
    return gid, ref.size, sx, sy


def build(force: bool = False) -> dict:
    cfg = load_config()
    out_root = p(cfg["paths"]["rq4_images"])
    test = read_json(p(cfg["paths"]["splits"], "coco", "test.json"))
    conds = conditions(cfg)
    for c in conds:
        (out_root / c["name"]).mkdir(parents=True, exist_ok=True)
    img_dir = p(cfg["paths"]["images"])
    jobs = [(str(img_dir / im["file_name"]), im["global_image_id"], str(out_root), conds) for im in test["images"]]
    with ProcessPoolExecutor(16) as ex:
        res = {g: (size, sx, sy) for g, size, sx, sy in ex.map(_one, jobs, chunksize=8)}
    # ground truth in reference coordinates (same ids)
    images, anns = [], []
    by_id = {}
    for im in test["images"]:
        (w, h), sx, sy = res[im["global_image_id"]]
        images.append({**im, "file_name": f"{im['global_image_id']}.png", "width": w, "height": h,
                       "orig_width": im["width"], "orig_height": im["height"]})
        by_id[im["id"]] = (sx, sy)
    for a in test["annotations"]:
        sx, sy = by_id[a["image_id"]]
        x, y, w, h = a["bbox"]
        b = [x * sx, y * sy, w * sx, h * sy]
        anns.append({**a, "bbox": [round(v, 3) for v in b], "area": round(b[2] * b[3], 3)})
    gt = {**test, "images": images, "annotations": anns}
    write_json(out_root / "gt_reference.json", gt)
    meta = {"conditions": conds, "n_images": len(images), "reference_long_side": 512,
            "n_upsampled_reference": int(sum(1 for im in test["images"] if max(im["width"], im["height"]) < 512)),
            "kernel_sizes": {s: 2 * math.ceil(3 * s) + 1 for s in cfg["rq4"]["gaussian_sigmas"]}}
    write_json(out_root / "meta.json", meta)
    examples(out_root, gt)
    return meta


def examples(out_root: Path, gt: dict, n: int = 2):
    """Visual check of every condition on the first n test images (by id; result-independent)."""
    from .audit import montage

    fig_dir = p(load_config()["paths"]["figures"], "rq4")
    picks = sorted(gt["images"], key=lambda im: im["id"])[:n]
    conds = conditions()
    tiles, caps = [], []
    for im in picks:
        for c in conds:
            tiles.append(Image.open(out_root / c["name"] / im["file_name"]).convert("RGB"))
            caps.append(f"{c['type']} {c['level']}")
    montage(tiles, len(conds), 220, fig_dir / "perturbation_examples.pdf", caps)
    # zoomed crops around the first object to make the degradations visible
    tiles, caps = [], []
    for im in picks:
        a = next(a for a in gt["annotations"] if a["image_id"] == im["id"])
        x, y, w, h = a["bbox"]
        m = 1.0 * max(w, h)
        box = (max(0, x - m), max(0, y - m), min(im["width"], x + w + m), min(im["height"], y + h + m))
        for c in conds:
            tiles.append(Image.open(out_root / c["name"] / im["file_name"]).convert("RGB").crop(box))
            caps.append(f"{c['type']} {c['level']}")
    montage(tiles, len(conds), 160, fig_dir / "perturbation_examples_zoom.pdf", caps)


if __name__ == "__main__":
    print(build())
