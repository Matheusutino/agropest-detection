# INSECT12C: audit and preprocessing report

`src/audit.py`, `src/splitting.py` and `src/characterization.py` generate every number in this report (`reproduce.py --dataset insect12c --stage audit`). Machine-readable outputs are in this folder (`audit_summary.json`, `issues.csv`, `near_duplicate_pairs.csv`, `duplicate_groups.csv`, `class_mapping.csv`) and in `characterization/`. The `*.jpg` montages in this folder are the visual checks.

## 1. Source

| | |
|---|---|
| Origin | GitHub repository of INSECT12C (Tetila et al.), cloned into `data/raw/insect12c/repo`. The commit is recorded in `results/insect12c/protocol_freeze.json` |
| License | No license file. The repository asks for citation only, so images are **not** redistributed. Only code, manifests and derived annotations are |
| Content | 1800 JPG field photographs of soybean plants, Pascal-VOC XML (LabelImg) and a duplicate YOLO TXT per image (one file is named `img1272.xml.txt`) |
| Vocabulary | 12 classes, from `classes.txt` and the XML `<name>` tags |

## 2. Preprocessing, step by step

1. **Annotation source.** The Pascal-VOC XML is the primary annotation; the YOLO TXT is only a cross-check. Boxes are read as absolute `xmin, ymin, xmax, ymax` pixels and converted to COCO `x, y, w, h`.
2. **Class mapping.** The 12 original names map one-to-one to the categories in `class_mapping.csv`. The only change is translating the Portuguese stage suffixes (`_adulto` → *adult*, `_ninfa` → *nymph*). Developmental stages stay separate categories, as in the original dataset.
3. **Box validation.** Boxes are clipped to the image. A box that is degenerate after clipping (width or height < 1 px) is excluded:
   * 1 box excluded: `img631`, with `xmin = xmax = 600`;
   * 2758 → **2757 valid boxes**.
4. **TXT vs XML cross-check.** 3 images have different box counts (`img182`, `img528`, `img1146`) and 1 has a 6 px coordinate difference (`img824`). The XML is used in all four cases.
5. **Images.** All 1800 images decode correctly; none has an EXIF orientation other than 1, an alpha channel or an unusual format. Every image in `data/insect12c/images/` is therefore a symlink to the original, and no pixel is modified.
6. **Image size.** All files are 600×800 (portrait) or 800×600 (landscape). The repository README states 3024×4032, so the published files were already downscaled.
7. **Duplicates and capture sequences.**
   * **Candidates:** perceptual hashes (pHash ≤ 16 or dHash ≤ 12 bits), plus every pair of files whose numbers differ by ≤ 5, since consecutive file numbers are consecutive field shots.
   * **Verification:** ORB keypoints plus a RANSAC similarity transform, with ≥ 10 inliers. The threshold is frozen in `src/audit.py`.
   * **Result:** 0 exact duplicates and 93 near-duplicate pairs, forming 76 groups that cover 163 images (largest group: 5).
   * Groups are connected components, and **all images of a group go to the same partition**.
8. **Split.** Grouped, iterative multilabel stratification with SEED 42.
   * Labels per group: class presence, ≥ 2 and ≥ 4 objects of each class.
   * Result: **train 1260 / val 180 / test 360** images (70/10/20).
   * All 12 classes appear in every partition (`characterization/split_objects_per_class.csv`).
9. **RQ3 subsets.** Nested (10 ⊂ 25 ⊂ 50 ⊂ 75 ⊂ 100%) and stratified.
   * Each class is first seeded with one group, rarest class first.
   * Sizes: 126 / 315 / 630 / 945 / 1260 images, all containing all 12 classes.
10. **RQ2 size bins.** The rule is frozen before any test evaluation. The initial bins (relative area < 1%, 1–5%, 5–20%, ≥ 20%) need ≥ 100 training objects each.
    * Training counts were 1341 / 552 / 26 / 0, so the rule falls back to **training tertiles**.
    * Tertile edges: 0.366% and 0.920% of the image area.
    * The bins are stored in `results/insect12c/rq2/frozen_bins.json`.
11. **Detector views.**
    * COCO JSON per partition and subset (`data/insect12c/splits/coco/`).
    * YOLO labels for Ultralytics and the Roboflow-COCO layout for RF-DETR (`data/insect12c/formats/`).
    * All are built from the same annotation file (`data/insect12c/annotations/dataset_coco.json`) and the same images.
12. **RQ4 images.** Test images are resized to a long side of 512 (LANCZOS), and each degradation is applied to that reference and stored as PNG (`data/insect12c/rq4/`).

**Deterministic regeneration:** md5 of `dataset_coco.json` 61b97681…, `split_manifest.csv` ec5c2e0c….

## 3. Characterization (`characterization/dataset_summary.csv`)

| Characteristic | Value |
|---|---|
| Images / objects / classes | 1800 / 2757 / 12 |
| Objects per image (mean / max) | 1.53 / 7 |
| Images with > 1 object / > 1 class | 569 (31.6%) / 424 |
| Relative box area, median | 0.0059 (objects are small) |
| Objects per class (min–max) | 23–836; imbalance ratio 36.35 |
| Shorter box side < 16 px at the 512 input | 6.4% (letterbox), 4.9% (square resize) |

The rarest class, *Nezara viridula* nymph, has 23 objects in total, with 3 in the test set. Its per-class AP is therefore very unstable.

## 4. Visual checks

* `class_crops.jpg`: 6 random crops per category, to check that labels match appearance.
* `gt_samples.jpg`: 24 random images with their boxes, to inspect annotation completeness.
* `near_dup_grouped.jpg` and `near_dup_rejected_close.jpg`: accepted pairs and close pairs that were rejected, used to calibrate the ORB threshold.
