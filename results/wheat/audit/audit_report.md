# Wheat Coccinellid: audit and preprocessing report

`src/audit.py`, `src/splitting.py` and `src/characterization.py` generate every number in this report (`reproduce.py --dataset wheat --stage audit`). Machine-readable outputs are in this folder (`audit_summary.json`, `issues.csv`, `near_duplicate_pairs.csv`, `duplicate_groups.csv`, `class_mapping.csv`) and in `characterization/`. The `*.jpg` montages in this folder are the visual checks.

## 1. Source

| | |
|---|---|
| Origin | Mendeley Data, "Wheat_Coccinellid", DOI 10.17632/j9735xjspw.1 (Grijalva, Clark, Hamilton, Orpin, Perez, Schaefer, Vogts and McCornack, Kansas State University), file `Wheat_Coccinellid.zip`, sha256 `05d4f193…6e93` |
| Article | Grijalva et al. (2024), "Comprehensive wheat coccinellid detection dataset: Essential resource for digital entomology", *Data in Brief* 55:110585 |
| License | CC BY 4.0, as recorded in the Mendeley Data metadata |
| Mirror not used | Hugging Face `Project-AgML/Wheat_Coccinellid_detection` reformats the same 2133 images and 2195 boxes. The original archive is used instead |
| Content | A Roboflow YOLO export: `train/images` (2133 JPG, all 640×640) and `train/labels` (one TXT per image). There are no partitions and no `data.yaml` |
| Vocabulary | One class (`0`, coccinellids, i.e. lady beetles). Species are not annotated |

## 2. Preprocessing, step by step

1. **File names and ids.** Files are named `Wheat_Coccin_<NNNN>_jpg.rf.<hash>.jpg`, the Roboflow naming.
   * The original id keeps `Wheat_Coccin_<NNNN>`; all 2133 base names are unique, so there are no augmented copies of the same photograph.
   * Numbers run from 0001 to 2246, with 113 missing.
2. **640×640 images.** Every image is 640×640, and the article could not be accessed to check how the smartphone photographs were brought to that size. The Roboflow naming suggests Roboflow preprocessing (typically auto-orient plus a resize to 640×640), but whether the photos were stretched, cropped or padded is **unknown**. The images are used as published, and no pixel is modified (every image is a symlink).
3. **Class mapping.** Label class `0` is the category `Coccinellidae` (id 0).
4. **Annotations.** Normalized YOLO boxes are converted to absolute COCO `x, y, w, h`.
   * 2195 boxes in total; no box is out of bounds or degenerate.
   * Objects per image: 2006 images with 1 box, 88 with 2, 3 with 3 and 1 with 4.
5. **Negative images.** **35 images have an empty label file.** They are kept as negative images (no objects), are split like the others, and are evaluated: detections on them count as false positives. In `issues.csv` they appear as `image_without_valid_annotations`.
6. **Duplicates and repeated shots.** The dataset contains many repeated photographs of the same insect on the same plant, with the insect slightly moved or the framing changed.
   * **Diagnostic pass.** Before any training, a diagnostic pass checked every pair whose file numbers differ by ≤ 100 with ORB + RANSAC (≥ 10 inliers, the frozen threshold). It found that these repeated shots sit mostly **56–63 or 83–85 numbers apart**.
   * **Why the default rule failed.** The rule used for INSECT12C (hash candidates plus a ±5-number window) grouped only 30 of these pairs.
   * **Rule adopted for this dataset.** Candidates are the hash candidates (pHash ≤ 16 or dHash ≤ 12) **plus every pair within ±100 file numbers**, which is 198,404 candidate pairs. Each is verified with ORB + RANSAC at ≥ 10 inliers.
   * **Result:** 0 exact duplicates and 158 near-duplicate pairs, forming **125 groups that cover 283 images** (largest group: 7). All images of a group go to the same partition.
   * **Visual inspection:**
     * Pairs with ≥ 16 inliers are almost always the same scene.
     * Pairs with 10–15 inliers include some unrelated wheat scenes, matched on the repetitive texture.
     * The threshold was kept, because a false grouping only forces two images into the same partition (conservative), whereas a missed one can leak a scene into the test set.
   * **Remaining risk.** Repeated shots more than 100 numbers apart are found only through the hash candidates, so some leakage cannot be ruled out.
7. **Split.** Grouped, iterative multilabel stratification with SEED 42.
   * With a single class, the labels are: ≥ 1, ≥ 2 and ≥ 4 objects in the group.
   * Result: **train 1493 / val 213 / test 427** images (70/10/20), with 1529 / 224 / 442 objects.
   * Negative images per partition: 26 / 3 / 6.
8. **RQ3 subsets.** Nested and stratified: 149 / 373 / 747 / 1120 / 1493 images.
9. **RQ2 size bins.** The initial bins had 1111 / 392 / 26 / 0 training objects (< 1%, 1–5%, 5–20%, ≥ 20%), so the frozen rule falls back to **training tertiles**.
   * Tertile edges: 0.333% and 0.840% of the image area.
   * The bins are stored in `results/wheat/rq2/frozen_bins.json`.
10. **Detector views and RQ4 images.** Built exactly as for the other datasets (`data/wheat/splits/coco/`, `data/wheat/formats/`, `data/wheat/rq4/`). Negative images are included in every view; their YOLO label files are empty.

**Deterministic regeneration:** md5 of `dataset_coco.json` be67383e…, `split_manifest.csv` 839826ca….

## 3. Characterization (`characterization/dataset_summary.csv`)

| Characteristic | Value |
|---|---|
| Images / objects / classes | 2133 / 2195 / 1 |
| Images without objects | 35 |
| Objects per image (mean / max, over images with objects) | 1.05 / 4 |
| Relative box area, median | 0.0052 (objects are small, comparable to INSECT12C's 0.0059) |
| Median box at the 512 input | 40 × 34 px |
| Shorter box side < 16 px at the 512 input | 9.1% (200 boxes); < 8 px: 25 boxes |

## 4. Image domain (visual inspection, `gt_samples.jpg`)

* **Scenes.** All images are field photographs taken with handheld smartphones in wheat plots. Lady beetles appear on spikes, awns and leaves against a cluttered, low-contrast background. A finger is occasionally visible.
* **Annotations.** Boxes are tight.
* **Task.** With a single class, this benchmark measures **localization only**: mAP equals the AP of the single category, and per-class analyses do not apply.
