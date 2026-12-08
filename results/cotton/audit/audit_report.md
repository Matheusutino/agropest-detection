# Cotton Insect Image Dataset: audit and preprocessing report

`src/audit.py`, `src/splitting.py` and `src/characterization.py` generate every number in this report (`reproduce.py --dataset cotton --stage audit`). Machine-readable outputs are in this folder (`audit_summary.json`, `issues.csv`, `near_duplicate_pairs.csv`, `duplicate_groups.csv`, `class_mapping.csv`) and in `characterization/`. The `*.jpg` montages in this folder are the visual checks.

## 1. Source

| | |
|---|---|
| Origin | Zenodo record 17579307, "Cotton Insect Image Dataset for Classification and Localization" (Sandoval Fernández, Pérez-Núñez and Remeseiro, 2025), file `Cotton_Dataset.zip`, sha256 `58c59227…fad84` |
| License | CC BY 4.0 |
| Description | Cotton pests and beneficial insects, with YOLO-format annotations. A related record by the same group (Zenodo 15881617) describes the data as pests, larvae and beneficial insects of cotton in Angola |
| Content | 414 images (405 JPEG, 7 PNG, 2 WEBP) in `images/{train,val,test}`, YOLO TXT labels in `labels/{train,val,test}`, `data_config.yaml`. Two Ultralytics `*.cache` files are present and ignored |
| Vocabulary | 19 classes, named only by numbers (`"0"`…`"18"`) in the release. Names are not published in either Zenodo record, in the older record's `instances.json` (a single category, "Insecto"), or in the released checkpoints. They were recovered from the first author's code (step 1) |

## 2. Preprocessing, step by step

1. **Class mapping.** In `data_config.yaml`, `names` is a permutation of the numbers 0–18: YOLO index *k* means class `names[k]` (for example, index 1 is class "8").
   * Every file name contains its class number (`*_class_<n>_*`). For **all 414 images** the label's `names[k]` matches that number; any mismatch would be logged as `filename_class_mismatch` in `issues.csv`, and there are none.
   * Category *n* is called `class_<n>` (category id = *n*); see `class_mapping.csv`.
   * **Readable names.** The only published list of the 19 names is `scientific_name` in `clip_labels.py` of the first author's thesis repository (github.com/saandoo9/TFG_Clasificacion_de_plagas), used there as CLIP text labels. Position *n* of the list is taken as `class_<n>`.
     * The thesis loader reads the label from the folder name (`int(class_name.split('_')[-1])`), so `class_<n>` has label *n*.
     * All 414 images were inspected by class. Unambiguous groups rule out an alphabetical folder order (e.g. lady beetles are `class_12`, lacewings `class_11`, aphids `class_7`, mites `class_5`). Every class is visually consistent with its name, except `class_2`.
     * `class_2` is named Miridae, but its images show shield bugs (Pentatomidae). The original name "Miridae" is kept.
     * Species-level identity of similar moths and larvae (classes 3, 4, 9, 10, 16, 18) was not verified by an entomologist.
     * The names are display names only (`name` column of `class_mapping.csv`); internal categories stay `class_<n>`, so `dataset_coco.json` is unchanged.
   * The YOLO index itself is never used as the category.
2. **Annotations.** Normalized YOLO boxes (`cx, cy, w, h`) are converted to absolute COCO `x, y, w, h` using the displayed image size.
   * Every image has exactly one box: **414 boxes**, no image without a label.
   * No label file ends with a newline. This is harmless, because each file is parsed on its own.
3. **Box validation.** Boxes are clipped to the image.
   * 8 boxes exceed the border by more than 1 px. They are listed in `issues.csv`; the largest overshoot is 0.4% of the image side.
   * No box is degenerate after clipping, so all 414 are kept.
4. **Image normalization.** Most files are symlinked unchanged into `data/cotton/images/`. Four files are instead written once as a lossless RGB PNG, so that every detector reads identical pixels whatever its loader does with alpha channels or WEBP:
   * 2 RGBA PNGs: `train_class_0_im3`, `train_class_8_im19`;
   * 2 WEBPs: `train_class_17_im11`, `train_class_6_im6`.

   No image has an EXIF orientation other than 1.
5. **Image size.** Sizes are heterogeneous: the median is 1024×768 and the long side ranges from 225 to 1118 px. 20 images have a long side under 400 px.
6. **Duplicates.**
   * **Candidates:** pHash ≤ 16 or dHash ≤ 12 bits. File numbers do not encode capture order here, so the sequence rule used for INSECT12C is not applied.
   * **Verification:** ORB plus RANSAC, with ≥ 10 inliers (the same frozen threshold).
   * **Result:** 0 exact duplicates and 5 near-duplicate pairs, forming 4 groups that cover 9 images (`duplicate_groups.csv`). Two of these groups crossed the authors' split, a train/val leak that our grouping removes:
     * `train_class_8_im13` ~ `valid_class_8_im23`;
     * `train_class_17_im3/im4` ~ `valid_class_17_im1`.
   * **Known false positive:** group 2 joins `train_class_0_im12` (a beetle on skin) and `train_class_11_im9` (a lacewing on a wall). They matched on the smooth background texture (15 inliers). The threshold is frozen and was not changed. The only effect is that these two images share a partition, which is conservative.
7. **Split.** **The authors' split (289/83/42, i.e. 70/20/10) is not used.** The protocol applies the same grouped, iterative multilabel stratification as for every dataset, with SEED 42 and labels for class presence (≥ 1, ≥ 2, ≥ 4 objects).
   * Result: **train 289 / val 42 / test 83** images (70/10/20).
   * One group was moved from train to val so that `class_14` appears in val (`data/cotton/splits/split_info.json`).
   * All 19 classes appear in every partition. Test support is 1 to 5 objects per class (`characterization/split_objects_per_class.csv`).
   * How the two splits overlap is in `characterization/original_vs_protocol_split.csv`: 14 of the authors' 42 test images are in our test set.
   * **Reasons for re-splitting:**
     1. the same protocol for both datasets (70/10/20 and grouping of duplicates);
     2. removal of the train/val duplicate leak;
     3. a test set twice as large (83 images instead of 42).

   Results are therefore **not directly comparable** with results reported on the authors' split.
8. **RQ3 subsets.** Nested and stratified, with each class seeded by one group (rarest first).
   * Sizes: 29 / 72 / 145 / 217 / 289 images, all containing all 19 classes.
   * At 10% most classes have a single training image.
9. **RQ2 size bins.** The initial bins had 0 / 13 / 79 / 197 training objects (< 1%, 1–5%, 5–20%, ≥ 20%), so the frozen rule falls back to **training tertiles**.
   * Tertile edges: 21.5% and 47.7% of the image area.
   * The bins are stored in `results/cotton/rq2/frozen_bins.json`.
   * All objects in this dataset are large compared with INSECT12C (median relative area 0.34 versus 0.006).
10. **Detector views and RQ4 images.** Built exactly as for INSECT12C (`data/cotton/splits/coco/`, `data/cotton/formats/`, `data/cotton/rq4/`).

**Deterministic regeneration:** md5 of `dataset_coco.json` f71d35d1…, `split_manifest.csv` c8052055….

## 3. Characterization (`characterization/dataset_summary.csv`)

| Characteristic | Value |
|---|---|
| Images / objects / classes | 414 / 414 / 19 |
| Objects per image | always 1 |
| Relative box area, median | 0.34 (objects are large) |
| Shorter box side < 16 px at the 512 input | 0% |
| Objects per class (min–max) | 6–25; imbalance ratio 4.17 |
| Smallest classes | `class_15` (6), `class_14` (8), `class_17` (12), `class_3` (14) |

## 4. Image domain (visual inspection, `gt_samples.jpg`, `class_crops.jpg`)

* **Mixed scenes.** Most images show the insect on the plant or in the field. A minority are close-ups with the insect on a hand, on a neutral or white background, on a wall or fabric, or under a microscope.
* **Annotations.** Boxes are drawn by hand and fit tightly; a few photographs carry photographer watermarks.
* **Task.** With one large object per image, the benchmark is closer to localization plus classification than to dense detection. Read RQ2 (object scale) for this dataset with this in mind.
