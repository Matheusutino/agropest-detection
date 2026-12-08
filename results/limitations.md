## Limitations and threats to validity

### Study design
* **Three independent benchmarks.** INSECT12C, the Cotton Insect Image Dataset and Wheat Coccinellid are never merged.
  * Each has its own split, its own trainings (one model per detector, regime and dataset) and its own results.
  * Their numbers are not directly comparable. They differ in crop, number of classes (12, 19, 1), image domain, object size (median relative area 0.006, 0.34, 0.005) and objects per image.
  * Comparisons *across* datasets are limited to qualitative statements, such as whether the ranking of detectors is the same.
* **Change of datasets before the final runs.** An earlier version of the study combined AGROINSECT v2 with INSECT12C into a single 15-class benchmark.
  * AGROINSECT was dropped because its images are a different domain: web and citizen-science close-ups with loose boxes, versus field images. That difference was documented in that version's audit.
  * The Cotton and Wheat Coccinellid datasets were added as independent benchmarks.
  * All outputs of the earlier version were deleted, and every split and training in this version was produced from scratch.
  * **The earlier version's test results had been seen when the change was decided.** The change is reported here for transparency.
* **One split and one seed.** Each configuration is trained once (SEED = 42) on one 70/10/20 split. The protocol uses no repeated seeds, cross-validation, confidence intervals or significance tests. Differences of about 1 pp of mAP between detectors are within plausible run-to-run variation and should not be read as a ranking.
* **Very small test sets for rare classes.**
  * INSECT12C: *N. viridula* nymph has 3 test objects and *R. schistocercoides* 7.
  * Cotton: every class has 1–5 test objects (83 test images in total).
  * Wheat: 442 test objects, but a single class.
  * Per-class AP is therefore very unstable, and the Cotton mAP averages 19 such classes.
  * In RQ3 for Cotton, the 10% subset has 29 training images, about one per class.

### Data
* **Wheat: one class only.** Wheat Coccinellid measures localization only (mAP = AP of the single category), not classification.
* **Wheat: unknown resizing.** All images are 640×640 Roboflow exports. Whether the smartphone photos were stretched, cropped or padded to that size could not be verified.
* **Wheat: duplicate rule chosen per dataset.** A diagnostic ORB pass, run before any training, showed repeated shots ~56–63 and ~84 file numbers apart, so the sequence window is ±100 for Wheat (±5 for INSECT12C).
  * The grouping is conservative: some groups join unrelated scenes with similar wheat texture.
  * Repeated shots more than 100 numbers apart are only found through perceptual hashes.
* **Wheat: negative images.** 35 images have no objects. They are kept, and detections on them count as false positives.
* **Cotton class names are inferred.** The release names classes only by numbers. Names come from the label list in the first author's code, matched to `class_<n>` by position and checked visually against all images. They were not confirmed by the authors.
  * `class_2` keeps the original name Miridae, although its images depict Pentatomidae.
  * Species of similar moths and larvae were not verified by an entomologist.
  * The vocabulary mixes taxonomic ranks (species, genus, family), separates adults and larvae, and includes natural enemies (Chrysopidae, Coccinellidae, Nabidae) and a mite (*Tetranychus urticae*).
* **Cotton image provenance.** Many images are close-ups on hands, white backgrounds or under a microscope, and some carry photographer or stock-agency watermarks (e.g. FLPA / Minden Pictures). At least part of the dataset is compiled from web imagery rather than captured in the field.
* **Cotton split differs from the authors'.** The protocol re-splits the data (grouped, 70/10/20), which removes a train/val near-duplicate leak in the authors' split. Results are not comparable with numbers on the authors' split.
* **Heuristic near-duplicate detection.** Duplicates are found with perceptual hashes plus ORB + RANSAC (≥ 10 inliers).
  * Leakage from undetected near-duplicates cannot be fully ruled out.
  * One false-positive grouping is known in Cotton (two unrelated images on smooth backgrounds); its only effect is that they share a partition.
* **Documentation mismatches (INSECT12C).**
  * The images are 600×800, not the documented 3024×4032.
  * 4 images have TXT/XML disagreements; the XML was used.
* **Missing annotations** were inspected only on random samples (`gt_samples.jpg`). Unannotated insects of a target class count as false positives.
* **Fine-grained categories.** INSECT12C keeps developmental stages (adult/nymph) separate, as in the original dataset.

### Training
* **No hyperparameter search.** The official defaults were tuned for COCO at 640 px with longer schedules. The adaptations needed for a common protocol change the training dynamics in model-specific ways and may favor some detectors:
  * input size 512;
  * effective batch size 16;
  * at most 100 epochs;
  * D-FINE learning rate scaled linearly (4e-4 → 1e-4);
  * D-FINE stage switch at epoch 90 instead of 200;
  * YOLO optimizer pinned to MuSGD.
* **Very few updates on small regimes.** Cotton 100% has 289 images, about 18 optimizer updates per epoch; Cotton 10% has 2.
  * D-FINE's warm-ups are scaled by the data fraction (LR round(500 f) iterations, EMA round(1000 f) updates). This rule was adopted after the first RQ3 test results had been seen. With the official iteration-based values, D-FINE reached 0.0-0.5 mAP@50:95 on Cotton at 10-50%, because the LR was still near zero when early stopping ended training. The scaled rule is the only change: it was fixed once and not tuned, applies to every dataset, and leaves the 100% runs (RQ1, RQ2, RQ4) unchanged. The runs with the official values are kept in archive/dfine_official_warmup. With the scaled rule, Cotton at 50% rose from 0.5 to 30.6 mAP@50:95. INSECT12C was practically unchanged (10%: 6.1 -> 7.7). Cotton at 10% and 25% (29 and 72 images for 19 classes) stayed at 0.0 and 0.7, with 22 and 156 optimizer updates in total. With batch 16 and drop_last, D-FINE makes about one update per epoch, and epoch-based early stopping ends training early. YOLOv8-S also stays at 0.6 in these two subsets, while RF-DETR-S reaches 20.5 and 30.9 with 309 and 384 updates. These cells reflect the update budget of the common epoch-based protocol in an extreme low-data regime. They are single-seed results.
  * Other schedules remain defined in iterations or epochs as each library sets them, so they cover different amounts of training across regimes and datasets.
  * Early stopping (patience 15) can stop training before Ultralytics `close_mosaic` (last 10 epochs), before D-FINE stage 2 (from epoch 90) and before the end of the LR decay.
* **YOLO26 uses its NMS-free one-to-one head** (`nms=False`), consistent with the model's design.
* **Ultralytics validation differs from the common evaluation.** Native validation during training uses rectangular letterboxing, while the common evaluation uses a square letterbox. The gap is reported in `rq1/evaluator_equivalence_val`.
* **Head initialization.**
  * RF-DETR's `reinitialize_detection_head` truncates the COCO class rows.
  * D-FINE's classification heads are randomly initialized and its anchors regenerated for 512.
* **Unequal optimization budgets.** Because of early stopping, models receive different numbers of updates; these are reported for each run.

### Evaluation and efficiency
* **COCO AP settings.** AP is computed at maxDets 100 with a confidence threshold of 0.001. The models emit different numbers of candidates, and COCO keeps the top 100 per image.
* **Recall by size (RQ2) is a ceiling** (maxDets 100, threshold 0.001), not recall at a deployment operating point.
* **RQ2 bins are training tertiles in all datasets,** because the initial absolute bins did not have ≥ 100 training objects each. The bins therefore mean different absolute sizes in each dataset (INSECT12C: edges at 0.37% and 0.92% of the image; Cotton: 21.5% and 47.7%; Wheat: 0.33% and 0.84%).
* **Timing is indicative.** Measurements use FP32, batch size 1 and native PyTorch, with no TensorRT/ONNX export. They are not deployment latencies.
* **RQ4 perturbations are synthetic** and applied to 512 px reference images. They do not model real optical blur, sensor noise or exposure changes.
