# Experimental protocol

Every protocol parameter lives in `configs/experiment.yaml`; the detector adapters are in `src/detectors/`.

## Freeze

For each dataset, the freeze timestamp, the file hashes and every detector setting are in `results/<dataset>/protocol_freeze.json`. It is written at the end of the audit stage, before any training.

One decision was changed after test results had been seen: the D-FINE warm-up scaling (see D-FINE-S below). It is disclosed in `results/limitations.md`; `protocol_freeze.json` still records the official warm-ups.

## Data (per dataset; full preprocessing in `results/<dataset>/audit/audit_report.md`)

* **Records.** Every record keeps its original id, a global id (`I12C_…` / `COT_…` / `WHT_…`), the original class, the original size and the original box. Images without objects (Wheat: 35) are kept as negative images.
  * INSECT12C: the Pascal-VOC XML is the primary annotation.
  * Cotton: the YOLO index *k* is mapped through `data_config.yaml` `names[k]`, and the result is cross-checked against the class number in every file name.
* **Images.** Images are symlinked unchanged. Any file that is EXIF-rotated, not RGB or not JPEG/PNG is written once as a lossless RGB PNG (Cotton: 4 files), so every detector reads identical pixels.
* **Boxes.** Boxes are clipped to the image; degenerate boxes are removed (INSECT12C: 1).
* **Duplicates.** Exact duplicates, near-duplicates (hashes plus ORB + RANSAC verification) and repeated shots are grouped and never split across partitions. Repeated shots are found through file numbering: INSECT12C ±5, Wheat ±100 (repeated shots there are ~60 or ~84 numbers apart).
* **Split.** 70/10/20 over groups, using iterative multilabel stratification on class presence and counts. Every class appears in every partition.
  * INSECT12C: 1260 / 180 / 360 images.
  * Cotton: 289 / 42 / 83 images. The authors' split is not used.
  * Wheat: 1493 / 213 / 427 images.
* **RQ3 subsets.** Nested and stratified, all containing every class. INSECT12C: 126 / 315 / 630 / 945 images; Cotton: 29 / 72 / 145 / 217; Wheat: 149 / 373 / 747 / 1120.

## Training (common)

* Full fine-tuning from the official COCO checkpoints.
* At most 100 epochs; early stopping with patience 15 on val mAP@50:95, requiring a strict improvement.
* The checkpoint with the best val mAP@50:95 is selected.
* Both use each library's native validation evaluator (for Ultralytics 8.4.226 the fitness is mAP@50:95 alone, weights [P, R, mAP50, mAP50-95] = [0, 0, 0, 1]). `results/<dataset>/rq1/evaluator_equivalence_val.csv` compares these native values with the common evaluator.
* Effective batch 16, AMP, input 512, multi-scale training off.
* No hyper-parameter search: optimizer, learning-rate schedule and augmentation follow each official implementation, with the adaptations below.
* The validation set is used only for checkpoint selection and early stopping.

## Model-specific adaptations

**YOLOv8-S / YOLO26-S (Ultralytics)**

* `nbs=16`, so the effective batch is 16; the default `nbs=64` would accumulate gradients to 64.
* `optimizer=auto` would resolve differently depending on the number of iterations: MuSGD for the 100% regime, AdamW for small regimes. The 100% resolution (MuSGD, lr0 0.01, momentum 0.9, warmup_bias_lr 0) is pinned for every regime. MuSGD gives the classification-head parameters 3× the base learning rate (library behaviour).
* Everything else uses library defaults, including mosaic, `close_mosaic=10` and `lrf`.
* YOLO26 uses its NMS-free one-to-one head (`nms=False` in 8.4.226) for both validation and test. YOLOv8 uses NMS (IoU 0.7).
* Prediction settings: conf 0.001, max_det 300, square 512 letterbox (`rect=False`).
* Note: during training, Ultralytics' native validation uses rectangular batches (`rect=True`), which the library forces. Our common evaluation uses the square letterbox.

**D-FINE-S (official repository)**

* Based on `dfine_hgnetv2_s_custom.yml`, overriding only:
  * `num_classes` = the number of dataset categories (12, 19 or 1), `remap_mscoco_category=False`;
  * Resize 512 and `eval_spatial_size` 512;
  * multi-scale collate disabled;
  * batch 16 instead of 64, with the learning rate scaled linearly following the repository's batch-size rule (4e-4 → 1e-4; backbone 2e-4 → 5e-5);
  * epochs 220 → 100, with the stage switch (no strong augmentation, EMA restart) at epoch 90 instead of 200.
* EMA decay is kept as official. The LR warm-up (official 500 iterations) and the EMA warm-up (official 1000 updates) are scaled by the training-data fraction f: round(500 f) and round(1000 f). They then span the same number of epochs in every data regime, and f = 1 reproduces the official values. Without this, at 10-25% of the smaller datasets (about 1-4 iterations per epoch) the warm-up outlasts the early-stopping horizon and the LR never reaches its target.
* The LR scheduler (MultiStepLR, milestone at epoch 500) never steps within 100 epochs, so the LR is constant after the warm-up.
* The decision to scale the warm-ups was made after the first RQ3 test results had been seen (`results/limitations.md`). The runs with the official warm-ups are kept in `archive/dfine_official_warmup/`.
* Tuning loads matching tensors. The classification heads are re-initialized (12, 19 or 1 ≠ 80 classes) and anchors are regenerated for 512.
* Test predictions keep the top-300 queries per image without a score threshold (the other detectors use 0.001).

**RF-DETR-S (`rfdetr` 1.12.1)**

* Resolution 512, the native size for Small.
* `batch_size 4 × grad_accum_steps 4`.
* `multi_scale=False` (the `scale_jitter` resize-and-crop branch stays on), `eval_max_dets=100`.
* Early stopping: patience 15, min_delta 0, on the larger of the regular and EMA val mAP@50:95 (`early_stopping_use_ema=False`, the library default).
* Every other setting is a library default: no warm-up (`warmup_epochs=0`), step scheduler with `lr_drop=100` (so the LR is constant within 100 epochs), lr 1e-4, lr_encoder 1.5e-4, EMA decay 0.993, horizontal flip as the only augmentation besides resizing/cropping.
* The classification head has C + 1 outputs (the library's no-object slot), and its top-300 post-processing can return that index; see Evaluation.
* The detection head is re-initialized by the library (`reinitialize_detection_head`), which truncates the COCO classification rows to the new number of classes.
* The selected checkpoint (`checkpoint_best_total.pth`) is the better of the regular and EMA weights, as chosen by the library.

## Evaluation (one evaluator for all models)

* pycocotools COCOeval with maxDets [1, 10, 100] and original image coordinates.
* Each model uses its official pre- and post-processing.
* Metrics: mAP@50:95 (primary), mAP@50, mAP@75, AR@100 and per-class AP.
* Reported for each dataset's test set (all of its categories). Predictions of category ids outside the dataset's vocabulary are counted and excluded. Only RF-DETR-S produces them (its no-object index C): 0.1% / 0.8% / 18.3% of its RQ1 test predictions on INSECT12C / Cotton / Wheat, all with score < 0.10. Relabelling them with the single Wheat class changes mAP@50:95 by ≤ 0.02 pp.
* Recall at the area level uses COCO matching: greedy by score, same class, one-to-one, maxDets applied per image and per category.

**RQ2**

* Recall@50 and Recall@75 per relative-area bin, frozen from the training set before any test evaluation.
* The initial bins (< 1%, 1–5%, 5–20%, ≥ 20%) require ≥ 100 training objects each; otherwise the training tertiles are used. All three datasets fall back to tertiles: INSECT12C edges at 0.37% and 0.92%, Cotton at 21.5% and 47.7%, Wheat at 0.33% and 0.84%.
* Recall reuses the COCO matches from RQ1: area range `all`, maxDets 100.

**RQ3**

* Recovered performance = 100 × mAP(f) / mAP(100%) for the same model.

**RQ4**

* The baseline is the clean *reference* images, resized to a long side of 512 with LANCZOS and the aspect ratio kept.
* Perturbations:
  * resolution ×0.75/0.5/0.25 (bilinear down, then back up);
  * Gaussian σ 1/2/4 (kernel 2⌈3σ⌉+1, reflect-101 border);
  * brightness ×0.8/0.6/0.4.
* Absolute drop is reported in percentage points and relative drop in percent.

**Efficiency**

* FP32, batch 1, 50 warm-up iterations, then one pass over all test images (INSECT12C 360, Cotton 83, Wheat 427).
* Parameters are counted on the fine-tuned models (adapted heads), so they differ slightly per dataset.
* Training time is wall-clock and includes the per-epoch validation.
* Forward time and end-to-end time (preprocessing, forward and post-processing; decoded images held in memory) are both reported.
* Timings are indicative only. The GPU and environment are recorded in `results/<dataset>/protocol_freeze.json`, and the GPU load before and after each benchmark in `results/<dataset>/rq1/efficiency_full.csv`.
