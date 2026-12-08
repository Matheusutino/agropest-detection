# An Empirical Evaluation of Modern Object Detectors for Agricultural Pest Detection

Reproducible pipeline for a descriptive benchmark of four detectors fine-tuned from their official COCO checkpoints. Each detector is trained separately on three **independent** datasets, which are never merged:

| Dataset | Content | Images / objects / classes |
|---|---|---|
| **INSECT12C** (`--dataset insect12c`) | field photographs of soybean plants; small objects, multi-object scenes | 1800 / 2757 / 12 |
| **Cotton Insect Image Dataset** (`--dataset cotton`, Zenodo 17579307) | cotton pests and beneficial insects; one large object per image; mostly field scenes, some close-ups | 414 / 414 / 19 |
| **Wheat Coccinellid** (`--dataset wheat`, Mendeley 10.17632/j9735xjspw.1) | lady beetles in wheat fields, smartphone photos; small objects in clutter; 35 negative images | 2133 / 2195 / 1 |

The detectors are:

| Model | Implementation | Checkpoint |
|---|---|---|
| YOLOv8-S | Ultralytics 8.4.226 | `yolov8s.pt` |
| YOLO26-S | Ultralytics 8.4.226 | `yolo26s.pt` |
| D-FINE-S | official repository, commit `956d1709` | D-FINE-S COCO |
| RF-DETR-S | `rfdetr` 1.12.1 | `RFDETRSmall` |

The study answers four research questions (RQs):

* **RQ1** — predictive performance and efficiency.
* **RQ2** — object scale.
* **RQ3** — data efficiency (10/25/50/75/100% of training images).
* **RQ4** — robustness to resolution loss, blur and low brightness.

For each dataset the study uses a single split (SEED = 42), a single training seed and an input size of 512. All analysis is descriptive: there are no significance tests, confidence intervals or repeated seeds.

**Dataset selection.** `reproduce.py --dataset <name>` (or the environment variable `AGROPEST_DATASET`) selects the active dataset. Every stage reads and writes only that dataset's folders. An earlier version combined AGROINSECT v2 with INSECT12C; it was dropped (see `results/limitations.md`).

## Layout

```
configs/experiment.yaml            single source of every protocol parameter; paths are templated with {dataset}
src/                               loaders, categories, audit, split, formats, evaluator, perturbations, adapters
src/categories.py                  per-dataset vocabulary (names, short labels, taxonomy)
src/detectors/                     thin adapters around the official implementations (train / predict / bench)
tools/dfine_entry.py               D-FINE runner (executed in the isolated env envs/dfine)
experiments/                       train_queue, rq1..rq4, report
tests/test_pipeline.py             evaluator / split / RQ4-GT sanity tests for the active dataset (no test-set metrics)
reproduce.py                       single entry point (--dataset, --stage)
run_all.sh                         every dataset and stage in sequence (nohup-friendly, resumable)
data/raw/{insect12c,cotton,wheat}/ original downloads (never modified)
data/<dataset>/                    annotations, normalized image view, splits, per-framework formats, RQ4 images, cache
checkpoints/pretrained/            official COCO checkpoints (hashed)
checkpoints/runs/<dataset>/<model>/fXXX/   training runs
predictions/<dataset>/             cached COCO-format predictions (keyed by checkpoint sha256 + inputs)
results/<dataset>/                 audit (with audit_report.md), rq1..rq4 (tables and PDF figures), protocol_freeze.json,
                                   summary.md, all_tables.tex, train_log.jsonl
results/overview/                  cross-dataset tables and figures, one per RQ (stage overview)
results/limitations.md             threats to validity (all datasets)
archive/dfine_official_warmup/     D-FINE RQ3 runs with the official (unscaled) warm-ups, kept for reference
```

## Setup

```bash
uv sync                                     # main env (torch 2.15/cu132, ultralytics, rfdetr[train], pycocotools ...)
(cd envs/dfine && uv sync)                  # isolated D-FINE env (faster-coco-eval 1.6.x API required by the repo)
git clone https://github.com/Peterande/D-FINE third_party/dfine && git -C third_party/dfine checkout 956d1709
```

**Raw data:**

* `data/raw/insect12c/repo` is a clone of the INSECT12C GitHub repository; its images are extracted to `data/raw/insect12c/extracted/`.
* `data/raw/cotton/Cotton_Dataset.zip` comes from Zenodo (record 17579307, sha256 `58c59227…fad84`) and is unzipped to `data/raw/cotton/extracted/`:

  ```bash
  curl -L -o data/raw/cotton/Cotton_Dataset.zip https://zenodo.org/api/records/17579307/files/Cotton_Dataset.zip/content
  unzip data/raw/cotton/Cotton_Dataset.zip -d data/raw/cotton/extracted
  ```
* `data/raw/wheat/Wheat_Coccinellid.zip` comes from Mendeley Data (DOI 10.17632/j9735xjspw.1, sha256 `05d4f193…6e93`) and is unzipped to `data/raw/wheat/extracted/`:

  ```bash
  curl -L -o data/raw/wheat/Wheat_Coccinellid.zip "https://data.mendeley.com/public-files/datasets/j9735xjspw/files/09ea6759-8503-4fe3-a1c2-57db5f7ae6d9/file_downloaded"
  unzip data/raw/wheat/Wheat_Coccinellid.zip -d data/raw/wheat/extracted
  ```

**Pretrained checkpoints** go in `checkpoints/pretrained/`. Their sha256 hashes are recorded in `results/<dataset>/protocol_freeze.json`.

## Running

```bash
setsid nohup ./run_all.sh > logs/run_all.log 2>&1 < /dev/null &   # all datasets, every stage (or: ./run_all.sh wheat)

# or stage by stage, for one dataset (default insect12c):
uv run python reproduce.py --dataset cotton --stage audit       # audit + characterization + split + formats + RQ4 images + protocol freeze
uv run python reproduce.py --dataset cotton --stage smoke-test  # 2-epoch runs on the 10% subset; validation only, never test
uv run python reproduce.py --dataset cotton --stage rq1         # 4 trainings (100%), test evaluation, efficiency benchmark
uv run python reproduce.py --dataset cotton --stage rq2
uv run python reproduce.py --dataset cotton --stage rq3         # 16 additional trainings (10/25/50/75%)
uv run python reproduce.py --dataset cotton --stage rq4
uv run python reproduce.py --dataset cotton --stage report      # results/cotton/summary.md, results/cotton/all_tables.tex
uv run python reproduce.py --dataset cotton --stage all         # everything except the smoke test
uv run python reproduce.py --stage overview                     # cross-dataset tables and figures (needs every dataset)
# options: --dataset insect12c|cotton|wheat   --model yolov8s yolo26s dfine_s rfdetr_s   --fraction 0.1 0.25   --device cuda:0
AGROPEST_DATASET=cotton uv run python tests/test_pipeline.py
```

**Resumability:**

* A training run is *finished* when `checkpoints/runs/<dataset>/<model>/fXXX/train_summary.json` has `status: finished`; such runs are skipped.
* Interrupted runs resume from their last checkpoint: Ultralytics `last.pt`, D-FINE `resume.pth`, RF-DETR `last.ckpt`.
* Cached predictions are reused only when the checkpoint sha256, the annotation file and the image folder all match.
* Frozen artifacts — the split, the RQ2 bins and `protocol_freeze.json` — are never overwritten.
* Every run (finished or failed) is logged to `results/<dataset>/train_log.jsonl`; a failed run does not stop the queue.

## Protocol decisions (frozen before any test-set evaluation)

For each dataset, the freeze timestamp, the file hashes and every detector setting are in `results/<dataset>/protocol_freeze.json`. It is written at the end of the audit stage, before any training.

One decision was changed after test results had been seen: the D-FINE warm-up scaling (see D-FINE-S below). It is disclosed in `results/limitations.md`; `protocol_freeze.json` still records the official warm-ups.

### Data (per dataset; full preprocessing in `results/<dataset>/audit/audit_report.md`)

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

### Training (common)

* Full fine-tuning from the official COCO checkpoints.
* At most 100 epochs; early stopping with patience 15 on val mAP@50:95, requiring a strict improvement.
* The checkpoint with the best val mAP@50:95 is selected.
* Both use each library's native validation evaluator (for Ultralytics 8.4.226 the fitness is mAP@50:95 alone, weights [P, R, mAP50, mAP50-95] = [0, 0, 0, 1]). `results/<dataset>/rq1/evaluator_equivalence_val.csv` compares these native values with the common evaluator.
* Effective batch 16, AMP, input 512, multi-scale training off.
* No hyper-parameter search: optimizer, learning-rate schedule and augmentation follow each official implementation, with the adaptations below.
* The validation set is used only for checkpoint selection and early stopping.

### Model-specific adaptations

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

### Evaluation (one evaluator for all models)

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

## Outputs

For each dataset and RQ:

* `results/<dataset>/rqN/` — raw CSV/JSON, LaTeX tables and PDF figures.

For each dataset as a whole:

* `results/<dataset>/summary.md` — consolidated tables;
* `results/<dataset>/audit/audit_report.md` — data audit and preprocessing.

For the study as a whole:

* `results/overview/` — one figure per RQ with a panel per dataset (`rq1_main_all`, `rq1_pr_curves_all`, `rq1_accuracy_time_all`, `rq2_recall_by_size_all`, `rq3_learning_curves_all`, `rq4_robustness_all`), the dataset figures (`class_examples_all`, `class_distribution_all`, `box_area_all`) and tables (`datasets_summary`, `classes_all`);
* `results/limitations.md` — threats to validity.

## Licenses

* INSECT12C has no license file (citation requested by the authors), so images are not redistributed here. Only code, manifests and derived annotations are.
* The Cotton Insect Image Dataset is CC BY 4.0. Its release names the 19 classes only by number; display names are taken from the first author's thesis repository and are not confirmed by the authors (`results/cotton/audit/audit_report.md`). Internal category ids stay `class_0`…`class_18`.
* Wheat Coccinellid is CC BY 4.0 (Grijalva et al., 2024, *Data in Brief* 55:110585).
