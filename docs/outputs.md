# Repository layout and outputs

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

## Outputs

For each dataset and RQ:

* `results/<dataset>/rqN/` — raw CSV/JSON, LaTeX tables and PDF figures.

For each dataset as a whole:

* `results/<dataset>/summary.md` — consolidated tables;
* `results/<dataset>/audit/audit_report.md` — data audit and preprocessing.

For the study as a whole:

* `results/overview/` — one figure per RQ with a panel per dataset (`rq1_main_all`, `rq1_pr_curves_all`, `rq1_accuracy_time_all`, `rq2_recall_by_size_all`, `rq3_learning_curves_all`, `rq4_robustness_all`), the dataset figures (`class_examples_all`, `class_distribution_all`, `box_area_all`) and tables (`datasets_summary`, `classes_all`);
* `results/limitations.md` — threats to validity.

## What is not versioned

Images, raw downloads, regenerable data views (`data/<dataset>/{images,formats,rq4,cache}`), checkpoints, predictions, logs and `archive/` are excluded by `.gitignore`. Figures that embed dataset pixels (audit samples, RQ1 error examples, RQ4 perturbation examples, class example grids) are also excluded, because INSECT12C has no redistribution license; the CSVs listing the images they use are versioned.

## Licenses

* INSECT12C has no license file (citation requested by the authors), so images are not redistributed here. Only code, manifests and derived annotations are.
* The Cotton Insect Image Dataset is CC BY 4.0. Its release names the 19 classes only by number; display names are taken from the first author's thesis repository and are not confirmed by the authors (`results/cotton/audit/audit_report.md`). Internal category ids stay `class_0`…`class_18`.
* Wheat Coccinellid is CC BY 4.0 (Grijalva et al., 2024, *Data in Brief* 55:110585).
