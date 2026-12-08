# A Multidimensional Evaluation of Real-Time Object Detectors for Agricultural Insect Monitoring

Code and results for an empirical comparison of four real-time object detectors (**YOLOv8-S, YOLO26-S, D-FINE-S, RF-DETR-S**) on three public agricultural insect datasets, under one common protocol. Each detector is fine-tuned from its official COCO checkpoint on each dataset separately. All detectors are evaluated with the same COCO evaluator.

| Dataset | Crop | Images / objects / classes |
|---|---|---|
| INSECT12C | soybean | 1800 / 2757 / 12 |
| Cotton Insect Image Dataset (Zenodo 17579307) | cotton | 414 / 414 / 19 |
| Wheat Coccinellid (Mendeley 10.17632/j9735xjspw.1) | wheat | 2133 / 2195 / 1 |

The study covers four research questions:

* **RQ1** — detection performance and computational efficiency;
* **RQ2** — recall by relative object size;
* **RQ3** — data efficiency, with 10/25/50/75/100% of the training images;
* **RQ4** — robustness to resolution loss, Gaussian blur and low brightness.

## Quick start

```bash
uv sync                                    # main environment
(cd envs/dfine && uv sync)                 # isolated D-FINE environment
git clone https://github.com/Peterande/D-FINE third_party/dfine && git -C third_party/dfine checkout 956d1709
```

Before running, download the raw datasets into `data/raw/` and the pretrained checkpoints into `checkpoints/pretrained/` (see [docs/setup.md](docs/setup.md)). Then run:

```bash
./run_all.sh                               # every dataset and stage; resumable (or: ./run_all.sh cotton)
uv run python reproduce.py --dataset cotton --stage rq1     # one stage of one dataset
```

The pipeline runs these stages in order: `audit` → `rq1` → `rq2` → `rq3` → `rq4` → `report`, then `overview` across all datasets.

## Results

* `results/<dataset>/` — per-dataset tables and figures (`summary.md`, `all_tables.tex`, `rq1`…`rq4/`), and the data audit (`audit/audit_report.md`).
* `results/overview/` — cross-dataset tables, and one figure per research question with a panel for each dataset.
* `results/limitations.md` — threats to validity.

## Documentation

| | |
|---|---|
| [docs/setup.md](docs/setup.md) | environments, raw data, checkpoints, every command and option, resuming |
| [docs/protocol.md](docs/protocol.md) | data preparation, split, training settings per detector, evaluation, RQ definitions |
| [docs/outputs.md](docs/outputs.md) | repository layout, output files, what is not versioned, licenses |

## Licenses

The code is versioned here, but the images are not. INSECT12C has no license file, so its images are not redistributed. The Cotton and Wheat datasets are CC BY 4.0. Details are in [docs/outputs.md](docs/outputs.md).
