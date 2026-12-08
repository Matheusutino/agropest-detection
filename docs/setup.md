# Setup and running

## Environments

```bash
uv sync                                     # main env (torch 2.15/cu132, ultralytics, rfdetr[train], pycocotools ...)
(cd envs/dfine && uv sync)                  # isolated D-FINE env (faster-coco-eval 1.6.x API required by the repo)
git clone https://github.com/Peterande/D-FINE third_party/dfine && git -C third_party/dfine checkout 956d1709
```

## Raw data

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

## Pretrained checkpoints

Pretrained checkpoints go in `checkpoints/pretrained/`. Their sha256 hashes are recorded in `results/<dataset>/protocol_freeze.json`.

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

## Resumability

* A training run is *finished* when `checkpoints/runs/<dataset>/<model>/fXXX/train_summary.json` has `status: finished`; such runs are skipped.
* Interrupted runs resume from their last checkpoint: Ultralytics `last.pt`, D-FINE `resume.pth`, RF-DETR `last.ckpt`.
* Cached predictions are reused only when the checkpoint sha256, the annotation file and the image folder all match.
* Frozen artifacts — the split, the RQ2 bins and `protocol_freeze.json` — are never overwritten.
* Every run (finished or failed) is logged to `results/<dataset>/train_log.jsonl`; a failed run does not stop the queue.
