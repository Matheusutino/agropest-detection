# Results summary: Wheat Coccinellid (generated 2026-12-06T12:07:17)

All numbers are descriptive results of a single split and a single training seed (SEED=42). No significance tests, confidence intervals or multiple seeds were used (protocol decision).

## Dataset audit and characterization

### dataset_summary

| Characteristic                 | Wheat Coccinellid   |
|:-------------------------------|:--------------------|
| Images                         | 2133                |
| Annotated objects              | 2195                |
| Classes                        | 1                   |
| Objects per image (mean / max) | 1.05 / 4            |
| Images without objects         | 35                  |
| Images with >1 object          | 92 (4.3%)           |
| Images with >1 class           | 0                   |
| Image size, median (W x H)     | 640 x 640           |
| Image long side (min-max)      | 640-640             |
| Relative box area, median      | 0.0052              |
| Objects per class (min-max)    | 2195-2195           |
| Imbalance ratio (max/min)      | 1.00                |
| Train / Val / Test images      | 1493 / 213 / 427    |

### class_distribution

| Unnamed: 0    |   objects |   images | granularity   | agronomic_role               |
|:--------------|----------:|---------:|:--------------|:-----------------------------|
| Coccinellidae |      2195 |     2098 | family        | natural enemy (lady beetles) |
| Total         |      2195 |     2133 | nan           | nan                          |

### split_images

| split   |   images |   objects |   proportion |
|:--------|---------:|----------:|-------------:|
| train   |     1493 |      1529 |       0.7    |
| val     |      213 |       224 |       0.0999 |
| test    |      427 |       442 |       0.2002 |

### split_objects_per_class

| Unnamed: 0    |   train |   val |   test |   test_fraction |
|:--------------|--------:|------:|-------:|----------------:|
| Coccinellidae |    1529 |   224 |    442 |           0.201 |

### box_sizes_at_512

| preprocessing                   |   objects |   min_side_lt4 |   min_side_lt8 |   min_side_lt16 |   pct_lt16 |   median_w |   median_h |   median_area_px2 |   median_relative_area |
|:--------------------------------|----------:|---------------:|---------------:|----------------:|-----------:|-----------:|-----------:|------------------:|-----------------------:|
| letterbox (YOLO)                |      2195 |              0 |             25 |             200 |       9.11 |         40 |       33.6 |            1373.4 |                0.00524 |
| square resize (D-FINE, RF-DETR) |      2195 |              0 |             25 |             200 |       9.11 |         40 |       33.6 |            1373.4 |                0.00524 |
| original resolution             |      2195 |              0 |              6 |             101 |       4.6  |         50 |       42   |            2146   |                0.00524 |

### train_subsets

|   nominal |   effective |   images |   objects |   classes |   Coccinellidae |
|----------:|------------:|---------:|----------:|----------:|----------------:|
|      0.1  |      0.0998 |      149 |       158 |         1 |             158 |
|      0.25 |      0.2498 |      373 |       388 |         1 |             388 |
|      0.5  |      0.5003 |      747 |       772 |         1 |             772 |
|      0.75 |      0.7502 |     1120 |      1144 |         1 |            1144 |
|      1    |      1      |     1493 |      1529 |         1 |            1529 |

## RQ1 - predictive performance (100% training data, test set)

### table_main

| Model     |   mAP@50:95 |   mAP@50 |   mAP@75 |   AR@100 |   Out-of-vocab. preds |
|:----------|------------:|---------:|---------:|---------:|----------------------:|
| YOLOv8-S  |        39.2 |     82.1 |     30.9 |     58.3 |                     0 |
| YOLO26-S  |        37.6 |     77.3 |     31.5 |     58.1 |                     0 |
| D-FINE-S  |        36.6 |     77.9 |     27.9 |     66.7 |                     0 |
| RF-DETR-S |        35.7 |     76.4 |     29.1 |     57.6 |                 23488 |

### table_per_class_ap

| Category      |   Test support |   YOLOv8-S |   YOLO26-S |   D-FINE-S |   RF-DETR-S |
|:--------------|---------------:|-----------:|-----------:|-----------:|------------:|
| Coccinellidae |            442 |       39.2 |       37.6 |       36.6 |        35.7 |

### evaluator_equivalence_val

| model     |   native_val_mAP50_95 |   common_val_mAP50_95 |   abs_diff_pp | native_metric                                                                                     |
|:----------|----------------------:|----------------------:|--------------:|:--------------------------------------------------------------------------------------------------|
| YOLOv8-S  |              0.43122  |              0.428069 |    -0.315077  | Ultralytics DetMetrics fitness = mAP50-95 (w=[0,0,0,1]); val conf=0.001 iou=0.7, rect val batches |
| YOLO26-S  |              0.4385   |              0.426293 |    -1.22069   | Ultralytics DetMetrics fitness = mAP50-95 (w=[0,0,0,1]); val conf=0.001 iou=0.7, rect val batches |
| D-FINE-S  |              0.408795 |              0.408901 |     0.0106087 | D-FINE CocoEvaluator (faster-coco-eval) AP@[.50:.95], EMA weights, maxDets 100, 300 top queries   |
| RF-DETR-S |              0.420919 |              0.420311 |    -0.0607932 | rfdetr COCOEvalCallback mAP@50:95 (EMA weights), eval_max_dets=100                                |

### table_efficiency

| Model     |   Params (M) |   Forward (ms/img, mean) |   Forward (ms/img, median) |   End-to-end (ms/img, mean) |   End-to-end (ms/img, median) |   Throughput (img/s, e2e, bs=1) |   Throughput (img/s, forward, bs=1) |   Inference peak GPU mem (MB) |   Training peak GPU mem (MB) |   Training time (min) |   Training time per epoch (s) |   Epochs run |   Best epoch |   Optimizer updates |   Physical batch |   Grad. accumulation |
|:----------|-------------:|-------------------------:|---------------------------:|----------------------------:|------------------------------:|--------------------------------:|------------------------------------:|------------------------------:|-----------------------------:|----------------------:|------------------------------:|-------------:|-------------:|--------------------:|-----------------:|---------------------:|
| YOLOv8-S  |        11.14 |                     4.55 |                       4.53 |                        6.14 |                          6.11 |                           162.8 |                               219.6 |                            66 |                         2153 |                  15.7 |                          12.9 |           73 |           58 |                6862 |               16 |                    1 |
| YOLO26-S  |         9.95 |                     7.15 |                       7.1  |                        8.31 |                          8.25 |                           120.3 |                               139.9 |                           111 |                         2965 |                  23.6 |                          14.8 |           96 |           81 |                9024 |               16 |                    1 |
| D-FINE-S  |        10.22 |                    16.67 |                      16.49 |                       22    |                         21.8  |                            45.4 |                                60   |                            98 |                         5235 |                  35.4 |                          47.2 |           45 |           30 |                4185 |               16 |                    1 |
| RF-DETR-S |        31.79 |                    15.83 |                      15.8  |                       18.56 |                         18.51 |                            53.9 |                                63.2 |                           226 |                         2757 |                  33.8 |                          75.1 |           27 |           12 |                2537 |                4 |                    4 |

## RQ2 - object scale

### table_recall50_by_size

| Model     |   Small (T1) (0-0.333%) (n=135) |   Medium (T2) (0.333-0.84%) (n=160) |   Large (T3) (0.84-100%) (n=147) |   All |
|:----------|--------------------------------:|------------------------------------:|---------------------------------:|------:|
| YOLOv8-S  |                            89.6 |                                98.8 |                             99.3 |  96.2 |
| YOLO26-S  |                            91.9 |                                98.8 |                             95.2 |  95.5 |
| D-FINE-S  |                            93.3 |                                98.8 |                            100   |  97.5 |
| RF-DETR-S |                            92.6 |                                96.9 |                             94.6 |  94.8 |

### table_recall75_by_size

| Model     |   Small (T1) (0-0.333%) (n=135) |   Medium (T2) (0.333-0.84%) (n=160) |   Large (T3) (0.84-100%) (n=147) |   All |
|:----------|--------------------------------:|------------------------------------:|---------------------------------:|------:|
| YOLOv8-S  |                            50.4 |                                68.1 |                             70.1 |  63.3 |
| YOLO26-S  |                            54.8 |                                67.5 |                             64.6 |  62.7 |
| D-FINE-S  |                            68.9 |                                78.8 |                             89.1 |  79.2 |
| RF-DETR-S |                            59.3 |                                60.6 |                             63.9 |  61.3 |

### table_test_class_by_size

| category      |   small_q |   medium_q |   large_q |
|:--------------|----------:|-----------:|----------:|
| Coccinellidae |       135 |        160 |       147 |

## RQ3 - data efficiency

### table_mAP50_95

| Model     |   10% |   25% |   50% |   75% |   100% |
|:----------|------:|------:|------:|------:|-------:|
| YOLOv8-S  |  18.1 |  32.8 |  34.6 |  36.4 |   39.2 |
| YOLO26-S  |  27.9 |  30.6 |  33.4 |  34.8 |   37.6 |
| D-FINE-S  |  31.6 |  33.4 |  34.4 |  35.9 |   36.6 |
| RF-DETR-S |  32.1 |  34.5 |  35.6 |  34.9 |   35.7 |

### table_recovered_pct

| Model     |   10% |   25% |   50% |   75% |   100% |
|:----------|------:|------:|------:|------:|-------:|
| YOLOv8-S  |  46.1 |  83.6 |  88.1 |  92.8 |    100 |
| YOLO26-S  |  74.3 |  81.4 |  88.8 |  92.7 |    100 |
| D-FINE-S  |  86.4 |  91.4 |  94   |  98.1 |    100 |
| RF-DETR-S |  89.7 |  96.4 |  99.6 |  97.8 |    100 |

### table_ranks

| Model     |   10% |   25% |   50% |   75% |   100% |
|:----------|------:|------:|------:|------:|-------:|
| D-FINE-S  |     2 |     2 |     3 |     2 |      3 |
| RF-DETR-S |     1 |     1 |     1 |     3 |      4 |
| YOLO26-S  |     3 |     4 |     4 |     4 |      2 |
| YOLOv8-S  |     4 |     3 |     2 |     1 |      1 |

### table_epochs_updates

| Model     | 10% epochs (best)   |   10% updates | 25% epochs (best)   |   25% updates | 50% epochs (best)   |   50% updates | 75% epochs (best)   |   75% updates | 100% epochs (best)   |   100% updates |
|:----------|:--------------------|--------------:|:--------------------|--------------:|:--------------------|--------------:|:--------------------|--------------:|:---------------------|---------------:|
| D-FINE-S  | 76 (61)             |           684 | 50 (35)             |          1150 | 47 (32)             |          2162 | 44 (29)             |          3080 | 45 (30)              |           4185 |
| RF-DETR-S | 20 (5)              |           199 | 28 (13)             |           671 | 41 (26)             |          1926 | 21 (6)              |          1469 | 27 (12)              |           2537 |
| YOLO26-S  | 96 (81)             |           960 | 70 (55)             |          1680 | 60 (45)             |          2820 | 56 (41)             |          3920 | 96 (81)              |           9024 |
| YOLOv8-S  | 18 (3)              |           180 | 68 (53)             |          1632 | 51 (36)             |          2397 | 62 (47)             |          4340 | 73 (58)              |           6862 |

## RQ4 - robustness

### table_map_all_conditions

| Model     |   Clean |   Resolution mild (0.75) |   Resolution moderate (0.5) |   Resolution severe (0.25) |   Gaussian mild (1) |   Gaussian moderate (2) |   Gaussian severe (4) |   Brightness mild (0.8) |   Brightness moderate (0.6) |   Brightness severe (0.4) |
|:----------|--------:|-------------------------:|----------------------------:|---------------------------:|--------------------:|------------------------:|----------------------:|------------------------:|----------------------------:|--------------------------:|
| YOLOv8-S  |    38.8 |                     38   |                        33   |                       22   |                35.8 |                    22.8 |                  15.8 |                    39.1 |                        38.3 |                      37.5 |
| YOLO26-S  |    37.1 |                     35.8 |                        32.7 |                       23.1 |                34.4 |                    25.1 |                  12.9 |                    37.4 |                        37.2 |                      37.2 |
| D-FINE-S  |    36.7 |                     33.9 |                        29.5 |                       21.2 |                31.7 |                    22.6 |                  13.8 |                    36.3 |                        35.4 |                      34.4 |
| RF-DETR-S |    35.8 |                     35.5 |                        33.9 |                       28.1 |                35.5 |                    30.3 |                  22.5 |                    36   |                        35.9 |                      35.1 |

### table_drops

| Model     | Perturbation         | Level    |   Param |   Clean mAP |   Degraded mAP |   Abs. drop (pp) |   Rel. drop (%) |
|:----------|:---------------------|:---------|--------:|------------:|---------------:|-----------------:|----------------:|
| YOLOv8-S  | Resolution reduction | mild     |    0.75 |        38.8 |           38   |              0.8 |             2.1 |
| YOLOv8-S  | Resolution reduction | moderate |    0.5  |        38.8 |           33   |              5.8 |            14.8 |
| YOLOv8-S  | Resolution reduction | severe   |    0.25 |        38.8 |           22   |             16.7 |            43.2 |
| YOLOv8-S  | Gaussian blur        | mild     |    1    |        38.8 |           35.8 |              2.9 |             7.6 |
| YOLOv8-S  | Gaussian blur        | moderate |    2    |        38.8 |           22.8 |             15.9 |            41.1 |
| YOLOv8-S  | Gaussian blur        | severe   |    4    |        38.8 |           15.8 |             23   |            59.3 |
| YOLOv8-S  | Brightness reduction | mild     |    0.8  |        38.8 |           39.1 |             -0.4 |            -0.9 |
| YOLOv8-S  | Brightness reduction | moderate |    0.6  |        38.8 |           38.3 |              0.4 |             1.1 |
| YOLOv8-S  | Brightness reduction | severe   |    0.4  |        38.8 |           37.5 |              1.3 |             3.3 |
| YOLO26-S  | Resolution reduction | mild     |    0.75 |        37.1 |           35.8 |              1.3 |             3.4 |
| YOLO26-S  | Resolution reduction | moderate |    0.5  |        37.1 |           32.7 |              4.4 |            11.8 |
| YOLO26-S  | Resolution reduction | severe   |    0.25 |        37.1 |           23.1 |             14   |            37.6 |
| YOLO26-S  | Gaussian blur        | mild     |    1    |        37.1 |           34.4 |              2.7 |             7.3 |
| YOLO26-S  | Gaussian blur        | moderate |    2    |        37.1 |           25.1 |             12   |            32.3 |
| YOLO26-S  | Gaussian blur        | severe   |    4    |        37.1 |           12.9 |             24.2 |            65.3 |
| YOLO26-S  | Brightness reduction | mild     |    0.8  |        37.1 |           37.4 |             -0.4 |            -1   |
| YOLO26-S  | Brightness reduction | moderate |    0.6  |        37.1 |           37.2 |             -0.2 |            -0.4 |
| YOLO26-S  | Brightness reduction | severe   |    0.4  |        37.1 |           37.2 |             -0.1 |            -0.3 |
| D-FINE-S  | Resolution reduction | mild     |    0.75 |        36.7 |           33.9 |              2.8 |             7.6 |
| D-FINE-S  | Resolution reduction | moderate |    0.5  |        36.7 |           29.5 |              7.2 |            19.6 |
| D-FINE-S  | Resolution reduction | severe   |    0.25 |        36.7 |           21.2 |             15.4 |            42.1 |
| D-FINE-S  | Gaussian blur        | mild     |    1    |        36.7 |           31.7 |              4.9 |            13.5 |
| D-FINE-S  | Gaussian blur        | moderate |    2    |        36.7 |           22.6 |             14   |            38.3 |
| D-FINE-S  | Gaussian blur        | severe   |    4    |        36.7 |           13.8 |             22.8 |            62.2 |
| D-FINE-S  | Brightness reduction | mild     |    0.8  |        36.7 |           36.3 |              0.4 |             1.1 |
| D-FINE-S  | Brightness reduction | moderate |    0.6  |        36.7 |           35.4 |              1.3 |             3.5 |
| D-FINE-S  | Brightness reduction | severe   |    0.4  |        36.7 |           34.4 |              2.2 |             6.1 |
| RF-DETR-S | Resolution reduction | mild     |    0.75 |        35.8 |           35.5 |              0.3 |             0.8 |
| RF-DETR-S | Resolution reduction | moderate |    0.5  |        35.8 |           33.9 |              1.9 |             5.2 |
| RF-DETR-S | Resolution reduction | severe   |    0.25 |        35.8 |           28.1 |              7.7 |            21.6 |
| RF-DETR-S | Gaussian blur        | mild     |    1    |        35.8 |           35.5 |              0.3 |             0.7 |
| RF-DETR-S | Gaussian blur        | moderate |    2    |        35.8 |           30.3 |              5.5 |            15.4 |
| RF-DETR-S | Gaussian blur        | severe   |    4    |        35.8 |           22.5 |             13.3 |            37.2 |
| RF-DETR-S | Brightness reduction | mild     |    0.8  |        35.8 |           36   |             -0.2 |            -0.5 |
| RF-DETR-S | Brightness reduction | moderate |    0.6  |        35.8 |           35.9 |             -0.1 |            -0.4 |
| RF-DETR-S | Brightness reduction | severe   |    0.4  |        35.8 |           35.1 |              0.7 |             1.9 |

### table_mean_drop_by_type

| model     | type                 |   abs_drop_pp |   rel_drop_pct |
|:----------|:---------------------|--------------:|---------------:|
| D-FINE-S  | Brightness reduction |          1.3  |           3.55 |
| D-FINE-S  | Gaussian blur        |         13.94 |          38.02 |
| D-FINE-S  | Resolution reduction |          8.46 |          23.08 |
| RF-DETR-S | Brightness reduction |          0.13 |           0.36 |
| RF-DETR-S | Gaussian blur        |          6.36 |          17.77 |
| RF-DETR-S | Resolution reduction |          3.3  |           9.21 |
| YOLO26-S  | Brightness reduction |         -0.21 |          -0.56 |
| YOLO26-S  | Gaussian blur        |         12.96 |          34.95 |
| YOLO26-S  | Resolution reduction |          6.53 |          17.62 |
| YOLOv8-S  | Brightness reduction |          0.45 |           1.16 |
| YOLOv8-S  | Gaussian blur        |         13.96 |          36.01 |
| YOLOv8-S  | Resolution reduction |          7.76 |          20.03 |

## Training runs log

| model    |   fraction | status   | start               | end                 |
|:---------|-----------:|:---------|:--------------------|:--------------------|
| yolov8s  |       1    | finished | 2026-12-05T19:38:52 | 2026-12-05T19:55:06 |
| yolo26s  |       1    | finished | 2026-12-05T19:55:06 | 2026-12-05T20:18:54 |
| dfine_s  |       1    | failed   | 2026-12-05T20:18:54 | 2026-12-05T20:19:08 |
| rfdetr_s |       1    | finished | 2026-12-05T20:19:08 | 2026-12-05T20:53:01 |
| yolov8s  |       0.1  | finished | 2026-12-05T20:54:04 | 2026-12-05T20:55:14 |
| yolo26s  |       0.1  | finished | 2026-12-05T20:55:14 | 2026-12-05T21:00:54 |
| dfine_s  |       0.1  | failed   | 2026-12-05T21:00:54 | 2026-12-05T21:01:10 |
| rfdetr_s |       0.1  | finished | 2026-12-05T21:01:10 | 2026-12-05T21:07:32 |
| yolov8s  |       0.25 | finished | 2026-12-05T21:07:32 | 2026-12-05T21:13:24 |
| yolo26s  |       0.25 | finished | 2026-12-05T21:13:24 | 2026-12-05T21:19:57 |
| dfine_s  |       0.25 | failed   | 2026-12-05T21:19:57 | 2026-12-05T21:20:12 |
| rfdetr_s |       0.25 | finished | 2026-12-05T21:20:12 | 2026-12-05T21:33:47 |
| yolov8s  |       0.5  | finished | 2026-12-05T21:33:47 | 2026-12-05T21:40:29 |
| yolo26s  |       0.5  | finished | 2026-12-05T21:40:29 | 2026-12-05T21:49:22 |
| dfine_s  |       0.5  | failed   | 2026-12-05T21:49:22 | 2026-12-05T21:49:38 |
| rfdetr_s |       0.5  | finished | 2026-12-05T21:49:38 | 2026-12-05T22:20:36 |
| yolov8s  |       0.75 | finished | 2026-12-05T22:20:36 | 2026-12-05T22:31:35 |
| yolo26s  |       0.75 | finished | 2026-12-05T22:31:35 | 2026-12-05T22:42:50 |
| dfine_s  |       0.75 | failed   | 2026-12-05T22:42:50 | 2026-12-05T22:43:04 |
| rfdetr_s |       0.75 | finished | 2026-12-05T22:43:04 | 2026-12-05T23:04:31 |
| dfine_s  |       1    | finished | 2026-12-06T09:54:59 | 2026-12-06T10:33:41 |
| dfine_s  |       0.1  | finished | 2026-12-06T10:34:52 | 2026-12-06T10:52:25 |
| dfine_s  |       0.25 | finished | 2026-12-06T10:52:25 | 2026-12-06T11:09:30 |
| dfine_s  |       0.5  | finished | 2026-12-06T11:09:30 | 2026-12-06T11:32:37 |
| dfine_s  |       0.75 | finished | 2026-12-06T11:32:37 | 2026-12-06T12:01:17 |

## Protocol freeze

Frozen at 2026-12-04T15:04:08 (before any test-set evaluation); see results/wheat/protocol_freeze.json.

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
  * D-FINE's warm-ups are scaled by the data fraction (LR round(500 f) iterations, EMA round(1000 f) updates). This rule was adopted after the first RQ3 test results had been seen. With the official iteration-based values, D-FINE reached 0.0-0.5 mAP@50:95 on Cotton at 10-50%, because the LR was still near zero when early stopping ended training. The scaled rule is the only change: it was fixed once and not tuned, applies to every dataset, and leaves the 100% runs (RQ1, RQ2, RQ4) unchanged. The runs with the official values are kept in archive/dfine_official_warmup.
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
