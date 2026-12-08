# Results summary: INSECT12C (generated 2026-12-06T14:38:56)

All numbers are descriptive results of a single split and a single training seed (SEED=42). No significance tests, confidence intervals or multiple seeds were used (protocol decision).

## Dataset audit and characterization

### dataset_summary

| Characteristic                 | INSECT12C        |
|:-------------------------------|:-----------------|
| Images                         | 1800             |
| Annotated objects              | 2757             |
| Classes                        | 12               |
| Objects per image (mean / max) | 1.53 / 7         |
| Images without objects         | 0                |
| Images with >1 object          | 569 (31.6%)      |
| Images with >1 class           | 424              |
| Image size, median (W x H)     | 600 x 800        |
| Image long side (min-max)      | 800-800          |
| Relative box area, median      | 0.0059           |
| Objects per class (min-max)    | 23-836           |
| Imbalance ratio (max/min)      | 36.35            |
| Train / Val / Test images      | 1260 / 180 / 360 |

### class_distribution

| Unnamed: 0                     |   objects |   images | granularity                  | agronomic_role                                      |
|:-------------------------------|----------:|---------:|:-----------------------------|:----------------------------------------------------|
| Euschistus heros (adult)       |       836 |      621 | species, developmental stage | pest (soybean, key)                                 |
| Euschistus heros (nymph)       |       801 |      569 | species, developmental stage | pest (soybean, key)                                 |
| Spodoptera albula              |       238 |      237 | species                      | secondary pest (soybean defoliator)                 |
| Gastropoda                     |       170 |      167 | class (slugs/snails)         | non-insect; occasional pest (no-till seedlings)     |
| Nezara viridula (adult)        |       125 |      120 | species, developmental stage | pest (soybean)                                      |
| Coccinellidae                  |       120 |      117 | family                       | natural enemy (predominantly predatory; not a pest) |
| Anticarsia gemmatalis          |       115 |      115 | species                      | pest (soybean defoliator, key)                      |
| Diabrotica speciosa            |       113 |      110 | species                      | pest (soybean, maize, bean)                         |
| Edessa meditabunda             |       112 |      112 | species                      | secondary pest (soybean)                            |
| Lagria villosa                 |        67 |       67 | species                      | minor/occasional; low economic importance           |
| Rhammatocerus schistocercoides |        37 |       37 | species                      | occasional pest (outbreaks in crops/pastures)       |
| Nezara viridula (nymph)        |        23 |       21 | species, developmental stage | pest (soybean)                                      |
| Total                          |      2757 |     1800 | nan                          | nan                                                 |

### split_images

| split   |   images |   objects |   proportion |
|:--------|---------:|----------:|-------------:|
| train   |     1260 |      1919 |          0.7 |
| val     |      180 |       272 |          0.1 |
| test    |      360 |       566 |          0.2 |

### split_objects_per_class

| Unnamed: 0                     |   train |   val |   test |   test_fraction |
|:-------------------------------|--------:|------:|-------:|----------------:|
| Euschistus heros (adult)       |     583 |    83 |    170 |           0.203 |
| Euschistus heros (nymph)       |     558 |    79 |    164 |           0.205 |
| Diabrotica speciosa            |      78 |    12 |     23 |           0.204 |
| Spodoptera albula              |     166 |    24 |     48 |           0.202 |
| Gastropoda                     |     114 |    16 |     40 |           0.235 |
| Nezara viridula (adult)        |      88 |    12 |     25 |           0.2   |
| Coccinellidae                  |      83 |    12 |     25 |           0.208 |
| Anticarsia gemmatalis          |      80 |    11 |     24 |           0.209 |
| Edessa meditabunda             |      77 |    11 |     24 |           0.214 |
| Lagria villosa                 |      47 |     7 |     13 |           0.194 |
| Rhammatocerus schistocercoides |      27 |     3 |      7 |           0.189 |
| Nezara viridula (nymph)        |      18 |     2 |      3 |           0.13  |

### box_sizes_at_512

| preprocessing                   |   objects |   min_side_lt4 |   min_side_lt8 |   min_side_lt16 |   pct_lt16 |   median_w |   median_h |   median_area_px2 |   median_relative_area |
|:--------------------------------|----------:|---------------:|---------------:|----------------:|-----------:|-----------:|-----------:|------------------:|-----------------------:|
| letterbox (YOLO)                |      2757 |              0 |              2 |             175 |       6.35 |       34.6 |       33.3 |            1150.6 |                0.00585 |
| square resize (D-FINE, RF-DETR) |      2757 |              0 |              1 |             136 |       4.93 |       43.5 |       35.2 |            1534.1 |                0.00585 |
| original resolution             |      2757 |              0 |              0 |               7 |       0.25 |       54   |       52   |            2809   |                0.00585 |

### train_subsets

|   nominal |   effective |   images |   objects |   classes |   E. heros (A) |   E. heros (N) |   D. speciosa |   S. albula |   Gastropoda |   N. viridula (A) |   Coccinellidae |   A. gemmatalis |   E. meditabunda |   L. villosa |   R. schistocercoides |   N. viridula (N) |
|----------:|------------:|---------:|----------:|----------:|---------------:|---------------:|--------------:|------------:|-------------:|------------------:|----------------:|----------------:|-----------------:|-------------:|----------------------:|------------------:|
|      0.1  |        0.1  |      126 |       179 |        12 |             53 |             49 |             8 |          16 |           11 |                 9 |               9 |               8 |                6 |            5 |                     3 |                 2 |
|      0.25 |        0.25 |      315 |       467 |        12 |            142 |            133 |            21 |          40 |           28 |                22 |              22 |              20 |               17 |           12 |                     6 |                 4 |
|      0.5  |        0.5  |      630 |       963 |        12 |            294 |            274 |            40 |          85 |           58 |                45 |              43 |              40 |               38 |           23 |                    15 |                 8 |
|      0.75 |        0.75 |      945 |      1456 |        12 |            444 |            419 |            59 |         126 |           86 |                68 |              64 |              60 |               59 |           35 |                    20 |                16 |
|      1    |        1    |     1260 |      1919 |        12 |            583 |            558 |            78 |         166 |          114 |                88 |              83 |              80 |               77 |           47 |                    27 |                18 |

## RQ1 - predictive performance (100% training data, test set)

### table_main

| Model     |   mAP@50:95 |   mAP@50 |   mAP@75 |   AR@100 |   Out-of-vocab. preds |
|:----------|------------:|---------:|---------:|---------:|----------------------:|
| YOLOv8-S  |        44.7 |     75.9 |     49.7 |     53.8 |                     0 |
| YOLO26-S  |        46.8 |     79.9 |     51.6 |     57.7 |                     0 |
| D-FINE-S  |        45.8 |     76.3 |     49.5 |     69.3 |                     0 |
| RF-DETR-S |        53.8 |     87.4 |     63.1 |     63.9 |                   113 |

### table_per_class_ap

| Category                       |   Test support |   YOLOv8-S |   YOLO26-S |   D-FINE-S |   RF-DETR-S |
|:-------------------------------|---------------:|-----------:|-----------:|-----------:|------------:|
| Euschistus heros (adult)       |            170 |       37.8 |       41.2 |       41.6 |        49.5 |
| Euschistus heros (nymph)       |            164 |       44.5 |       45.5 |       45.6 |        49   |
| Spodoptera albula              |             48 |       57.3 |       58.2 |       61.6 |        67.2 |
| Gastropoda                     |             40 |       47.5 |       53.1 |       51.2 |        57.9 |
| Coccinellidae                  |             25 |       36.4 |       42.3 |       52.4 |        58.2 |
| Nezara viridula (adult)        |             25 |       45.2 |       40.6 |       54.5 |        55.3 |
| Edessa meditabunda             |             24 |       53.7 |       53.5 |       42.8 |        59.7 |
| Anticarsia gemmatalis          |             24 |       51   |       45.2 |       55.8 |        58   |
| Diabrotica speciosa            |             23 |       30.9 |       33.4 |       32.7 |        38.9 |
| Lagria villosa                 |             13 |       40.5 |       55.6 |       44.7 |        60.3 |
| Rhammatocerus schistocercoides |              7 |       42   |       47   |       43   |        58.8 |
| Nezara viridula (nymph)        |              3 |       49.9 |       46.5 |       23.9 |        32.6 |

### evaluator_equivalence_val

| model     |   native_val_mAP50_95 |   common_val_mAP50_95 |   abs_diff_pp | native_metric                                                                                     |
|:----------|----------------------:|----------------------:|--------------:|:--------------------------------------------------------------------------------------------------|
| YOLOv8-S  |              0.50328  |              0.504763 |   0.148267    | Ultralytics DetMetrics fitness = mAP50-95 (w=[0,0,0,1]); val conf=0.001 iou=0.7, rect val batches |
| YOLO26-S  |              0.47923  |              0.464182 |  -1.50481     | Ultralytics DetMetrics fitness = mAP50-95 (w=[0,0,0,1]); val conf=0.001 iou=0.7, rect val batches |
| D-FINE-S  |              0.504817 |              0.504816 |  -0.000154453 | D-FINE CocoEvaluator (faster-coco-eval) AP@[.50:.95], EMA weights, maxDets 100, 300 top queries   |
| RF-DETR-S |              0.576824 |              0.573595 |  -0.322895    | rfdetr COCOEvalCallback mAP@50:95 (EMA weights), eval_max_dets=100                                |

### table_efficiency

| Model     |   Params (M) |   Forward (ms/img, mean) |   Forward (ms/img, median) |   End-to-end (ms/img, mean) |   End-to-end (ms/img, median) |   Throughput (img/s, e2e, bs=1) |   Throughput (img/s, forward, bs=1) |   Inference peak GPU mem (MB) |   Training peak GPU mem (MB) |   Training time (min) |   Training time per epoch (s) |   Epochs run |   Best epoch |   Optimizer updates |   Physical batch |   Grad. accumulation |
|:----------|-------------:|-------------------------:|---------------------------:|----------------------------:|------------------------------:|--------------------------------:|------------------------------------:|------------------------------:|-----------------------------:|----------------------:|------------------------------:|-------------:|-------------:|--------------------:|-----------------:|---------------------:|
| YOLOv8-S  |        11.14 |                     4.59 |                       4.55 |                        6.13 |                          6.05 |                           163.1 |                               218   |                            66 |                         2162 |                  15.5 |                          11.2 |           83 |           68 |                6557 |               16 |                    1 |
| YOLO26-S  |         9.96 |                     6.9  |                       6.87 |                        8.04 |                          8.01 |                           124.4 |                               144.9 |                           122 |                         2992 |                  16.5 |                          13   |           76 |           61 |                6004 |               16 |                    1 |
| D-FINE-S  |        10.23 |                    17.21 |                      16.82 |                       23.34 |                         22.88 |                            42.8 |                                58.1 |                            98 |                         5240 |                  51.8 |                          38.9 |           80 |           65 |                6240 |               16 |                    1 |
| RF-DETR-S |        31.83 |                    15.72 |                      15.69 |                       18.54 |                         18.45 |                            53.9 |                                63.6 |                           240 |                         2759 |                  48.2 |                          65.7 |           44 |           29 |                3475 |                4 |                    4 |

## RQ2 - object scale

### table_recall50_by_size

| Model     |   Small (T1) (0-0.366%) (n=195) |   Medium (T2) (0.366-0.92%) (n=192) |   Large (T3) (0.92-100%) (n=179) |   All |
|:----------|--------------------------------:|------------------------------------:|---------------------------------:|------:|
| YOLOv8-S  |                            83.6 |                                87.5 |                             92.2 |  87.6 |
| YOLO26-S  |                            86.7 |                                94.8 |                             97.2 |  92.8 |
| D-FINE-S  |                            98.5 |                                99.5 |                             97.2 |  98.4 |
| RF-DETR-S |                            94.4 |                                99   |                             98.3 |  97.2 |

### table_recall75_by_size

| Model     |   Small (T1) (0-0.366%) (n=195) |   Medium (T2) (0.366-0.92%) (n=192) |   Large (T3) (0.92-100%) (n=179) |   All |
|:----------|--------------------------------:|------------------------------------:|---------------------------------:|------:|
| YOLOv8-S  |                            52.3 |                                57.8 |                             70.4 |  59.9 |
| YOLO26-S  |                            54.9 |                                66.1 |                             72.6 |  64.3 |
| D-FINE-S  |                            75.4 |                                76.6 |                             86   |  79.2 |
| RF-DETR-S |                            59.5 |                                78.1 |                             85.5 |  74   |

### table_test_class_by_size

| category                       |   small_q |   medium_q |   large_q |
|:-------------------------------|----------:|-----------:|----------:|
| Anticarsia gemmatalis          |         0 |          3 |        21 |
| Coccinellidae                  |        13 |         10 |         2 |
| Diabrotica speciosa            |         5 |          3 |        15 |
| Edessa meditabunda             |         0 |          7 |        17 |
| Euschistus heros (adult)       |        71 |         68 |        31 |
| Euschistus heros (nymph)       |        97 |         58 |         9 |
| Gastropoda                     |         4 |         17 |        19 |
| Lagria villosa                 |         0 |          8 |         5 |
| Nezara viridula (adult)        |         1 |          5 |        19 |
| Nezara viridula (nymph)        |         1 |          1 |         1 |
| Rhammatocerus schistocercoides |         0 |          1 |         6 |
| Spodoptera albula              |         3 |         11 |        34 |

## RQ3 - data efficiency

### table_mAP50_95

| Model     |   10% |   25% |   50% |   75% |   100% |
|:----------|------:|------:|------:|------:|-------:|
| YOLOv8-S  |  22.5 |  29.6 |  40.2 |  43.3 |   44.7 |
| YOLO26-S  |  18.1 |  33.4 |  41.8 |  42.6 |   46.8 |
| D-FINE-S  |   7.7 |  24.2 |  39.2 |  44.5 |   45.8 |
| RF-DETR-S |  36.1 |  44.5 |  51.4 |  52.6 |   53.8 |

### table_recovered_pct

| Model     |   10% |   25% |   50% |   75% |   100% |
|:----------|------:|------:|------:|------:|-------:|
| YOLOv8-S  |  50.3 |  66.2 |  89.9 |  96.9 |    100 |
| YOLO26-S  |  38.6 |  71.4 |  89.2 |  90.9 |    100 |
| D-FINE-S  |  16.8 |  52.8 |  85.6 |  97.2 |    100 |
| RF-DETR-S |  67.1 |  82.7 |  95.5 |  97.8 |    100 |

### table_ranks

| Model     |   10% |   25% |   50% |   75% |   100% |
|:----------|------:|------:|------:|------:|-------:|
| D-FINE-S  |     4 |     4 |     4 |     2 |      3 |
| RF-DETR-S |     1 |     1 |     1 |     1 |      1 |
| YOLO26-S  |     3 |     2 |     2 |     4 |      2 |
| YOLOv8-S  |     2 |     3 |     3 |     3 |      4 |

### table_epochs_updates

| Model     | 10% epochs (best)   |   10% updates | 25% epochs (best)   |   25% updates | 50% epochs (best)   |   50% updates | 75% epochs (best)   |   75% updates | 100% epochs (best)   |   100% updates |
|:----------|:--------------------|--------------:|:--------------------|--------------:|:--------------------|--------------:|:--------------------|--------------:|:---------------------|---------------:|
| D-FINE-S  | 100 (100)           |           700 | 100 (86)            |          1900 | 100 (99)            |          3900 | 89 (74)             |          5251 | 80 (65)              |           6240 |
| RF-DETR-S | 67 (52)             |           535 | 32 (17)             |           639 | 71 (56)             |          2839 | 43 (28)             |          2579 | 44 (29)              |           3475 |
| YOLO26-S  | 55 (40)             |           440 | 90 (75)             |          1800 | 99 (84)             |          3960 | 80 (65)             |          4800 | 76 (61)              |           6004 |
| YOLOv8-S  | 100 (86)            |           800 | 73 (58)             |          1460 | 86 (71)             |          3440 | 86 (71)             |          5160 | 83 (68)              |           6557 |

## RQ4 - robustness

### table_map_all_conditions

| Model     |   Clean |   Resolution mild (0.75) |   Resolution moderate (0.5) |   Resolution severe (0.25) |   Gaussian mild (1) |   Gaussian moderate (2) |   Gaussian severe (4) |   Brightness mild (0.8) |   Brightness moderate (0.6) |   Brightness severe (0.4) |
|:----------|--------:|-------------------------:|----------------------------:|---------------------------:|--------------------:|------------------------:|----------------------:|------------------------:|----------------------------:|--------------------------:|
| YOLOv8-S  |    44.1 |                     43.7 |                        32   |                       11.6 |                37.9 |                    16.3 |                   3.3 |                    45.1 |                        44.4 |                      42.6 |
| YOLO26-S  |    46.4 |                     44.3 |                        35.7 |                       14.3 |                39.5 |                    18.8 |                   4.4 |                    46.1 |                        46.2 |                      43.8 |
| D-FINE-S  |    43.8 |                     39.4 |                        29.5 |                        9.2 |                35.9 |                    17   |                   2.8 |                    41.7 |                        41.8 |                      40.3 |
| RF-DETR-S |    52.8 |                     51.5 |                        44.8 |                       21.6 |                49.8 |                    30.7 |                   6.4 |                    51   |                        50   |                      48.1 |

### table_drops

| Model     | Perturbation         | Level    |   Param |   Clean mAP |   Degraded mAP |   Abs. drop (pp) |   Rel. drop (%) |
|:----------|:---------------------|:---------|--------:|------------:|---------------:|-----------------:|----------------:|
| YOLOv8-S  | Resolution reduction | mild     |    0.75 |        44.1 |           43.7 |              0.4 |             0.8 |
| YOLOv8-S  | Resolution reduction | moderate |    0.5  |        44.1 |           32   |             12.1 |            27.4 |
| YOLOv8-S  | Resolution reduction | severe   |    0.25 |        44.1 |           11.6 |             32.6 |            73.8 |
| YOLOv8-S  | Gaussian blur        | mild     |    1    |        44.1 |           37.9 |              6.2 |            14.1 |
| YOLOv8-S  | Gaussian blur        | moderate |    2    |        44.1 |           16.3 |             27.9 |            63.1 |
| YOLOv8-S  | Gaussian blur        | severe   |    4    |        44.1 |            3.3 |             40.8 |            92.5 |
| YOLOv8-S  | Brightness reduction | mild     |    0.8  |        44.1 |           45.1 |             -1   |            -2.2 |
| YOLOv8-S  | Brightness reduction | moderate |    0.6  |        44.1 |           44.4 |             -0.2 |            -0.6 |
| YOLOv8-S  | Brightness reduction | severe   |    0.4  |        44.1 |           42.6 |              1.5 |             3.5 |
| YOLO26-S  | Resolution reduction | mild     |    0.75 |        46.4 |           44.3 |              2.1 |             4.5 |
| YOLO26-S  | Resolution reduction | moderate |    0.5  |        46.4 |           35.7 |             10.7 |            23.1 |
| YOLO26-S  | Resolution reduction | severe   |    0.25 |        46.4 |           14.3 |             32   |            69.1 |
| YOLO26-S  | Gaussian blur        | mild     |    1    |        46.4 |           39.5 |              6.9 |            14.8 |
| YOLO26-S  | Gaussian blur        | moderate |    2    |        46.4 |           18.8 |             27.6 |            59.4 |
| YOLO26-S  | Gaussian blur        | severe   |    4    |        46.4 |            4.4 |             42   |            90.6 |
| YOLO26-S  | Brightness reduction | mild     |    0.8  |        46.4 |           46.1 |              0.2 |             0.5 |
| YOLO26-S  | Brightness reduction | moderate |    0.6  |        46.4 |           46.2 |              0.1 |             0.3 |
| YOLO26-S  | Brightness reduction | severe   |    0.4  |        46.4 |           43.8 |              2.5 |             5.5 |
| D-FINE-S  | Resolution reduction | mild     |    0.75 |        43.8 |           39.4 |              4.4 |            10   |
| D-FINE-S  | Resolution reduction | moderate |    0.5  |        43.8 |           29.5 |             14.3 |            32.6 |
| D-FINE-S  | Resolution reduction | severe   |    0.25 |        43.8 |            9.2 |             34.6 |            79   |
| D-FINE-S  | Gaussian blur        | mild     |    1    |        43.8 |           35.9 |              7.9 |            18   |
| D-FINE-S  | Gaussian blur        | moderate |    2    |        43.8 |           17   |             26.8 |            61.2 |
| D-FINE-S  | Gaussian blur        | severe   |    4    |        43.8 |            2.8 |             41   |            93.6 |
| D-FINE-S  | Brightness reduction | mild     |    0.8  |        43.8 |           41.7 |              2.1 |             4.8 |
| D-FINE-S  | Brightness reduction | moderate |    0.6  |        43.8 |           41.8 |              1.9 |             4.4 |
| D-FINE-S  | Brightness reduction | severe   |    0.4  |        43.8 |           40.3 |              3.5 |             8   |
| RF-DETR-S | Resolution reduction | mild     |    0.75 |        52.8 |           51.5 |              1.3 |             2.5 |
| RF-DETR-S | Resolution reduction | moderate |    0.5  |        52.8 |           44.8 |              8   |            15.2 |
| RF-DETR-S | Resolution reduction | severe   |    0.25 |        52.8 |           21.6 |             31.2 |            59   |
| RF-DETR-S | Gaussian blur        | mild     |    1    |        52.8 |           49.8 |              3   |             5.7 |
| RF-DETR-S | Gaussian blur        | moderate |    2    |        52.8 |           30.7 |             22.1 |            41.8 |
| RF-DETR-S | Gaussian blur        | severe   |    4    |        52.8 |            6.4 |             46.4 |            87.9 |
| RF-DETR-S | Brightness reduction | mild     |    0.8  |        52.8 |           51   |              1.8 |             3.4 |
| RF-DETR-S | Brightness reduction | moderate |    0.6  |        52.8 |           50   |              2.8 |             5.3 |
| RF-DETR-S | Brightness reduction | severe   |    0.4  |        52.8 |           48.1 |              4.7 |             8.9 |

### table_mean_drop_by_type

| model     | type                 |   abs_drop_pp |   rel_drop_pct |
|:----------|:---------------------|--------------:|---------------:|
| D-FINE-S  | Brightness reduction |          2.51 |           5.74 |
| D-FINE-S  | Gaussian blur        |         25.23 |          57.62 |
| D-FINE-S  | Resolution reduction |         17.74 |          40.52 |
| RF-DETR-S | Brightness reduction |          3.11 |           5.88 |
| RF-DETR-S | Gaussian blur        |         23.85 |          45.15 |
| RF-DETR-S | Resolution reduction |         13.51 |          25.58 |
| YOLO26-S  | Brightness reduction |          0.96 |           2.07 |
| YOLO26-S  | Gaussian blur        |         25.47 |          54.94 |
| YOLO26-S  | Resolution reduction |         14.95 |          32.24 |
| YOLOv8-S  | Brightness reduction |          0.1  |           0.22 |
| YOLOv8-S  | Gaussian blur        |         24.97 |          56.58 |
| YOLOv8-S  | Resolution reduction |         15.01 |          34.01 |

## Training runs log

| model    |   fraction | status   | start               | end                 |
|:---------|-----------:|:---------|:--------------------|:--------------------|
| yolov8s  |       1    | failed   | 2026-12-04T15:22:13 | 2026-12-04T15:22:26 |
| yolo26s  |       1    | failed   | 2026-12-04T15:22:26 | 2026-12-04T15:22:26 |
| dfine_s  |       1    | failed   | 2026-12-04T15:22:26 | 2026-12-04T15:34:35 |
| yolov8s  |       1    | finished | 2026-12-05T08:30:12 | 2026-12-05T08:46:05 |
| yolo26s  |       1    | finished | 2026-12-05T08:46:05 | 2026-12-05T09:02:48 |
| dfine_s  |       1    | failed   | 2026-12-05T09:02:48 | 2026-12-05T09:15:41 |
| dfine_s  |       1    | finished | 2026-12-05T09:17:23 | 2026-12-05T10:13:01 |
| rfdetr_s |       1    | finished | 2026-12-05T10:13:01 | 2026-12-05T11:01:22 |
| yolov8s  |       0.1  | finished | 2026-12-05T11:03:15 | 2026-12-05T11:08:19 |
| yolo26s  |       0.1  | finished | 2026-12-05T11:08:19 | 2026-12-05T11:11:16 |
| dfine_s  |       0.1  | failed   | 2026-12-05T11:11:16 | 2026-12-05T11:14:29 |
| rfdetr_s |       0.1  | finished | 2026-12-05T11:14:29 | 2026-12-05T11:32:52 |
| yolov8s  |       0.25 | finished | 2026-12-05T11:32:52 | 2026-12-05T11:38:24 |
| yolo26s  |       0.25 | finished | 2026-12-05T11:38:24 | 2026-12-05T11:45:34 |
| dfine_s  |       0.25 | failed   | 2026-12-05T11:45:34 | 2026-12-05T11:47:58 |
| rfdetr_s |       0.25 | finished | 2026-12-05T11:47:58 | 2026-12-05T12:01:15 |
| yolov8s  |       0.5  | finished | 2026-12-05T12:01:15 | 2026-12-05T12:10:48 |
| yolo26s  |       0.5  | finished | 2026-12-05T12:10:48 | 2026-12-05T12:23:01 |
| dfine_s  |       0.5  | failed   | 2026-12-05T12:23:01 | 2026-12-05T12:23:23 |
| rfdetr_s |       0.5  | finished | 2026-12-05T12:23:23 | 2026-12-05T13:08:18 |
| yolov8s  |       0.75 | finished | 2026-12-05T13:08:18 | 2026-12-05T13:21:03 |
| yolo26s  |       0.75 | finished | 2026-12-05T13:21:03 | 2026-12-05T13:34:36 |
| dfine_s  |       0.75 | failed   | 2026-12-05T13:34:36 | 2026-12-05T13:40:52 |
| rfdetr_s |       0.75 | finished | 2026-12-05T13:40:52 | 2026-12-05T14:18:04 |
| dfine_s  |       0.1  | finished | 2026-12-05T14:53:49 | 2026-12-05T15:12:30 |
| dfine_s  |       0.25 | finished | 2026-12-05T15:12:30 | 2026-12-05T15:41:48 |
| dfine_s  |       0.5  | finished | 2026-12-05T15:41:48 | 2026-12-05T16:25:48 |
| dfine_s  |       0.75 | finished | 2026-12-05T16:25:48 | 2026-12-05T17:32:02 |
| dfine_s  |       0.1  | finished | 2026-12-06T12:12:03 | 2026-12-06T12:34:08 |
| dfine_s  |       0.25 | finished | 2026-12-06T12:34:08 | 2026-12-06T13:02:21 |
| dfine_s  |       0.5  | finished | 2026-12-06T13:02:21 | 2026-12-06T13:46:15 |
| dfine_s  |       0.75 | finished | 2026-12-06T13:46:15 | 2026-12-06T14:35:53 |

## Protocol freeze

Frozen at 2026-12-04T13:54:44 (before any test-set evaluation); see results/insect12c/protocol_freeze.json.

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
