# Results summary: Cotton Insect Image Dataset (generated 2026-12-06T15:28:42)

All numbers are descriptive results of a single split and a single training seed (SEED=42). No significance tests, confidence intervals or multiple seeds were used (protocol decision).

## Dataset audit and characterization

### dataset_summary

| Characteristic                 | Cotton Insect Image Dataset   |
|:-------------------------------|:------------------------------|
| Images                         | 414                           |
| Annotated objects              | 414                           |
| Classes                        | 19                            |
| Objects per image (mean / max) | 1.00 / 1                      |
| Images without objects         | 0                             |
| Images with >1 object          | 0 (0.0%)                      |
| Images with >1 class           | 0                             |
| Image size, median (W x H)     | 1024 x 768                    |
| Image long side (min-max)      | 225-1118                      |
| Relative box area, median      | 0.3395                        |
| Objects per class (min-max)    | 6-25                          |
| Imbalance ratio (max/min)      | 4.17                          |
| Train / Val / Test images      | 289 / 42 / 83                 |

### class_distribution

| Unnamed: 0                       |   objects |   images | granularity                  | agronomic_role                    |
|:---------------------------------|----------:|---------:|:-----------------------------|:----------------------------------|
| Agriotes spp.                    |        25 |       25 | genus                        | pest (wireworms)                  |
| Anthonomus grandis (adult)       |        25 |       25 | species, developmental stage | pest (cotton boll weevil, key)    |
| Miridae                          |        25 |       25 | family                       | pest (plant bugs)                 |
| Spodoptera littoralis (adult)    |        25 |       25 | species, developmental stage | pest (cotton leafworm)            |
| Tetranychus urticae              |        25 |       25 | species                      | pest (spider mite; not an insect) |
| Thrips tabaci                    |        25 |       25 | species                      | pest                              |
| Bemisia tabaci                   |        25 |       25 | species                      | pest (whitefly)                   |
| Helicoverpa armigera (adult)     |        25 |       25 | species, developmental stage | pest (cotton bollworm, key)       |
| Earias insulana (adult)          |        25 |       25 | species, developmental stage | pest (spiny bollworm)             |
| Coccinellidae                    |        25 |       25 | family                       | natural enemy (lady beetles)      |
| Chrysopidae                      |        25 |       25 | family                       | natural enemy (lacewings)         |
| Helicoverpa armigera (larva)     |        25 |       25 | species, developmental stage | pest (cotton bollworm, key)       |
| Spodoptera littoralis (larva)    |        25 |       25 | species, developmental stage | pest (cotton leafworm)            |
| Nabidae                          |        25 |       25 | family                       | natural enemy (damsel bugs)       |
| Aphididae                        |        24 |       24 | family                       | pest (aphids)                     |
| Pectinophora gossypiella (adult) |        14 |       14 | species, developmental stage | pest (pink bollworm, key)         |
| Earias insulana (larva)          |        12 |       12 | species, developmental stage | pest (spiny bollworm)             |
| Anthonomus grandis (larva)       |         8 |        8 | species, developmental stage | pest (cotton boll weevil, key)    |
| Pectinophora gossypiella (larva) |         6 |        6 | species, developmental stage | pest (pink bollworm, key)         |
| Total                            |       414 |      414 | nan                          | nan                               |

### split_images

| split   |   images |   objects |   proportion |
|:--------|---------:|----------:|-------------:|
| train   |      289 |       289 |       0.6981 |
| val     |       42 |        42 |       0.1014 |
| test    |       83 |        83 |       0.2005 |

### split_objects_per_class

| Unnamed: 0                       |   train |   val |   test |   test_fraction |
|:---------------------------------|--------:|------:|-------:|----------------:|
| Agriotes spp.                    |      17 |     3 |      5 |           0.2   |
| Anthonomus grandis (adult)       |      18 |     2 |      5 |           0.2   |
| Miridae                          |      17 |     3 |      5 |           0.2   |
| Pectinophora gossypiella (adult) |      10 |     1 |      3 |           0.214 |
| Spodoptera littoralis (adult)    |      18 |     2 |      5 |           0.2   |
| Tetranychus urticae              |      17 |     3 |      5 |           0.2   |
| Thrips tabaci                    |      17 |     3 |      5 |           0.2   |
| Aphididae                        |      17 |     2 |      5 |           0.208 |
| Bemisia tabaci                   |      18 |     2 |      5 |           0.2   |
| Earias insulana (adult)          |      18 |     2 |      5 |           0.2   |
| Helicoverpa armigera (adult)     |      17 |     3 |      5 |           0.2   |
| Chrysopidae                      |      18 |     2 |      5 |           0.2   |
| Coccinellidae                    |      17 |     3 |      5 |           0.2   |
| Nabidae                          |      17 |     3 |      5 |           0.2   |
| Anthonomus grandis (larva)       |       5 |     1 |      2 |           0.25  |
| Pectinophora gossypiella (larva) |       4 |     1 |      1 |           0.167 |
| Spodoptera littoralis (larva)    |      18 |     2 |      5 |           0.2   |
| Earias insulana (larva)          |       9 |     1 |      2 |           0.167 |
| Helicoverpa armigera (larva)     |      17 |     3 |      5 |           0.2   |

### original_vs_protocol_split

| original_split   |   train |   val |   test |
|:-----------------|--------:|------:|-------:|
| train            |     205 |    27 |     57 |
| val              |      63 |     8 |     12 |
| test             |      21 |     7 |     14 |

### box_sizes_at_512

| preprocessing                   |   objects |   min_side_lt4 |   min_side_lt8 |   min_side_lt16 |   pct_lt16 |   median_w |   median_h |   median_area_px2 |   median_relative_area |
|:--------------------------------|----------:|---------------:|---------------:|----------------:|-----------:|-----------:|-----------:|------------------:|-----------------------:|
| letterbox (YOLO)                |       414 |              0 |              0 |               0 |          0 |      267.8 |      244.8 |           66841.8 |                0.33946 |
| square resize (D-FINE, RF-DETR) |       414 |              0 |              0 |               0 |          0 |      286.1 |      309.9 |           88987.4 |                0.33946 |
| original resolution             |       414 |              0 |              0 |               0 |          0 |      459.5 |      430   |          199860   |                0.33946 |

### train_subsets

|   nominal |   effective |   images |   objects |   classes |   Agriotes spp. |   A. grandis (A) |   Miridae |   P. gossypiella (A) |   S. littoralis (A) |   T. urticae |   T. tabaci |   Aphididae |   B. tabaci |   E. insulana (A) |   H. armigera (A) |   Chrysopidae |   Coccinellidae |   Nabidae |   A. grandis (L) |   P. gossypiella (L) |   S. littoralis (L) |   E. insulana (L) |   H. armigera (L) |
|----------:|------------:|---------:|----------:|----------:|----------------:|-----------------:|----------:|---------------------:|--------------------:|-------------:|------------:|------------:|------------:|------------------:|------------------:|--------------:|----------------:|----------:|-----------------:|---------------------:|--------------------:|------------------:|------------------:|
|      0.1  |      0.1003 |       29 |        29 |        19 |               1 |                2 |         1 |                    1 |                   2 |            2 |           1 |           2 |           2 |                 2 |                 2 |             2 |               2 |         1 |                1 |                    1 |                   1 |                 1 |                 2 |
|      0.25 |      0.2491 |       72 |        72 |        19 |               3 |                5 |         4 |                    2 |                   5 |            5 |           4 |           5 |           5 |                 5 |                 4 |             5 |               4 |         3 |                1 |                    2 |                   3 |                 2 |                 5 |
|      0.5  |      0.5017 |      145 |       145 |        19 |               9 |                9 |         8 |                    4 |                   9 |           10 |           8 |           9 |           9 |                10 |                 8 |             9 |               8 |         9 |                2 |                    3 |                   8 |                 4 |                 9 |
|      0.75 |      0.7509 |      217 |       217 |        19 |              13 |               14 |        13 |                    6 |                  14 |           14 |          12 |          13 |          14 |                14 |                12 |            15 |              12 |        13 |                3 |                    4 |                  13 |                 5 |                13 |
|      1    |      1      |      289 |       289 |        19 |              17 |               18 |        17 |                   10 |                  18 |           17 |          17 |          17 |          18 |                18 |                17 |            18 |              17 |        17 |                5 |                    4 |                  18 |                 9 |                17 |

## RQ1 - predictive performance (100% training data, test set)

### table_main

| Model     |   mAP@50:95 |   mAP@50 |   mAP@75 |   AR@100 |   Out-of-vocab. preds |
|:----------|------------:|---------:|---------:|---------:|----------------------:|
| YOLOv8-S  |        31.2 |     47   |     35.5 |     39.7 |                     0 |
| YOLO26-S  |        35.9 |     56.5 |     41.1 |     55.5 |                     0 |
| D-FINE-S  |        53.2 |     72.6 |     64.8 |     78.1 |                     0 |
| RF-DETR-S |        68.1 |     89.1 |     81   |     80.4 |                   195 |

### table_per_class_ap

| Category                         |   Test support |   YOLOv8-S |   YOLO26-S |   D-FINE-S |   RF-DETR-S |
|:---------------------------------|---------------:|-----------:|-----------:|-----------:|------------:|
| Agriotes spp.                    |              5 |       27.3 |       28.8 |       45.2 |        72.5 |
| Anthonomus grandis (adult)       |              5 |       51.8 |       58.1 |       80.9 |        79.6 |
| Miridae                          |              5 |       32.1 |       54.9 |       43   |        77.4 |
| Spodoptera littoralis (adult)    |              5 |       36.6 |       52.5 |       46.5 |        68.3 |
| Tetranychus urticae              |              5 |       30.6 |        7.7 |       49.4 |        64.9 |
| Thrips tabaci                    |              5 |       10.8 |       24.6 |       71.5 |        71.7 |
| Aphididae                        |              5 |        8.8 |       14.3 |       18.3 |        44   |
| Earias insulana (adult)          |              5 |       37.5 |       26.6 |       28.7 |        61.7 |
| Bemisia tabaci                   |              5 |       45.7 |       56.3 |       73.5 |        78.2 |
| Helicoverpa armigera (adult)     |              5 |       49.8 |        1.8 |       58.4 |        71.5 |
| Chrysopidae                      |              5 |       38.9 |       49   |       75.3 |        80.7 |
| Helicoverpa armigera (larva)     |              5 |       23.8 |       19.6 |       53.8 |        45.1 |
| Coccinellidae                    |              5 |       64.7 |       59.8 |       53.7 |        60.7 |
| Nabidae                          |              5 |       29.7 |       54.8 |       66.3 |        85.5 |
| Spodoptera littoralis (larva)    |              5 |       24.6 |       39.4 |       67.1 |        78.1 |
| Pectinophora gossypiella (adult) |              3 |        0   |        0.8 |        2.7 |        47.6 |
| Anthonomus grandis (larva)       |              2 |       40.3 |       12.6 |       45.4 |        65.3 |
| Earias insulana (larva)          |              2 |       40.4 |       50   |       60.3 |        70.3 |
| Pectinophora gossypiella (larva) |              1 |        0   |       70   |       70   |        70.3 |

### evaluator_equivalence_val

| model     |   native_val_mAP50_95 |   common_val_mAP50_95 |   abs_diff_pp | native_metric                                                                                     |
|:----------|----------------------:|----------------------:|--------------:|:--------------------------------------------------------------------------------------------------|
| YOLOv8-S  |              0.5312   |              0.463508 |     -6.76922  | Ultralytics DetMetrics fitness = mAP50-95 (w=[0,0,0,1]); val conf=0.001 iou=0.7, rect val batches |
| YOLO26-S  |              0.48629  |              0.506823 |      2.05325  | Ultralytics DetMetrics fitness = mAP50-95 (w=[0,0,0,1]); val conf=0.001 iou=0.7, rect val batches |
| D-FINE-S  |              0.61993  |              0.622784 |      0.285364 | D-FINE CocoEvaluator (faster-coco-eval) AP@[.50:.95], EMA weights, maxDets 100, 300 top queries   |
| RF-DETR-S |              0.682683 |              0.687586 |      0.490257 | rfdetr COCOEvalCallback mAP@50:95 (EMA weights), eval_max_dets=100                                |

### table_efficiency

| Model     |   Params (M) |   Forward (ms/img, mean) |   Forward (ms/img, median) |   End-to-end (ms/img, mean) |   End-to-end (ms/img, median) |   Throughput (img/s, e2e, bs=1) |   Throughput (img/s, forward, bs=1) |   Inference peak GPU mem (MB) |   Training peak GPU mem (MB) |   Training time (min) |   Training time per epoch (s) |   Epochs run |   Best epoch |   Optimizer updates |   Physical batch |   Grad. accumulation |
|:----------|-------------:|-------------------------:|---------------------------:|----------------------------:|------------------------------:|--------------------------------:|------------------------------------:|------------------------------:|-----------------------------:|----------------------:|------------------------------:|-------------:|-------------:|--------------------:|-----------------:|---------------------:|
| YOLOv8-S  |        11.14 |                     4.55 |                       4.55 |                        6.02 |                          6.02 |                           166.1 |                               219.7 |                            66 |                         2164 |                   6.6 |                           3.9 |          100 |           91 |                1900 |               16 |                    1 |
| YOLO26-S  |         9.96 |                     6.8  |                       6.78 |                        7.88 |                          7.86 |                           126.9 |                               147.1 |                           109 |                         3014 |                   4.4 |                           4.3 |           62 |           47 |                1178 |               16 |                    1 |
| D-FINE-S  |        10.24 |                    17.53 |                      17.23 |                       23.78 |                         23.67 |                            42.1 |                                57   |                            98 |                         5243 |                  20.7 |                          12.4 |          100 |           90 |                1800 |               16 |                    1 |
| RF-DETR-S |        31.86 |                    15.76 |                      15.74 |                       19.03 |                         19.07 |                            52.6 |                                63.4 |                           225 |                         2762 |                  17.9 |                          23.8 |           45 |           30 |                 854 |                4 |                    4 |

## RQ2 - object scale

### table_recall50_by_size

| Model     |   Small (T1) (0-21.5%) (n=32) |   Medium (T2) (21.5-47.7%) (n=22) |   Large (T3) (47.7-100%) (n=29) |   All |
|:----------|------------------------------:|----------------------------------:|--------------------------------:|------:|
| YOLOv8-S  |                          56.2 |                              77.3 |                            65.5 |  65.1 |
| YOLO26-S  |                          75   |                              95.5 |                            89.7 |  85.5 |
| D-FINE-S  |                          93.8 |                             100   |                           100   |  97.6 |
| RF-DETR-S |                          96.9 |                             100   |                           100   |  98.8 |

### table_recall75_by_size

| Model     |   Small (T1) (0-21.5%) (n=32) |   Medium (T2) (21.5-47.7%) (n=22) |   Large (T3) (47.7-100%) (n=29) |   All |
|:----------|------------------------------:|----------------------------------:|--------------------------------:|------:|
| YOLOv8-S  |                          31.2 |                              54.5 |                            62.1 |  48.2 |
| YOLO26-S  |                          53.1 |                              54.5 |                            82.8 |  63.9 |
| D-FINE-S  |                          81.2 |                              90.9 |                           100   |  90.4 |
| RF-DETR-S |                          87.5 |                              95.5 |                           100   |  94   |

### table_test_class_by_size

| category   |   small_q |   medium_q |   large_q |
|:-----------|----------:|-----------:|----------:|
| class_0    |         1 |          1 |         3 |
| class_1    |         3 |          1 |         1 |
| class_10   |         2 |          0 |         3 |
| class_11   |         0 |          0 |         5 |
| class_12   |         3 |          1 |         1 |
| class_13   |         0 |          0 |         5 |
| class_14   |         2 |          0 |         0 |
| class_15   |         1 |          0 |         0 |
| class_16   |         1 |          3 |         1 |
| class_17   |         0 |          2 |         0 |
| class_18   |         0 |          4 |         1 |
| class_2    |         0 |          4 |         1 |
| class_3    |         2 |          0 |         1 |
| class_4    |         3 |          0 |         2 |
| class_5    |         3 |          0 |         2 |
| class_6    |         2 |          2 |         1 |
| class_7    |         5 |          0 |         0 |
| class_8    |         3 |          1 |         1 |
| class_9    |         1 |          3 |         1 |

## RQ3 - data efficiency

### table_mAP50_95

| Model     |   10% |   25% |   50% |   75% |   100% |
|:----------|------:|------:|------:|------:|-------:|
| YOLOv8-S  |   0.6 |   0.6 |  16.6 |  26.4 |   31.2 |
| YOLO26-S  |   7.1 |  14.4 |  30.6 |  35.8 |   35.9 |
| D-FINE-S  |   0   |   0.7 |  30.6 |  43.7 |   53.2 |
| RF-DETR-S |  20.5 |  30.9 |  52.3 |  57   |   68.1 |

### table_recovered_pct

| Model     |   10% |   25% |   50% |   75% |   100% |
|:----------|------:|------:|------:|------:|-------:|
| YOLOv8-S  |   1.8 |   1.9 |  53.3 |  84.6 |    100 |
| YOLO26-S  |  19.7 |  40.2 |  85.2 |  99.9 |    100 |
| D-FINE-S  |   0   |   1.3 |  57.5 |  82.1 |    100 |
| RF-DETR-S |  30.1 |  45.4 |  76.8 |  83.8 |    100 |

### table_ranks

| Model     |   10% |   25% |   50% |   75% |   100% |
|:----------|------:|------:|------:|------:|-------:|
| D-FINE-S  |     4 |     3 |     3 |     2 |      2 |
| RF-DETR-S |     1 |     1 |     1 |     1 |      1 |
| YOLO26-S  |     2 |     2 |     2 |     3 |      3 |
| YOLOv8-S  |     3 |     4 |     4 |     4 |      4 |

### table_epochs_updates

| Model     | 10% epochs (best)   |   10% updates | 25% epochs (best)   |   25% updates | 50% epochs (best)   |   50% updates | 75% epochs (best)   |   75% updates | 100% epochs (best)   |   100% updates |
|:----------|:--------------------|--------------:|:--------------------|--------------:|:--------------------|--------------:|:--------------------|--------------:|:---------------------|---------------:|
| D-FINE-S  | 22 (7)              |            22 | 39 (24)             |           156 | 100 (88)            |           900 | 100 (88)            |          1300 | 100 (90)             |           1800 |
| RF-DETR-S | 62 (47)             |           309 | 77 (62)             |           384 | 64 (49)             |           639 | 39 (24)             |           545 | 45 (30)              |            854 |
| YOLO26-S  | 91 (76)             |           182 | 60 (45)             |           300 | 81 (66)             |           810 | 91 (76)             |          1274 | 62 (47)              |           1178 |
| YOLOv8-S  | 39 (24)             |            78 | 18 (3)              |            90 | 87 (72)             |           870 | 100 (91)            |          1400 | 100 (91)             |           1900 |

## RQ4 - robustness

### table_map_all_conditions

| Model     |   Clean |   Resolution mild (0.75) |   Resolution moderate (0.5) |   Resolution severe (0.25) |   Gaussian mild (1) |   Gaussian moderate (2) |   Gaussian severe (4) |   Brightness mild (0.8) |   Brightness moderate (0.6) |   Brightness severe (0.4) |
|:----------|--------:|-------------------------:|----------------------------:|---------------------------:|--------------------:|------------------------:|----------------------:|------------------------:|----------------------------:|--------------------------:|
| YOLOv8-S  |    32.4 |                     31.5 |                        26.2 |                       18.2 |                28.9 |                    20.5 |                   7.4 |                    31.7 |                        31.1 |                      30.4 |
| YOLO26-S  |    37.5 |                     29.5 |                        27.9 |                       13.5 |                29   |                    14.8 |                   5.1 |                    37.9 |                        35.2 |                      31.8 |
| D-FINE-S  |    55.1 |                     46.6 |                        43   |                       27.5 |                44   |                    35.2 |                  14.9 |                    54.5 |                        51.2 |                      51.3 |
| RF-DETR-S |    67.3 |                     65.9 |                        60.8 |                       42.2 |                63   |                    51.6 |                  26.3 |                    67.6 |                        67.3 |                      66.6 |

### table_drops

| Model     | Perturbation         | Level    |   Param |   Clean mAP |   Degraded mAP |   Abs. drop (pp) |   Rel. drop (%) |
|:----------|:---------------------|:---------|--------:|------------:|---------------:|-----------------:|----------------:|
| YOLOv8-S  | Resolution reduction | mild     |    0.75 |        32.4 |           31.5 |              0.8 |             2.6 |
| YOLOv8-S  | Resolution reduction | moderate |    0.5  |        32.4 |           26.2 |              6.2 |            19.1 |
| YOLOv8-S  | Resolution reduction | severe   |    0.25 |        32.4 |           18.2 |             14.2 |            43.8 |
| YOLOv8-S  | Gaussian blur        | mild     |    1    |        32.4 |           28.9 |              3.5 |            10.7 |
| YOLOv8-S  | Gaussian blur        | moderate |    2    |        32.4 |           20.5 |             11.9 |            36.8 |
| YOLOv8-S  | Gaussian blur        | severe   |    4    |        32.4 |            7.4 |             25   |            77.2 |
| YOLOv8-S  | Brightness reduction | mild     |    0.8  |        32.4 |           31.7 |              0.7 |             2.1 |
| YOLOv8-S  | Brightness reduction | moderate |    0.6  |        32.4 |           31.1 |              1.2 |             3.8 |
| YOLOv8-S  | Brightness reduction | severe   |    0.4  |        32.4 |           30.4 |              1.9 |             5.9 |
| YOLO26-S  | Resolution reduction | mild     |    0.75 |        37.5 |           29.5 |              8   |            21.4 |
| YOLO26-S  | Resolution reduction | moderate |    0.5  |        37.5 |           27.9 |              9.6 |            25.7 |
| YOLO26-S  | Resolution reduction | severe   |    0.25 |        37.5 |           13.5 |             24   |            64   |
| YOLO26-S  | Gaussian blur        | mild     |    1    |        37.5 |           29   |              8.6 |            22.8 |
| YOLO26-S  | Gaussian blur        | moderate |    2    |        37.5 |           14.8 |             22.7 |            60.6 |
| YOLO26-S  | Gaussian blur        | severe   |    4    |        37.5 |            5.1 |             32.4 |            86.3 |
| YOLO26-S  | Brightness reduction | mild     |    0.8  |        37.5 |           37.9 |             -0.4 |            -1.1 |
| YOLO26-S  | Brightness reduction | moderate |    0.6  |        37.5 |           35.2 |              2.3 |             6.1 |
| YOLO26-S  | Brightness reduction | severe   |    0.4  |        37.5 |           31.8 |              5.7 |            15.3 |
| D-FINE-S  | Resolution reduction | mild     |    0.75 |        55.1 |           46.6 |              8.4 |            15.3 |
| D-FINE-S  | Resolution reduction | moderate |    0.5  |        55.1 |           43   |             12   |            21.8 |
| D-FINE-S  | Resolution reduction | severe   |    0.25 |        55.1 |           27.5 |             27.5 |            50   |
| D-FINE-S  | Gaussian blur        | mild     |    1    |        55.1 |           44   |             11   |            20   |
| D-FINE-S  | Gaussian blur        | moderate |    2    |        55.1 |           35.2 |             19.8 |            36   |
| D-FINE-S  | Gaussian blur        | severe   |    4    |        55.1 |           14.9 |             40.1 |            72.9 |
| D-FINE-S  | Brightness reduction | mild     |    0.8  |        55.1 |           54.5 |              0.6 |             1   |
| D-FINE-S  | Brightness reduction | moderate |    0.6  |        55.1 |           51.2 |              3.8 |             7   |
| D-FINE-S  | Brightness reduction | severe   |    0.4  |        55.1 |           51.3 |              3.7 |             6.7 |
| RF-DETR-S | Resolution reduction | mild     |    0.75 |        67.3 |           65.9 |              1.4 |             2.1 |
| RF-DETR-S | Resolution reduction | moderate |    0.5  |        67.3 |           60.8 |              6.5 |             9.6 |
| RF-DETR-S | Resolution reduction | severe   |    0.25 |        67.3 |           42.2 |             25.1 |            37.3 |
| RF-DETR-S | Gaussian blur        | mild     |    1    |        67.3 |           63   |              4.3 |             6.4 |
| RF-DETR-S | Gaussian blur        | moderate |    2    |        67.3 |           51.6 |             15.7 |            23.4 |
| RF-DETR-S | Gaussian blur        | severe   |    4    |        67.3 |           26.3 |             41   |            61   |
| RF-DETR-S | Brightness reduction | mild     |    0.8  |        67.3 |           67.6 |             -0.3 |            -0.4 |
| RF-DETR-S | Brightness reduction | moderate |    0.6  |        67.3 |           67.3 |              0   |             0   |
| RF-DETR-S | Brightness reduction | severe   |    0.4  |        67.3 |           66.6 |              0.7 |             1   |

### table_mean_drop_by_type

| model     | type                 |   abs_drop_pp |   rel_drop_pct |
|:----------|:---------------------|--------------:|---------------:|
| D-FINE-S  | Brightness reduction |          2.7  |           4.91 |
| D-FINE-S  | Gaussian blur        |         23.66 |          42.98 |
| D-FINE-S  | Resolution reduction |         15.98 |          29.03 |
| RF-DETR-S | Brightness reduction |          0.14 |           0.21 |
| RF-DETR-S | Gaussian blur        |         20.36 |          30.26 |
| RF-DETR-S | Resolution reduction |         10.99 |          16.33 |
| YOLO26-S  | Brightness reduction |          2.54 |           6.78 |
| YOLO26-S  | Gaussian blur        |         21.22 |          56.57 |
| YOLO26-S  | Resolution reduction |         13.9  |          37.06 |
| YOLOv8-S  | Brightness reduction |          1.27 |           3.93 |
| YOLOv8-S  | Gaussian blur        |         13.44 |          41.55 |
| YOLOv8-S  | Resolution reduction |          7.07 |          21.85 |

## Training runs log

| model    |   fraction | status   | start               | end                 |
|:---------|-----------:|:---------|:--------------------|:--------------------|
| yolov8s  |       1    | finished | 2026-12-05T17:35:01 | 2026-12-05T17:41:49 |
| yolo26s  |       1    | finished | 2026-12-05T17:41:49 | 2026-12-05T17:46:22 |
| dfine_s  |       1    | failed   | 2026-12-05T17:46:22 | 2026-12-05T17:46:35 |
| rfdetr_s |       1    | finished | 2026-12-05T17:46:35 | 2026-12-05T18:04:33 |
| yolov8s  |       0.1  | finished | 2026-12-05T18:04:58 | 2026-12-05T18:06:27 |
| yolo26s  |       0.1  | finished | 2026-12-05T18:06:27 | 2026-12-05T18:09:41 |
| dfine_s  |       0.1  | failed   | 2026-12-05T18:09:41 | 2026-12-05T18:09:54 |
| rfdetr_s |       0.1  | finished | 2026-12-05T18:09:54 | 2026-12-05T18:26:01 |
| yolov8s  |       0.25 | finished | 2026-12-05T18:26:01 | 2026-12-05T18:26:44 |
| yolo26s  |       0.25 | finished | 2026-12-05T18:26:44 | 2026-12-05T18:29:10 |
| dfine_s  |       0.25 | failed   | 2026-12-05T18:29:10 | 2026-12-05T18:29:23 |
| rfdetr_s |       0.25 | finished | 2026-12-05T18:29:23 | 2026-12-05T18:46:42 |
| yolov8s  |       0.5  | finished | 2026-12-05T18:46:42 | 2026-12-05T18:50:49 |
| yolo26s  |       0.5  | finished | 2026-12-05T18:50:49 | 2026-12-05T18:54:53 |
| dfine_s  |       0.5  | failed   | 2026-12-05T18:54:53 | 2026-12-05T18:55:06 |
| rfdetr_s |       0.5  | finished | 2026-12-05T18:55:06 | 2026-12-05T19:12:54 |
| yolov8s  |       0.75 | finished | 2026-12-05T19:12:54 | 2026-12-05T19:18:22 |
| yolo26s  |       0.75 | finished | 2026-12-05T19:18:22 | 2026-12-05T19:23:46 |
| dfine_s  |       0.75 | failed   | 2026-12-05T19:23:46 | 2026-12-05T19:24:00 |
| rfdetr_s |       0.75 | finished | 2026-12-05T19:24:00 | 2026-12-05T19:36:44 |
| dfine_s  |       1    | finished | 2026-12-06T08:52:23 | 2026-12-06T09:17:37 |
| dfine_s  |       0.1  | finished | 2026-12-06T09:18:24 | 2026-12-06T09:19:57 |
| dfine_s  |       0.25 | finished | 2026-12-06T09:19:57 | 2026-12-06T09:22:49 |
| dfine_s  |       0.5  | finished | 2026-12-06T09:22:49 | 2026-12-06T09:29:49 |
| dfine_s  |       0.75 | finished | 2026-12-06T09:29:49 | 2026-12-06T09:51:16 |
| dfine_s  |       0.1  | finished | 2026-12-06T14:39:16 | 2026-12-06T14:41:28 |
| dfine_s  |       0.25 | finished | 2026-12-06T14:41:28 | 2026-12-06T14:46:41 |
| dfine_s  |       0.5  | finished | 2026-12-06T14:46:41 | 2026-12-06T15:05:02 |
| dfine_s  |       0.75 | finished | 2026-12-06T15:05:02 | 2026-12-06T15:27:23 |

## Protocol freeze

Frozen at 2026-12-04T13:55:36 (before any test-set evaluation); see results/cotton/protocol_freeze.json.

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
