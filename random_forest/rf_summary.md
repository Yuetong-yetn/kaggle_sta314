# Random Forest and Bagging on Variable Set S

## Setup

- Variables: S = {X7, X15, X17, X1, X14, X5, X3, X12, X9, X30}, p = 10. X3 (levels 0, 1, 3, 4) and
  X30 (0/1) are factors; the others are numeric.
- `randomForest`, `ntree = 1000`, mtry = 1, ..., 10; **mtry = 10 is bagging**. Fixed 10 folds
  (`10_fold/folds.csv`), `set.seed(314 + k)` before every fit in fold k.
- CV MSE = mean fold MSE, SE = sd / sqrt(10). Script: `random_forest/rf_mtry.R`. No submission file.
- Post-processing, compared with none: **(a')+(b)**, the rule chosen for the final GAM
  (`GAM/gam_summary.md`). (a') sets predictions for X30 == 0 rows to the training-fold minimum of y;
  (b) raises predictions below that minimum to it. Both are applied to the same fitted forests.

## CV MSE by mtry

| mtry | CV MSE (none) | SE | CV MSE ((a')+(b)) | SE | (a')+(b) minus none | Paired SE | Folds better |
|---|---|---|---|---|---|---|---|
| 1 | 0.4467 | 0.0865 | 0.4242 | 0.0758 | -0.0225 | 0.0134 | 6 / 10 |
| 2 | 0.3557 | 0.0782 | 0.3160 | 0.0561 | -0.0397 | 0.0281 | 6 / 10 |
| 3 | 0.3427 | 0.0792 | 0.2943 | 0.0508 | -0.0484 | 0.0369 | 6 / 10 |
| 4 | 0.3328 | 0.0808 | 0.2798 | 0.0493 | -0.0530 | 0.0416 | 6 / 10 |
| 5 | 0.3340 | 0.0832 | 0.2773 | 0.0499 | -0.0567 | 0.0444 | 6 / 10 |
| 6 | 0.3265 | 0.0829 | 0.2695 | 0.0496 | -0.0570 | 0.0456 | 6 / 10 |
| 7 | 0.3253 | 0.0852 | 0.2650 | 0.0476 | -0.0603 | 0.0489 | 6 / 10 |
| 8 | 0.3250 | 0.0843 | 0.2651 | 0.0485 | -0.0598 | 0.0483 | 6 / 10 |
| **9** | **0.3246** | 0.0854 | **0.2633** | 0.0480 | -0.0614 | 0.0496 | 6 / 10 |
| 10 (bagging) | 0.3274 | 0.0859 | 0.2644 | 0.0482 | -0.0630 | 0.0503 | 6 / 10 |

**mtry selection**

| Post-processing | Min-CV mtry | 1-SE threshold | 1-SE mtry (smallest within threshold) |
|---|---|---|---|
| none | 9 (0.3246) | 0.3246 + 0.0854 = 0.4100 | **2** (0.3557) |
| (a')+(b) | 9 (0.2633) | 0.2633 + 0.0480 = 0.3113 | **3** (0.2943) |

CV MSE falls steeply from mtry 1 to 4 and is flat from 6 to 10 (within 0.003 without
post-processing and 0.006 with it), so any mtry >= 6 is practically equivalent. mtry = 1 is clearly
too restrictive. Both rules agree on min-CV mtry = 9, while the 1-SE rule picks a much smaller mtry
(2 or 3) at a cost of about 0.03 in CV MSE, because the per-fold spread is large.

Post-processing lowers CV MSE at every mtry by 0.02–0.06, but each gain is only about 1.2–1.7 paired
SE and comes from 6 of 10 folds (see below).

## Bagging vs. selected mtry (paired; bagging minus selected)

| Post-processing | Comparison | Mean diff | Paired SE | Folds where bagging is better |
|---|---|---|---|---|
| none | vs. mtry 9 (min-CV) | 0.0027 | 0.0010 | 1 / 10 |
| none | vs. mtry 2 (1-SE) | -0.0284 | 0.0194 | 6 / 10 |
| (a')+(b) | vs. mtry 9 (min-CV) | 0.0011 | 0.0010 | 4 / 10 |
| (a')+(b) | vs. mtry 3 (1-SE) | -0.0299 | 0.0139 | 7 / 10 |

Without post-processing, bagging is consistently but only slightly worse than mtry 9 (+0.0027, 2.7
paired SE, better in 1 of 10 folds). With post-processing, the gap shrinks to +0.0011 (1.1 paired SE).
Decorrelating the trees therefore adds almost nothing on these 10 variables. Bagging beats the 1-SE
choices by about 0.03 (1.5–2.2 paired SE), so the 1-SE mtry is too small to be attractive here.

## Fold-wise MSE

**No post-processing**

| mtry | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 | F10 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.3304 | 0.5800 | 1.0282 | 0.7538 | 0.3151 | 0.2552 | 0.1522 | 0.2035 | 0.3572 | 0.4911 |
| 2 | 0.2315 | 0.5593 | 0.9117 | 0.5532 | 0.1784 | 0.2096 | 0.1378 | 0.1734 | 0.2440 | 0.3581 |
| 3 | 0.2034 | 0.5509 | 0.9230 | 0.5198 | 0.1688 | 0.2089 | 0.1351 | 0.1777 | 0.2189 | 0.3204 |
| 4 | 0.1755 | 0.5521 | 0.9308 | 0.4975 | 0.1514 | 0.2154 | 0.1290 | 0.1759 | 0.2085 | 0.2916 |
| 5 | 0.1798 | 0.5637 | 0.9497 | 0.5091 | 0.1494 | 0.2139 | 0.1386 | 0.1679 | 0.1974 | 0.2707 |
| 6 | 0.1712 | 0.5757 | 0.9379 | 0.4853 | 0.1464 | 0.2136 | 0.1358 | 0.1692 | 0.1838 | 0.2458 |
| 7 | 0.1594 | 0.5675 | 0.9750 | 0.4490 | 0.1479 | 0.2127 | 0.1283 | 0.1784 | 0.1900 | 0.2448 |
| 8 | 0.1517 | 0.5753 | 0.9559 | 0.4664 | 0.1488 | 0.2157 | 0.1278 | 0.1820 | 0.1934 | 0.2329 |
| 9 | 0.1598 | 0.5820 | 0.9685 | 0.4516 | 0.1433 | 0.2162 | 0.1266 | 0.1788 | 0.1991 | 0.2204 |
| 10 | 0.1586 | 0.5922 | 0.9734 | 0.4516 | 0.1447 | 0.2180 | 0.1284 | 0.1813 | 0.2026 | 0.2229 |

**(a')+(b)**

| mtry | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 | F10 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.3172 | 0.5408 | 0.8902 | 0.7444 | 0.3151 | 0.2478 | 0.1522 | 0.2035 | 0.3572 | 0.4734 |
| 2 | 0.2126 | 0.5050 | 0.6237 | 0.5440 | 0.1784 | 0.2011 | 0.1378 | 0.1734 | 0.2440 | 0.3402 |
| 3 | 0.1845 | 0.4986 | 0.5457 | 0.5086 | 0.1688 | 0.2006 | 0.1351 | 0.1777 | 0.2189 | 0.3046 |
| 4 | 0.1553 | 0.5005 | 0.5057 | 0.4868 | 0.1514 | 0.2067 | 0.1290 | 0.1759 | 0.2085 | 0.2778 |
| 5 | 0.1580 | 0.5077 | 0.4966 | 0.4978 | 0.1494 | 0.2053 | 0.1386 | 0.1679 | 0.1974 | 0.2544 |
| 6 | 0.1466 | 0.5255 | 0.4734 | 0.4778 | 0.1464 | 0.2055 | 0.1358 | 0.1692 | 0.1838 | 0.2310 |
| 7 | 0.1407 | 0.5154 | 0.4766 | 0.4397 | 0.1479 | 0.2041 | 0.1283 | 0.1784 | 0.1900 | 0.2292 |
| 8 | 0.1318 | 0.5252 | 0.4634 | 0.4561 | 0.1488 | 0.2077 | 0.1278 | 0.1820 | 0.1934 | 0.2152 |
| 9 | 0.1395 | 0.5245 | 0.4638 | 0.4445 | 0.1433 | 0.2091 | 0.1266 | 0.1788 | 0.1991 | 0.2035 |
| 10 | 0.1374 | 0.5326 | 0.4611 | 0.4426 | 0.1447 | 0.2180 | 0.1284 | 0.1813 | 0.2026 | 0.2029 |

In every fold, (a')+(b) changed exactly the 7 predictions for X30 == 0 rows. Clipping (b) never
triggers, because a forest prediction is an average of training y values and cannot fall below their
minimum. The improvement therefore comes entirely from (a'), in the six folds that contain X30 == 0
rows (F1, F2, F3 with two rows, F4, F6, F10). Folds 5, 7, 8 and 9 are identical. Most of the gain sits
in fold 3, which drops from 0.94–0.97 to 0.46–0.47 for mtry >= 6, so the forest alone predicts these
rows well above the floor. Because the gain rests mainly on the two X30 == 0 rows in one fold, its
paired SE is large.

## Comparison with earlier models

| Model | CV MSE | SE |
|---|---|---|
| Random forest, S, mtry 9, no post-processing | 0.3246 | 0.0854 |
| Random forest, S, mtry 9, (a')+(b) | 0.2633 | 0.0480 |
| Bagging, S, (a')+(b) | 0.2644 | 0.0482 |
| Final GAM, (a')+(b) (`GAM/gam_summary.md`) | 0.2594 | 0.0441 |
| Random forest, S, top-10 rule, ntree 500, default mtry, numeric X3/X30 (`select_x`) | 0.3442 | 0.0843 |
| Linear regression, 32 predictors (`10_fold`) | 0.5713 | 0.0925 |

With mtry 3, this forest (0.3427) matches the earlier `select_x` forest on the same variables
(0.3442), so coding X3 and X30 as factors changes little; tuning mtry upward is what helps (0.3246).
With the same post-processing, the tuned forest (0.2633) and the final GAM (0.2594) are within 0.004
of each other, far below one SE. They are equally good by CV. The GAM's number is also the more
optimistic of the two, because more choices were tuned on these folds.
