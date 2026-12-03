# Baseline Results (10-Fold Cross-Validation)

## Setup

- Data: `data/trainingdata.csv`, n = 200, X1–X32 all treated as numeric.
- Folds: `10_fold/folds.csv` from `10_fold/make_folds.R` (`set.seed(314)`), 10 folds × 20 obs,
  shared by all models.
- CV MSE = mean of the 10 held-out fold MSEs; SE = sd(fold MSEs) / sqrt(10).
- Code: `10_fold/cv_utils.R` (`cv_eval`, `one_se_select`, `write_submission`), `10_fold/baselines.R`.
  No submission files produced.

## Summary

| Model | Tuning | CV MSE | SE |
|---|---|---|---|
| Mean prediction | – | 1.0521 | 0.1287 |
| Linear regression, 32 predictors | – | **0.5713** | 0.0925 |
| K-nn, 32 standardized predictors | k = 7 (min CV) | 0.6122 | 0.0962 |
| K-nn, 32 standardized predictors | k = 36 (1-SE) | 0.7032 | 0.1054 |

Linear regression roughly halves the mean-baseline error and is the reference to beat. K-nn is worse
at either k, but its gap to linear regression at k = 7 (0.04) is well within one SE (about
0.09–0.13), so that ranking is only indicative.

## Per-fold MSE

| Model | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 | F10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Mean | 0.9485 | 1.0007 | 1.8864 | 1.5230 | 1.0889 | 0.7471 | 0.5217 | 0.7299 | 0.8370 | 1.2374 |
| Linear regression | 0.5290 | 0.9991 | 1.0316 | 0.7808 | 0.2823 | 0.3951 | 0.2981 | 0.2031 | 0.5612 | 0.6328 |
| K-nn, k = 7 | 0.4178 | 1.0070 | 1.0546 | 0.9784 | 0.5875 | 0.4010 | 0.2392 | 0.2635 | 0.6174 | 0.5555 |
| K-nn, k = 36 | 0.6377 | 0.7844 | 1.3958 | 1.0358 | 0.6151 | 0.5184 | 0.2568 | 0.3524 | 0.5880 | 0.8480 |

Fold 3 is the hardest for every model. With only 20 observations per fold, fold MSEs vary several-fold
within a model (linear regression: 0.20–1.03), which is the source of the large SEs.

## K-nn details

`caret::knnreg`, Euclidean distance. In each CV iteration, predictors are centered and scaled with the
mean and sd of the 9 training folds only, and the same transform is applied to the held-out fold.
Grid k = 1, ..., 50.

**CV MSE (SE) for every k**

| k | +0 | +1 | +2 | +3 | +4 | +5 | +6 | +7 | +8 | +9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1–10 | 1.1143 (0.1117) | 0.8409 (0.1091) | 0.6979 (0.1014) | 0.6573 (0.0921) | 0.6488 (0.1086) | 0.6160 (0.0978) | **0.6122 (0.0962)** | 0.6138 (0.1019) | 0.6146 (0.1010) | 0.6136 (0.1076) |
| 11–20 | 0.6266 (0.1100) | 0.6269 (0.1054) | 0.6389 (0.1040) | 0.6328 (0.0964) | 0.6342 (0.0986) | 0.6485 (0.1021) | 0.6428 (0.0999) | 0.6399 (0.1011) | 0.6474 (0.0997) | 0.6498 (0.1006) |
| 21–30 | 0.6547 (0.1016) | 0.6533 (0.1035) | 0.6604 (0.1029) | 0.6638 (0.1062) | 0.6688 (0.1085) | 0.6709 (0.1068) | 0.6739 (0.1047) | 0.6796 (0.1044) | 0.6863 (0.1085) | 0.6882 (0.1078) |
| 31–40 | 0.6871 (0.1078) | 0.6890 (0.1071) | 0.6896 (0.1062) | 0.6959 (0.1065) | 0.7005 (0.1059) | **0.7032 (0.1054)** | 0.7102 (0.1072) | 0.7136 (0.1084) | 0.7167 (0.1115) | 0.7202 (0.1130) |
| 41–50 | 0.7174 (0.1121) | 0.7249 (0.1130) | 0.7266 (0.1113) | 0.7343 (0.1124) | 0.7372 (0.1131) | 0.7409 (0.1128) | 0.7446 (0.1121) | 0.7452 (0.1123) | 0.7469 (0.1122) | 0.7503 (0.1124) |

- **Min-CV rule:** k = 7 (0.6122).
- **1-SE rule:** threshold 0.6122 + 0.0962 = 0.7084; the largest (simplest) k within it is **k = 36**
  (0.7032).

The curve is flat for k = 6–10 (0.612–0.616) and then rises steadily, so the 1-SE choice costs about
0.09 in CV MSE. Even the best k trails linear regression: about half of the 32 predictors showed no
marginal relation to y (`exploration/variable_screening.md`), and with standardization they weigh
equally in the distance, which is expected to hurt K-nn.
