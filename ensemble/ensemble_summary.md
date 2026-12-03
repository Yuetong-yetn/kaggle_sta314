# Ensembles of Out-of-Fold Predictions

## Setup

- Built only from the existing out-of-fold predictions in `final/oof_predictions.csv`; no model was
  retrained. Script: `ensemble/ensemble.R`. No submission file.
- Model pool:
  - gam (final GAM, A)
  - rf (random forest, B)
  - gbm
  - bart
  - gamlog_m2_qp (best log-link GAM, `gam_log/gam_log_summary.md`)
- Post-processing (a')+(b) is applied after averaging: X30 == 0 rows are set to the training-fold
  minimum of y, and lower predictions are raised to it. It changed no prediction in any combination.
  Every component was already post-processed with the same fold minimum, so its average is already
  at or above the floor.
- Simple averages cover all 10 pairs and all 10 triples. CV MSE = mean fold MSE, SE = sd / sqrt(10).
- Weighted averages (pairs only) are w × first + (1 − w) × second, with w ∈ {0, 0.1, …, 1}. For fold
  k, w is the value with the lowest mean fold MSE over the other 9 folds (ties: smallest w; none
  occurred in the output). Fold k's MSE is then computed with that w, which gives the nested CV MSE.

| Single model | CV MSE | SE |
|---|---|---|
| gam | 0.2594 | 0.0441 |
| rf | 0.2633 | 0.0480 |
| gbm | 0.2864 | 0.0458 |
| bart | 0.2860 | 0.0318 |
| **gamlog_m2_qp** | **0.2317** | 0.0432 |

The best single model is gamlog_m2_qp; it is the reference in Section 3.

## 1. Simple averages

| Combination | Models | CV MSE | SE |
|---|---|---|---|
| gam + rf + gamlog_m2_qp | 3 | **0.2092** | 0.0404 |
| rf + gamlog_m2_qp | 2 | 0.2157 | 0.0404 |
| gam + gamlog_m2_qp | 2 | 0.2191 | 0.0403 |
| gam + bart + gamlog_m2_qp | 3 | 0.2221 | 0.0368 |
| rf + bart + gamlog_m2_qp | 3 | 0.2232 | 0.0371 |
| gam + gbm + gamlog_m2_qp | 3 | 0.2234 | 0.0408 |
| gam + rf | 2 | 0.2245 | 0.0430 |
| gam + rf + bart | 3 | 0.2275 | 0.0388 |
| rf + gbm + gamlog_m2_qp | 3 | 0.2299 | 0.0420 |
| bart + gamlog_m2_qp | 2 | 0.2335 | 0.0351 |
| gbm + gamlog_m2_qp | 2 | 0.2344 | 0.0411 |
| gam + rf + gbm | 3 | 0.2348 | 0.0437 |
| gbm + bart + gamlog_m2_qp | 3 | 0.2396 | 0.0372 |
| gam + bart | 2 | 0.2414 | 0.0364 |
| gam + gbm | 2 | 0.2435 | 0.0430 |
| gam + gbm + bart | 3 | 0.2441 | 0.0386 |
| rf + bart | 2 | 0.2481 | 0.0386 |
| rf + gbm + bart | 3 | 0.2551 | 0.0406 |
| rf + gbm | 2 | 0.2625 | 0.0466 |
| gbm + bart | 2 | 0.2721 | 0.0375 |

Averaging helps most when the components are of different types and individually strong.

- **Top of the table:** the best combinations mix the additive GAMs with the random forest. Nine of
  the 11 best contain gamlog_m2_qp.
- **gam + rf:** at 0.2245, lower than either model alone (0.2594, 0.2633). The GAM and the forest
  make different errors.
- **Tree-only combinations** (rf, gbm, bart) gain little: rf + gbm 0.2625 vs. rf 0.2633. gbm and
  bart appear mostly in the lower half of the table.

## 2. Weighted averages (pairs, nested CV)

w is the weight of the first model.

| Combination | Nested CV MSE | SE | Simple average | w chosen in folds 1–10 |
|---|---|---|---|---|
| rf (w) + gamlog_m2_qp | **0.2190** | 0.0403 | 0.2157 | 0.4 0.4 0.4 0.4 0.4 0.4 0.3 0.3 0.4 0.3 |
| gam (w) + gamlog_m2_qp | 0.2256 | 0.0422 | 0.2191 | 0.4 0.4 0.5 0.4 0.4 0.4 0.3 0.3 0.3 0.2 |
| gam (w) + rf | 0.2257 | 0.0428 | 0.2245 | 0.5 0.5 0.5 0.5 0.5 0.5 0.6 0.5 0.5 0.5 |
| bart (w) + gamlog_m2_qp | 0.2328 | 0.0401 | 0.2335 | 0.3 0.2 0.3 0.2 0.2 0.3 0.2 0.2 0.3 0.1 |
| gbm (w) + gamlog_m2_qp | 0.2329 | 0.0431 | 0.2344 | 0.3 0.3 0.3 0.2 0.2 0.2 0.2 0.2 0.2 0.1 |
| gam (w) + gbm | 0.2433 | 0.0436 | 0.2435 | 0.6 0.6 0.7 0.6 0.6 0.6 0.6 0.6 0.6 0.6 |
| gam (w) + bart | 0.2443 | 0.0385 | 0.2414 | 0.6 0.6 0.7 0.6 0.6 0.6 0.6 0.6 0.5 0.6 |
| rf (w) + bart | 0.2522 | 0.0412 | 0.2481 | 0.6 0.7 0.6 0.7 0.6 0.6 0.5 0.6 0.5 0.6 |
| rf (w) + gbm | 0.2613 | 0.0474 | 0.2625 | 0.7 0.7 0.8 0.8 0.8 0.8 0.7 0.7 0.7 0.7 |
| gbm (w) + bart | 0.2802 | 0.0396 | 0.2721 | 0.4 0.7 0.5 0.5 0.5 0.5 0.4 0.3 0.5 0.3 |

Learning the weight does not pay off.

- **Versus the simple average:** the nested weighted average is better for only 4 of the 10 pairs,
  by at most 0.0015. It is worse for the other 6, by up to 0.008 (gbm + bart).
- **Stable weights:** for 9 of the 10 pairs, the chosen w varies by at most 0.3 across folds
  (0.1–0.2 for most), and gives more weight to the better model of the pair (e.g. 0.6–0.7 for gam
  over gbm). gbm + bart is the exception: its w ranges from 0.3 to 0.7, as expected for two models
  with almost equal CV MSE.
- **Why it costs:** the optimal weights are close to 0.5 anyway, so choosing w adds variance without
  a matching gain.

## 3. Top 3 combinations vs. the best single model

The simple and nested weighted results were ranked together. Each difference is combination minus
gamlog_m2_qp (CV MSE 0.2317); negative means the combination is better.

| Rank | Combination | Type | CV MSE | SE | Mean diff | Paired SE | Folds better |
|---|---|---|---|---|---|---|---|
| 1 | gam + rf + gamlog_m2_qp | simple | 0.2092 | 0.0404 | -0.0225 | 0.0235 | 5 / 10 |
| 2 | rf + gamlog_m2_qp | simple | 0.2157 | 0.0404 | -0.0160 | 0.0209 | 4 / 10 |
| 3 | rf (w) + gamlog_m2_qp | weighted (nested) | 0.2190 | 0.0403 | -0.0127 | 0.0145 | 4 / 10 |

| Fold MSE | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 | F10 |
|---|---|---|---|---|---|---|---|---|---|---|
| gamlog_m2_qp | 0.0684 | 0.4215 | 0.3384 | 0.3131 | 0.0590 | 0.1144 | 0.2792 | 0.1929 | 0.1276 | 0.4027 |
| Rank 1 | 0.1046 | 0.4418 | 0.4001 | 0.2855 | 0.0767 | 0.1417 | 0.1775 | 0.1166 | 0.1214 | 0.2259 |
| Rank 2 | 0.0876 | 0.4598 | 0.3802 | 0.2950 | 0.0818 | 0.1424 | 0.1701 | 0.1395 | 0.1448 | 0.2558 |
| Rank 3 | 0.0811 | 0.4500 | 0.3685 | 0.2852 | 0.0742 | 0.1337 | 0.2059 | 0.1497 | 0.1384 | 0.3032 |

**None of the three is reliably better than gamlog_m2_qp alone.** Every mean difference is within
one paired SE, and each combination wins only 4–5 of 10 folds.

- **Where the lower CV MSE comes from:** a few large gains in folds 7, 8 and 10. These are the folds
  where gamlog_m2_qp is weak. In fold 10, for example, it scores 0.403 and the best combination
  0.226.
- **Where the combinations lose:** they are slightly worse in folds 1, 2, 3, 5 and 6, where
  gamlog_m2_qp is strong.
- **What averaging does:** it mainly protects against the log-link model's bad folds; it does not
  improve on it uniformly.

These numbers are also optimistic. The combinations were selected from 30 candidates on the same 10
folds, and gamlog_m2_qp itself was selected on these folds. The nested selection protects only the
weight w, not the choice of the combination.
