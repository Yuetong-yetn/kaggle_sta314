# BART on Variable Set S

## Setup

- Variables: S = {X7, X15, X17, X1, X14, X5, X3, X12, X9, X30}; X3 and X30 are factors, the others
  numeric.
- `BART::wbart`, `ndpost = 1000`, `nskip = 500`; grid: number of trees in {50, 200}, prior parameter
  k in {1, 2, 3} (smaller k = weaker shrinkage of the leaf values). Predictions are posterior means.
- Fixed 10 folds (`10_fold/folds.csv`), `set.seed(314 + fold)` before every fit (checked to make
  `wbart` reproducible). CV MSE = mean fold MSE, SE = sd / sqrt(10). Script: `BART/bart_grid.R`.
  No submission file.
- Post-processing compared with none: **(a')+(b)** as in the final GAM. (a') sets X30 == 0 rows to
  the training-fold minimum of y; (b) clips predictions below that minimum.
- 1-SE rule: within the threshold, choose fewer trees, then larger k (stronger shrinkage), then lower
  CV MSE.
- Final parameters: min-CV combination under (a')+(b), refit on all 200 rows with `set.seed(314)`
  for the convergence check.

## CV MSE by (trees, k)

| Trees | k | CV MSE (none) | SE | CV MSE ((a')+(b)) | SE | (a')+(b) minus none | Paired SE | Folds better | Predictions changed / clipped |
|---|---|---|---|---|---|---|---|---|---|
| 50  | 1 | 0.3816 | 0.0362 | 0.3462 | 0.0291 | -0.0354 | 0.0192 | 8 / 10 | 16 / 9 |
| 200 | 1 | **0.3095** | 0.0390 | **0.2838** | 0.0335 | -0.0257 | 0.0140 | 8 / 10 | 17 / 10 |
| 50  | 2 | 0.3333 | 0.0557 | 0.3052 | 0.0437 | -0.0280 | 0.0194 | 9 / 10 | 16 / 9 |
| 200 | 2 | 0.3198 | 0.0594 | 0.2926 | 0.0499 | -0.0272 | 0.0160 | 9 / 10 | 18 / 11 |
| 50  | 3 | 0.3371 | 0.0657 | 0.3099 | 0.0507 | -0.0273 | 0.0217 | 9 / 10 | 15 / 8 |
| 200 | 3 | 0.3605 | 0.0699 | 0.3360 | 0.0579 | -0.0245 | 0.0170 | 9 / 10 | 16 / 9 |

("Predictions changed" counts validation predictions altered by (a')+(b), summed over folds; "clipped"
counts those raised by (b) after (a').)

The number of trees and k interact. With 200 trees, weak shrinkage (k = 1) is best and CV MSE rises
as k grows. With 50 trees, k = 1 is worst. Many trees with little shrinkage or few trees with more
shrinkage give similar fits, while k = 1 with only 50 trees is too rough. The best combination sits at
the edge of the k grid (k = 1), so a smaller k might do slightly better.

Unlike the random forest, BART predictions can fall below the floor: (b) clips 8–11 predictions per
combination in addition to the 7 X30 == 0 rows handled by (a'). Post-processing therefore improves
every combination by 0.025–0.035 (1.3–1.8 paired SE), in 8–9 of 10 folds. That is more consistent
than for the forest or gbm.

## Selection

| Post-processing | Rule | Trees | k | CV MSE | SE |
|---|---|---|---|---|---|
| none | min-CV | 200 | 1 | **0.3095** | 0.0390 |
| none | 1-SE (threshold 0.3485) | 50 | 3 | 0.3371 | 0.0657 |
| (a')+(b) | min-CV | 200 | 1 | **0.2838** | 0.0335 |
| (a')+(b) | 1-SE (threshold 0.3173) | 50 | 3 | 0.3099 | 0.0507 |

| Comparison | Mean diff | Paired SE | Folds better |
|---|---|---|---|
| none: 1-SE minus min-CV | 0.0276 | 0.0325 | 5 / 10 |
| (a')+(b): 1-SE minus min-CV | 0.0261 | 0.0262 | 4 / 10 |

Both post-processing settings select the same combinations: 200 trees with k = 1 at min CV, and
50 trees with k = 3 under the 1-SE rule. The 1-SE model costs about 0.027 in CV MSE, but the paired
difference is within one paired SE and the 1-SE model wins 4–5 folds. So the two cannot be separated
reliably. **Final parameters: 200 trees, k = 1, with (a')+(b).**

## Fold-wise MSE

**No post-processing**

| Trees, k | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 | F10 |
|---|---|---|---|---|---|---|---|---|---|---|
| 50, 1  | 0.3173 | 0.4393 | 0.6013 | 0.2602 | 0.2847 | 0.3041 | 0.3510 | 0.2869 | 0.4664 | 0.5046 |
| 200, 1 | 0.2189 | 0.4740 | 0.5338 | 0.3823 | 0.1440 | 0.2504 | 0.2690 | 0.2648 | 0.3487 | 0.2093 |
| 50, 2  | 0.1730 | 0.4936 | 0.7189 | 0.4490 | 0.1325 | 0.2706 | 0.2871 | 0.2397 | 0.3359 | 0.2324 |
| 200, 2 | 0.2033 | 0.5721 | 0.7114 | 0.3880 | 0.1275 | 0.2722 | 0.2346 | 0.1440 | 0.2852 | 0.2595 |
| 50, 3  | 0.2145 | 0.5855 | 0.8057 | 0.4165 | 0.1587 | 0.2238 | 0.2219 | 0.1983 | 0.2820 | 0.2641 |
| 200, 3 | 0.2260 | 0.5940 | 0.8520 | 0.4732 | 0.1787 | 0.2676 | 0.2031 | 0.1494 | 0.3369 | 0.3240 |

**(a')+(b)**

| Trees, k | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 | F10 |
|---|---|---|---|---|---|---|---|---|---|---|
| 50, 1  | 0.3014 | 0.4358 | 0.4121 | 0.2518 | 0.2792 | 0.2161 | 0.3510 | 0.2869 | 0.4656 | 0.4624 |
| 200, 1 | 0.2066 | 0.4626 | 0.3935 | 0.3773 | 0.1440 | 0.1871 | 0.2621 | 0.2648 | 0.3483 | 0.1916 |
| 50, 2  | 0.1536 | 0.4905 | 0.5208 | 0.4475 | 0.1322 | 0.2246 | 0.2788 | 0.2397 | 0.3358 | 0.2286 |
| 200, 2 | 0.1850 | 0.5660 | 0.5491 | 0.3868 | 0.1251 | 0.2134 | 0.2235 | 0.1440 | 0.2824 | 0.2504 |
| 50, 3  | 0.2027 | 0.5824 | 0.5841 | 0.4139 | 0.1582 | 0.2002 | 0.2155 | 0.1983 | 0.2820 | 0.2619 |
| 200, 3 | 0.2167 | 0.5854 | 0.6764 | 0.4710 | 0.1764 | 0.2380 | 0.1926 | 0.1494 | 0.3304 | 0.3237 |

BART's fold MSEs are more even than those of the other models: SE 0.029–0.070 versus about 0.044–0.09
for the random forest, gbm and GAM. Fold 3 is much less extreme. For the min-CV combination it is 0.5338 without
post-processing, compared with about 0.97 for the random forest and 0.77 for gbm. Weak shrinkage
(k = 1) helps most in folds 3 and 10; stronger shrinkage (k = 3) does better in folds 7 and 8. No
single setting dominates every fold.

## Convergence check (all 200 rows, 200 trees, k = 1)

![sigma trace](sigma_trace.png)

| Quantity | Value |
|---|---|
| sigma draws | 1500 (500 burn-in + 1000 kept) |
| Mean of first 50 burn-in draws | 0.4167 |
| Mean of last 100 burn-in draws | 0.3207 |
| Kept draws: mean (sd) | 0.3293 (0.0379) |
| Kept draws: 2.5% – 97.5% | 0.2616 – 0.4105 |
| Mean of kept draws 1–500 / 501–1000 | 0.3124 / 0.3462 |
| Lag-1 autocorrelation of kept draws | 0.7934 |
| Training RMSE of posterior mean fit | 0.2267 |

sigma drops quickly from about 0.6 to the 0.30–0.35 range within the first ~100 iterations, so the
500-draw burn-in removes the initial transient. After burn-in, however, the chain is not clearly
stationary. It wanders slowly between about 0.28 and 0.39, the lag-1 autocorrelation is high (0.79),
and the second half of the kept draws averages 0.035 higher than the first half (0.346 vs. 0.312),
drifting upward over the last ~400 iterations. Mixing is therefore slow, and convergence of sigma is
not fully established with this chain length. The predictions used above are posterior means over
1000 draws and are less sensitive to this slow wandering than sigma itself, but some Monte Carlo
noise in the CV results is likely.

The posterior mean of sigma (0.33) and the training RMSE of the fit (0.23) are both well below the CV
RMSE (sqrt(0.3095) ≈ 0.56). The model fits the training data much more closely than it
predicts new data.

## Comparison with earlier models

| Model | Post-processing | CV MSE | SE |
|---|---|---|---|
| BART, 200 trees, k = 1 | none | 0.3095 | 0.0390 |
| BART, 200 trees, k = 1 | (a')+(b) | 0.2838 | 0.0335 |
| Random forest, mtry 9 (`random_forest/rf_summary.md`) | none | 0.3246 | 0.0854 |
| Random forest, mtry 9 | (a')+(b) | 0.2633 | 0.0480 |
| gbm, min-CV (`gbm/gbm_summary.md`) | none | 0.3272 | 0.0660 |
| gbm, min-CV | (a')+(b) | 0.2864 | 0.0458 |
| Final GAM (`GAM/gam_summary.md`) | (a')+(b) | 0.2594 | 0.0441 |

Without post-processing, BART has the lowest CV MSE of the tree methods (0.3095) and the smallest SE.
With (a')+(b), it (0.2838) is level with gbm (0.2864) and behind the random forest (0.2633) and the
final GAM (0.2594) by 0.02–0.025, less than one marginal SE. The models were not compared with paired
fold differences, so this ranking is not established.
