# Final Summary

Goal: predict y for 8000 test rows from 32 predictors, with squared-error loss. The training data has
n = 200. All model choices were made by 10-fold cross-validation on the training data only, using one
fixed fold assignment (`10_fold/folds.csv`, seed 314). Script for this final step:
`final/final_compare.R`.

## 1. Pipeline

| Step | Folder / document | Outcome |
|---|---|---|
| Exploration | `exploration/variable_screening.md` | Marginal screening; y has a floor at -1.0924; many predictors have a same-distribution "twin" without signal |
| Folds and baselines | `10_fold/baseline_summary.md` | Fixed 10 folds; linear regression on 32 predictors: CV MSE 0.5713; K-nn (k = 7): 0.6122 |
| Variable selection | `select_x/variable_selection.md`, `select_x/rule_comparison.md` | Forward stepwise, Lasso and forest importance agree on a small core; final set S chosen automatically (forest top 10) |
| GAM | `GAM/gam_summary.md` | Natural-spline additive model + one interaction; post-processing rule chosen here |
| Random forest / bagging | `random_forest/rf_summary.md` | mtry tuned; bagging ≈ forest |
| Boosting | `gbm/gbm_summary.md` | 800 combinations of depth, learning rate, leaf size, trees |
| BART | `BART/bart_summary.md` | Trees and prior k tuned; sigma convergence checked |
| Final comparison | this document | Recommendations A and B and their prediction files |

## 2. Variable set S

**S = {X7, X15, X17, X1, X14, X5, X3, X12, X9, X30}**. These are the top 10 predictors by random forest
permutation importance on all 200 rows. Among the rules (a) "all 32" and (b) "top-m by importance",
this one had the lowest CV MSE. Its ranking was computed inside each training fold, so the selection
itself was cross-validated. Forward stepwise selection and Lasso point to the same core (X7, X15,
X17, X5, X30, X9, X3). The 22 excluded predictors showed no marginal signal, were never or rarely
selected by Lasso, and have near-zero forest importance. Every model below uses only S.

## 3. Post-processing rule (a')+(b)

- **(a')** Predictions for rows with X30 == 0 are set to the minimum of training y (-1.0924). All 7
  training rows with X30 == 0 have exactly this value.
- **(b)** Predictions below the minimum of training y are raised to it.

In CV, both are applied inside every fold, using that training fold's minimum. The rule was chosen in
the GAM analysis: (a')+(b) was never worse than (b) alone in any fold, and the refit-based variant (a)
was weaker. It helps every model class: it reduces CV MSE by about 0.03–0.06 for the GAM, random
forest, gbm and BART. For tree ensembles, (b) almost never triggers and the gain comes from (a').

## 4. Best configuration of each model class

| Class | Configuration | CV MSE (no post-proc.) | CV MSE ((a')+(b)) |
|---|---|---|---|
| Linear regression | 32 predictors | 0.5713 | – |
| K-nn | 32 standardized predictors, k = 7 | 0.6122 | – |
| GAM | ns df 4 for X7, X17, X14, X12, X5 (+ cap indicator); X1 indicator + linear; ns(X15, 8); factors X3, X30, X9 ≠ 0; + ns(X15, 8):X7 | – | 0.2594 |
| Random forest | S, ntree 1000, mtry 9 | 0.3246 | 0.2633 |
| gbm | S, depth 3, λ 0.01, minobs 5, bag 0.5, 1900 trees | 0.3323 | 0.2864 |
| BART | S, 200 trees, k = 1, nskip 1000, ndpost 2000 | – | 0.2860 |

All four flexible models on S improve on the 32-predictor linear baseline by 0.29–0.31 in CV MSE.
Variable selection, nonlinearity and the post-processing rule together roughly halve the error.

## 5. Final comparison (all with (a')+(b), same 10 folds)

The GAM, random forest and gbm results reproduce the earlier documents exactly (0.2594, 0.2633,
0.2864). BART was re-run with the longer chain.

**BART with the longer chain**

| k | CV MSE | SE |
|---|---|---|
| 0.5 | 0.3702 | 0.0469 |
| **1** | **0.2860** | 0.0318 |

k = 0.5 is clearly worse than k = 1 (paired difference +0.0842 ± 0.0331, better in only 2 of 10
folds). The earlier concern that a smaller k might help is therefore resolved: k = 1 is kept. With the
longer chain, k = 1 gives 0.2860 versus 0.2838 with the shorter chain, a difference of about 0.002 that
is Monte Carlo noise.

| sigma, all 200 rows | Kept mean | Lag-1 autocorrelation | First-half mean | Second-half mean | Difference |
|---|---|---|---|---|---|
| k = 0.5 | 0.2537 | 0.8175 | 0.2622 | 0.2451 | -0.0172 |
| k = 1 | 0.3110 | 0.8827 | 0.3356 | 0.2864 | -0.0492 |

![BART sigma trace, longer chain](bart_sigma_trace_long.png)

The longer chain did not fix the mixing. For k = 1 the lag-1 autocorrelation is higher (0.88 vs. 0.79
before). The two halves differ by 0.049, more than before (0.035), because of a long excursion to
about 0.40 around iterations 1200–1700. Convergence of sigma is still not established. BART's CV
results should therefore be read as carrying extra Monte Carlo uncertainty.

**CV MSE and fold-wise MSE**

| Model | CV MSE | SE | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 | F10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GAM  | **0.2594** | 0.0441 | 0.1984 | 0.4365 | 0.5403 | 0.3241 | 0.1060 | 0.1881 | 0.2399 | 0.2206 | 0.0986 | 0.2410 |
| RF   | 0.2633 | 0.0480 | 0.1395 | 0.5245 | 0.4638 | 0.4445 | 0.1433 | 0.2091 | 0.1266 | 0.1788 | 0.1991 | 0.2035 |
| GBM  | 0.2864 | 0.0458 | 0.2023 | 0.5802 | 0.4525 | 0.4199 | 0.1377 | 0.1963 | 0.2225 | 0.2423 | 0.1956 | 0.2143 |
| BART | 0.2860 | 0.0318 | 0.2483 | 0.4184 | 0.4035 | 0.3896 | 0.1306 | 0.2071 | 0.2807 | 0.2393 | 0.3570 | 0.1859 |

**Pairwise paired comparisons** (first model minus second; negative = first is better)

| Comparison | Mean diff | Paired SE | Diff / SE | Folds first better |
|---|---|---|---|---|
| GAM − RF   | -0.0039 | 0.0257 | -0.2 | 5 / 10 |
| GAM − GBM  | -0.0270 | 0.0217 | -1.2 | 7 / 10 |
| GAM − BART | -0.0267 | 0.0319 | -0.8 | 7 / 10 |
| RF − GBM   | -0.0231 | 0.0133 | -1.7 | 5 / 10 |
| RF − BART  | -0.0228 | 0.0293 | -0.8 | 4 / 10 |
| GBM − BART | 0.0003 | 0.0263 | 0.0 | 4 / 10 |

![Fold MSE by model](fold_mse_boxplot.png)

The models form two tiers. GAM and RF are at about 0.26, and GBM and BART at about 0.286. The gap
between the tiers is around 0.023–0.027, but only RF − GBM reaches more than 1.5 paired SE. Within the
tiers the models are indistinguishable: GAM − RF is -0.004 ± 0.026, and GBM − BART is +0.000 ± 0.026.
Different models win different folds. The GAM is best in folds 4, 5, 6 and 9, RF in folds 1, 7 and
8, BART in folds 2, 3 and 10, and gbm in none. The fold-to-fold spread is larger than any difference between models.
BART has the smallest SE (0.032): its errors are the most even across folds, it never has the best
average, and it is clearly weaker in fold 9 (0.357).

## 6. Recommendations

**A = GAM** (`final/final_A.csv`): lowest CV MSE (0.2594).
**B = random forest, mtry 9** (`final/final_B.csv`): lowest CV MSE among the tree models (0.2633),
the other model class.

Reasons:

- **A:** the GAM has the lowest CV MSE and is better than gbm and BART in 7 of 10 folds. Its
  structure (smooth main effects, one X15 × X7 interaction, a floor) matches what the exploration
  showed.
- **B:** the random forest is the best tree model. It beats gbm by 1.7 paired SE, the clearest
  difference in the table, and beats BART by 0.8 paired SE. It needed only two tuning choices, mtry
  and the post-processing taken over from the GAM. Its BART competitor has an unconverged sigma
  chain.
- **Why both:** A and B are statistically tied (-0.004 ± 0.026), but they are different kinds of
  model. Their predictions correlate at 0.920 (0.915 without the 276 X30 == 0 rows). If one structure
  generalizes worse to the remaining test rows, the other is unlikely to fail in the same way.

> **Caution: the GAM went through the most selection steps, so its CV result is the most optimistic.**
> These steps were variable coding (X1, X5, X9), the df grid, the X15 treatment, four candidate
> interactions (checked twice), three post-processing rules, a re-check of the df configuration, and
> the choice between interactions 1 and 2. All were tuned on the same 10 folds. Each choice favours
> what happened to fit these folds, so 0.2594 understates the GAM's true error more than 0.2633
> understates the forest's. The GAM's lead over the random forest (0.004) is much smaller than this
> likely optimism, so the two should be considered equal; A is A only because of its CV number.

## 7. Prediction files

Both models are fit on all 200 rows (`set.seed(314)` for the random forest), and (a')+(b) is applied
with the training minimum -1.0924.

| Check | final_A.csv (GAM) | final_B.csv (RF) |
|---|---|---|
| 8000 rows, columns id and y | yes | yes |
| ids identical to the test set (same order) | yes | yes |
| no missing values | yes | yes |
| no value below -1.0924 | yes | yes |
| all 276 X30 == 0 rows equal -1.0924 | yes | yes |

| | Mean | SD | Min | Max | Rows at -1.0924 |
|---|---|---|---|---|---|
| Training y (200 rows) | -0.0234 | 1.0237 | -1.0924 | 3.9882 | 7 (3.5%) |
| A (GAM) | 0.0277 | 0.8765 | -1.0924 | 2.8857 | 753 (9.4%) |
| B (RF) | 0.0024 | 0.8386 | -1.0924 | 2.8395 | 276 (3.5%) |

Correlation between A and B: 0.9200 (0.9150 excluding the X30 == 0 rows).

Both prediction sets have means close to the training mean (within 0.06) and smaller SDs than y
(0.88 and 0.84 vs. 1.02). This shrinkage is expected for conditional-mean predictions. Neither model
predicts the highest y values (training maximum 3.99 vs. about 2.9). The main structural difference
is at the floor. The random forest places only the 276 X30 == 0 rows at -1.0924, matching the
training share of 3.5%. The GAM clips a further 477 rows, putting 9.4% at the floor. This difference
is where the two files diverge most.

## 8. Later models and new prediction files C and D

Script: `final/candidates.R`. It collects every model from `gam_log/gam_log_summary.md` (log-link
GAMs, gaussian control, X4 variants) and `ensemble/ensemble_summary.md` (simple and nested weighted
averages), together with A and B. Fold MSEs come from `final/oof_predictions.csv`; the two X4
variants are re-run with identical settings.

The candidate rule for a new prediction file is condition (1): CV MSE below A, and either a paired
difference beyond one paired SE or better than A in at least 7 of 10 folds. "avg" is a simple
average; "wavg" is a weighted average with nested choice of w (w = weight of the first model).

| Model | Type | CV MSE | SE | − A: mean diff | Paired SE | Folds better | (1) met |
|---|---|---|---|---|---|---|---|
| avg: gam + rf + gamlog_m2_qp | ensemble | **0.2092** | 0.0404 | -0.0502 | 0.0161 | 8 | yes |
| avg: rf + gamlog_m2_qp | ensemble | 0.2157 | 0.0404 | -0.0437 | 0.0202 | 7 | yes |
| wavg: rf (w) + gamlog_m2_qp | ensemble | 0.2190 | 0.0403 | -0.0404 | 0.0222 | 7 | yes |
| avg: gam + gamlog_m2_qp | ensemble | 0.2191 | 0.0403 | -0.0403 | 0.0159 | 7 | yes |
| avg: gam + bart + gamlog_m2_qp | ensemble | 0.2221 | 0.0368 | -0.0372 | 0.0174 | 9 | yes |
| avg: rf + bart + gamlog_m2_qp | ensemble | 0.2232 | 0.0371 | -0.0362 | 0.0210 | 9 | yes |
| avg: gam + gbm + gamlog_m2_qp | ensemble | 0.2234 | 0.0408 | -0.0360 | 0.0153 | 8 | yes |
| avg: gam + rf | ensemble | 0.2245 | 0.0430 | -0.0349 | 0.0152 | 8 | yes |
| wavg: gam (w) + gamlog_m2_qp | ensemble | 0.2256 | 0.0422 | -0.0337 | 0.0208 | 7 | yes |
| wavg: gam (w) + rf | ensemble | 0.2257 | 0.0428 | -0.0336 | 0.0148 | 8 | yes |
| avg: gam + rf + bart | ensemble | 0.2275 | 0.0388 | -0.0319 | 0.0181 | 7 | yes |
| avg: rf + gbm + gamlog_m2_qp | ensemble | 0.2299 | 0.0420 | -0.0295 | 0.0197 | 8 | yes |
| gamlog_m2_qp | GAM | **0.2317** | 0.0432 | -0.0276 | 0.0311 | 7 | yes |
| gamlog_m2_qp + I(X4 > 0) | GAM | 0.2319 | 0.0433 | -0.0274 | 0.0313 | 7 | yes |
| wavg: bart (w) + gamlog_m2_qp | ensemble | 0.2328 | 0.0401 | -0.0265 | 0.0287 | 7 | yes |
| wavg: gbm (w) + gamlog_m2_qp | ensemble | 0.2329 | 0.0431 | -0.0264 | 0.0268 | 6 | no |
| avg: bart + gamlog_m2_qp | ensemble | 0.2335 | 0.0351 | -0.0258 | 0.0242 | 6 | yes |
| avg: gbm + gamlog_m2_qp | ensemble | 0.2344 | 0.0411 | -0.0250 | 0.0203 | 7 | yes |
| avg: gam + rf + gbm | ensemble | 0.2348 | 0.0437 | -0.0246 | 0.0172 | 7 | yes |
| gamlog_m2_tw | GAM | 0.2353 | 0.0449 | -0.0241 | 0.0337 | 7 | yes |
| avg: gbm + bart + gamlog_m2_qp | ensemble | 0.2396 | 0.0372 | -0.0198 | 0.0207 | 6 | no |
| gamlog_m2_gauss | GAM | 0.2398 | 0.0443 | -0.0195 | 0.0174 | 7 | yes |
| avg: gam + bart | ensemble | 0.2414 | 0.0364 | -0.0179 | 0.0163 | 8 | yes |
| wavg: gam (w) + gbm | ensemble | 0.2433 | 0.0436 | -0.0160 | 0.0101 | 8 | yes |
| avg: gam + gbm | ensemble | 0.2435 | 0.0430 | -0.0158 | 0.0129 | 8 | yes |
| avg: gam + gbm + bart | ensemble | 0.2441 | 0.0386 | -0.0153 | 0.0170 | 7 | yes |
| wavg: gam (w) + bart | ensemble | 0.2443 | 0.0385 | -0.0151 | 0.0142 | 9 | yes |
| gamlog_m1_tw | GAM | 0.2468 | 0.0463 | -0.0126 | 0.0280 | 6 | no |
| avg: rf + bart | ensemble | 0.2481 | 0.0386 | -0.0112 | 0.0250 | 5 | no |
| gamlog_m1_qp | GAM | 0.2492 | 0.0418 | -0.0102 | 0.0268 | 5 | no |
| wavg: rf (w) + bart | ensemble | 0.2522 | 0.0412 | -0.0071 | 0.0258 | 5 | no |
| avg: rf + gbm + bart | ensemble | 0.2551 | 0.0406 | -0.0043 | 0.0229 | 5 | no |
| **A: final GAM** | GAM | 0.2594 | 0.0441 | – | – | – | – |
| wavg: rf (w) + gbm | ensemble | 0.2613 | 0.0474 | +0.0020 | 0.0245 | 5 | no |
| avg: rf + gbm | ensemble | 0.2625 | 0.0466 | +0.0032 | 0.0234 | 5 | no |
| **B: random forest** | tree | 0.2633 | 0.0480 | +0.0039 | 0.0257 | 5 | no |
| random forest + X4 | tree | 0.2677 | 0.0476 | +0.0084 | 0.0256 | 5 | no |
| avg: gbm + bart | ensemble | 0.2721 | 0.0375 | +0.0128 | 0.0235 | 2 | no |
| wavg: gbm (w) + bart | ensemble | 0.2802 | 0.0396 | +0.0209 | 0.0267 | 2 | no |

25 of the 38 alternatives meet condition (1). All of them are log-link GAM versions or ensembles.

- **Ensembles:** they dominate the top of the table. Every ensemble that contains both an additive
  GAM and a tree model beats A by 0.015–0.050.
- **Trees alone:** no tree model meets condition (1). B and the forest with X4 are both slightly
  worse than A.
- **Best ensemble:** avg: gam + rf + gamlog_m2_qp is the only entry whose gain over A exceeds three
  paired SE (0.0502 ± 0.0161, 8 folds).
- **Best single GAM-class model:** gamlog_m2_qp meets condition (1) only through the fold count. Its
  gain of 0.0276 is 0.9 paired SE.

**New prediction files**

- **C = gamlog_m2_qp** (`final/final_C.csv`): the best single GAM-class model (without X4).
- **D = avg: gam + rf + gamlog_m2_qp** (`final/final_D.csv`): the best ensemble.

C and D are different types: a single GAM and an ensemble. No tree model alone met condition (1),
so none is recommended.

Each member is fit on all 200 rows with `set.seed(314)`. gam and rf use the A and B settings (the
refits reproduce `final_A.csv` and `final_B.csv` exactly); gamlog_m2_qp uses the C settings. As in
the CV ensemble, D averages the members' post-processed test predictions and then applies (a').
(a') changed no prediction, and no prediction fell below the minimum.

| Check | final_C.csv | final_D.csv |
|---|---|---|
| 8000 rows, columns id and y | yes | yes |
| ids identical to the test set (same order) | yes | yes |
| no missing values | yes | yes |
| no value below -1.0924 | yes | yes |
| all 276 X30 == 0 rows equal -1.0924 | yes | yes |

| Correlation (all rows / without X30 == 0 rows) | A | B | C |
|---|---|---|---|
| C | 0.9486 / 0.9459 | 0.9240 / 0.9200 | – |
| D | 0.9793 / 0.9780 | 0.9693 / 0.9674 | 0.9814 / 0.9806 |

| | Mean | SD | Min | Max | Rows at -1.0924 |
|---|---|---|---|---|---|
| Training y (200 rows) | -0.0234 | 1.0237 | -1.0924 | 3.9882 | 7 |
| A (GAM) | 0.0277 | 0.8765 | -1.0924 | 2.8857 | 753 |
| B (RF) | 0.0024 | 0.8386 | -1.0924 | 2.8395 | 276 |
| C (gamlog_m2_qp) | -0.0200 | 0.9193 | -1.0924 | 3.5637 | 276 |
| D (average) | 0.0034 | 0.8578 | -1.0924 | 2.8864 | 276 |

C is the most different from A and B (r = 0.95 and 0.92). It has the widest spread (SD 0.92) and the
highest maximum (3.56), the closest to training y on both counts. D is highly correlated with all
three of its members (0.97–0.98). Averaging pulls its maximum back to 2.89 and its SD to 0.86. Like
B and C, D puts only the 276 X30 == 0 rows at the floor.

These CV numbers are optimistic. C and D were selected from 39 entries on the same 10 folds that
also selected their components. D's margin over A is about three paired SE, so it is the more robust
of the two. C's margin rests on winning 7 folds.
