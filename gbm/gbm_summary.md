# Boosting (gbm) on Variable Set S

## Setup

- Variables: S = {X7, X15, X17, X1, X14, X5, X3, X12, X9, X30}; X3 and X30 are factors, the others
  numeric.
- `gbm`, `distribution = "gaussian"`, `bag.fraction = 0.5`, 5000 trees per fit; predictions for
  B = 100, 200, ..., 5000 from the same fit. Grid: depth d in {1, 2, 3, 4}, learning rate λ in
  {0.005, 0.01}, `n.minobsinnode` in {5, 10}. That gives 16 settings × 50 values of B = 800
  combinations.
- Fixed 10 folds (`10_fold/folds.csv`), `set.seed(314 + k)` before every fit in fold k. CV MSE = mean
  fold MSE, SE = sd / sqrt(10). Script: `gbm/gbm_grid.R`. No submission file.
- Post-processing compared with none: **(a')+(b)** as in the final GAM. (a') sets X30 == 0 rows to
  the training-fold minimum of y; (b) clips predictions below that minimum.
- 1-SE rule: among combinations within min CV MSE + its SE, choose the smallest d, then the smallest
  B × λ, then the larger `n.minobsinnode`, then the lowest CV MSE.

## Selected combinations

| Post-processing | Rule | d | λ | minobs | B | CV MSE | SE |
|---|---|---|---|---|---|---|---|
| none | min-CV | 2 | 0.01 | 5 | 3400 | **0.3272** | 0.0660 |
| none | 1-SE (threshold 0.3932) | 1 | 0.01 | 5 | 1700 | 0.3932 | 0.0884 |
| (a')+(b) | min-CV | 3 | 0.01 | 5 | 1900 | **0.2864** | 0.0458 |
| (a')+(b) | 1-SE (threshold 0.3321) | 1 | 0.005 | 5 | 4800 | 0.3319 | 0.0521 |

**Paired comparisons**

| Comparison | Mean diff | Paired SE | Folds better |
|---|---|---|---|
| none: 1-SE minus min-CV | 0.0660 | 0.0308 | 2 / 10 |
| (a')+(b): 1-SE minus min-CV | 0.0456 | 0.0192 | 3 / 10 |
| (a')+(b) min-CV combination: (a')+(b) minus none | -0.0460 | 0.0394 | 6 / 10 |
| none min-CV combination: (a')+(b) minus none | -0.0385 | 0.0309 | 7 / 10 |

Both 1-SE choices fall back to depth 1 (additive stumps). Each lies just inside its threshold, yet in
paired terms it is clearly worse than the min-CV choice: +0.066 (2.1 paired SE) and +0.046
(2.4 paired SE), winning only 2–3 folds. The marginal SE of the min-CV model is large enough to admit
d = 1, but the paired comparison shows that depth >= 2, i.e. interactions between predictors, matters.
For prediction, the min-CV combinations are the relevant ones.

Post-processing helps by about 0.04–0.05 (1.2 paired SE). The two min-CV combinations are nearly
interchangeable: the (a')+(b)-selected combination scores 0.3323 without post-processing, and the
none-selected combination scores 0.2887 with it. Clipping hardly ever triggers (4–5 validation
predictions in total at the selected combinations), so the gain comes almost entirely from (a').

## Best B within each setting

| d | λ | minobs | Best B (none) | CV MSE | SE | Best B ((a')+(b)) | CV MSE | SE |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.005 | 5  | 5000 | 0.3799 | 0.0808 | 5000 | 0.3305 | 0.0515 |
| 2 | 0.005 | 5  | 4900 | 0.3321 | 0.0713 | 4900 | 0.2894 | 0.0477 |
| 3 | 0.005 | 5  | 5000 | 0.3325 | 0.0697 | 3200 | 0.2880 | 0.0479 |
| 4 | 0.005 | 5  | 5000 | 0.3325 | 0.0689 | 2600 | 0.2875 | 0.0462 |
| 1 | 0.01  | 5  | 4400 | 0.3740 | 0.0730 | 4400 | 0.3276 | 0.0489 |
| 2 | 0.01  | 5  | 3400 | **0.3272** | 0.0660 | 3400 | 0.2887 | 0.0474 |
| 3 | 0.01  | 5  | 3200 | 0.3277 | 0.0663 | 1900 | **0.2864** | 0.0458 |
| 4 | 0.01  | 5  | 3200 | 0.3289 | 0.0636 | 2600 | 0.2877 | 0.0432 |
| 1 | 0.005 | 10 | 4900 | 0.4530 | 0.0935 | 4900 | 0.3643 | 0.0507 |
| 2 | 0.005 | 10 | 4900 | 0.3869 | 0.0772 | 4900 | 0.3201 | 0.0404 |
| 3 | 0.005 | 10 | 4900 | 0.3745 | 0.0721 | 4900 | 0.3138 | 0.0390 |
| 4 | 0.005 | 10 | 4800 | 0.3713 | 0.0714 | 3300 | 0.3114 | 0.0405 |
| 1 | 0.01  | 10 | 2900 | 0.4486 | 0.0914 | 2700 | 0.3612 | 0.0503 |
| 2 | 0.01  | 10 | 3300 | 0.3867 | 0.0719 | 2700 | 0.3241 | 0.0403 |
| 3 | 0.01  | 10 | 3100 | 0.3684 | 0.0674 | 2700 | 0.3106 | 0.0375 |
| 4 | 0.01  | 10 | 1600 | 0.3700 | 0.0742 | 1200 | 0.3088 | 0.0408 |

- **`n.minobsinnode` = 5 beats 10 in every (d, λ) pair**, by 0.04–0.08 without post-processing and
  0.02–0.04 with it. With `bag.fraction` 0.5 each tree sees only about 90 observations, so a minimum
  of 10 per leaf is a coarse constraint.
- **The best d >= 2 beats d = 1 by about 0.04–0.08** for every (λ, minobs) pair; among d = 2, 3, 4
  (minobs 5) the differences are at most 0.003, so depth beyond 2 adds nothing measurable.
- **λ = 0.005 vs. 0.01:** with minobs 5 and d >= 2, both reach the same level (within 0.005), but
  λ = 0.005 needs about 5000 trees and often has its best B at the grid edge (4900–5000). Those
  settings may still improve slightly beyond 5000. The two selected min-CV combinations have
  λ = 0.01 and an interior B, so the edge does not affect the selection.

## CV MSE along B

**No post-processing**

| d | λ | minobs | B = 500 | 1000 | 2000 | 3000 | 4000 | 5000 |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.005 | 5  | 0.5922 | 0.4820 | 0.4196 | 0.3979 | 0.3868 | 0.3799 |
| 2 | 0.005 | 5  | 0.4529 | 0.3907 | 0.3587 | 0.3436 | 0.3380 | 0.3322 |
| 3 | 0.005 | 5  | 0.4263 | 0.3762 | 0.3495 | 0.3370 | 0.3344 | 0.3325 |
| 4 | 0.005 | 5  | 0.4155 | 0.3684 | 0.3459 | 0.3356 | 0.3344 | 0.3325 |
| 1 | 0.01  | 5  | 0.4809 | 0.4175 | 0.3888 | 0.3768 | 0.3761 | 0.3753 |
| 2 | 0.01  | 5  | 0.3882 | 0.3551 | 0.3372 | 0.3287 | 0.3277 | 0.3288 |
| 3 | 0.01  | 5  | 0.3707 | 0.3424 | 0.3328 | 0.3283 | 0.3306 | 0.3309 |
| 4 | 0.01  | 5  | 0.3656 | 0.3419 | 0.3334 | 0.3291 | 0.3300 | 0.3307 |
| 1 | 0.005 | 10 | 0.5915 | 0.4954 | 0.4651 | 0.4574 | 0.4542 | 0.4536 |
| 2 | 0.005 | 10 | 0.4697 | 0.4235 | 0.4050 | 0.3942 | 0.3910 | 0.3873 |
| 3 | 0.005 | 10 | 0.4464 | 0.4064 | 0.3891 | 0.3801 | 0.3775 | 0.3751 |
| 4 | 0.005 | 10 | 0.4351 | 0.3987 | 0.3807 | 0.3744 | 0.3726 | 0.3717 |
| 1 | 0.01  | 10 | 0.4967 | 0.4580 | 0.4506 | 0.4491 | 0.4526 | 0.4563 |
| 2 | 0.01  | 10 | 0.4225 | 0.4025 | 0.3924 | 0.3870 | 0.3887 | 0.3884 |
| 3 | 0.01  | 10 | 0.4089 | 0.3840 | 0.3719 | 0.3684 | 0.3712 | 0.3736 |
| 4 | 0.01  | 10 | 0.3993 | 0.3770 | 0.3716 | 0.3702 | 0.3746 | 0.3763 |

**(a')+(b)**

| d | λ | minobs | B = 500 | 1000 | 2000 | 3000 | 4000 | 5000 |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.005 | 5  | 0.5405 | 0.4294 | 0.3664 | 0.3456 | 0.3365 | 0.3305 |
| 2 | 0.005 | 5  | 0.3927 | 0.3303 | 0.3040 | 0.2952 | 0.2933 | 0.2896 |
| 3 | 0.005 | 5  | 0.3615 | 0.3106 | 0.2942 | 0.2887 | 0.2893 | 0.2892 |
| 4 | 0.005 | 5  | 0.3475 | 0.3029 | 0.2914 | 0.2880 | 0.2893 | 0.2893 |
| 1 | 0.01  | 5  | 0.4295 | 0.3669 | 0.3374 | 0.3301 | 0.3296 | 0.3285 |
| 2 | 0.01  | 5  | 0.3275 | 0.3018 | 0.2926 | 0.2898 | 0.2899 | 0.2914 |
| 3 | 0.01  | 5  | 0.3067 | 0.2892 | 0.2873 | 0.2878 | 0.2910 | 0.2920 |
| 4 | 0.01  | 5  | 0.3023 | 0.2903 | 0.2887 | 0.2880 | 0.2897 | 0.2909 |
| 1 | 0.005 | 10 | 0.5382 | 0.4315 | 0.3873 | 0.3740 | 0.3673 | 0.3645 |
| 2 | 0.005 | 10 | 0.4035 | 0.3485 | 0.3311 | 0.3241 | 0.3232 | 0.3205 |
| 3 | 0.005 | 10 | 0.3775 | 0.3323 | 0.3198 | 0.3158 | 0.3157 | 0.3146 |
| 4 | 0.005 | 10 | 0.3655 | 0.3249 | 0.3143 | 0.3124 | 0.3131 | 0.3134 |
| 1 | 0.01  | 10 | 0.4339 | 0.3825 | 0.3649 | 0.3625 | 0.3643 | 0.3671 |
| 2 | 0.01  | 10 | 0.3510 | 0.3320 | 0.3270 | 0.3252 | 0.3273 | 0.3279 |
| 3 | 0.01  | 10 | 0.3371 | 0.3162 | 0.3119 | 0.3114 | 0.3148 | 0.3183 |
| 4 | 0.01  | 10 | 0.3268 | 0.3103 | 0.3122 | 0.3139 | 0.3184 | 0.3209 |

With λ = 0.01 and d >= 2 the curves flatten after about 2000–3000 trees and then rise slightly; for example,
d = 3 / minobs 5 goes from 0.3283 at B = 3000 to 0.3309 at B = 5000 without post-processing. This is
mild overfitting, and B matters less than d and minobs. With λ = 0.005 the curves are still falling
at 5000 trees for d = 1 and 2.

## Fold-wise MSE of selected combinations

| Combination | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 | F10 |
|---|---|---|---|---|---|---|---|---|---|---|
| none, min-CV | 0.2396 | 0.6011 | 0.7723 | 0.4344 | 0.1293 | 0.2293 | 0.2014 | 0.2382 | 0.1892 | 0.2372 |
| none, 1-SE | 0.2404 | 0.5927 | 1.0866 | 0.5238 | 0.1656 | 0.2624 | 0.2282 | 0.2184 | 0.3060 | 0.3076 |
| (a')+(b), min-CV | 0.2023 | 0.5802 | 0.4525 | 0.4199 | 0.1377 | 0.1963 | 0.2225 | 0.2423 | 0.1956 | 0.2143 |
| (a')+(b), 1-SE | 0.2201 | 0.5563 | 0.6374 | 0.4870 | 0.1635 | 0.2437 | 0.2150 | 0.2383 | 0.2833 | 0.2746 |

The depth-1 (1-SE) models lose mainly in fold 3 (+0.31 without post-processing, +0.18 with it),
followed by folds 4, 9 and 10, where the min-CV models with interactions do much better. Post-processing again cuts fold 3 sharply (0.7723 → 0.4525 for the
min-CV combinations), after which fold 2 becomes the hardest fold (about 0.58).

## Comparison with earlier models

| Model | Post-processing | CV MSE | SE |
|---|---|---|---|
| gbm, d 2, λ 0.01, minobs 5, B 3400 | none | 0.3272 | 0.0660 |
| gbm, d 3, λ 0.01, minobs 5, B 1900 | (a')+(b) | 0.2864 | 0.0458 |
| Random forest, mtry 9 (`random_forest/rf_summary.md`) | none | 0.3246 | 0.0854 |
| Random forest, mtry 9 | (a')+(b) | 0.2633 | 0.0480 |
| Final GAM (`GAM/gam_summary.md`) | (a')+(b) | 0.2594 | 0.0441 |
| Linear regression, 32 predictors (`10_fold`) | none | 0.5713 | 0.0925 |

Without post-processing, tuned gbm (0.3272) and the tuned random forest (0.3246) are equal. With
(a')+(b), gbm (0.2864) trails the random forest (0.2633) and the final GAM (0.2594) by 0.02–0.03,
less than one marginal SE. These models were not compared with paired fold differences here, so the
ranking among them is not established.
