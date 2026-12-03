# Variable Selection Results

## Setup

- Data: `data/trainingdata.csv`, n = 200, X1–X32 all treated as numeric.
- Outer folds: the fixed 10 folds in `10_fold/folds.csv`. Every method is fit only on the 180-obs
  training part of each fold; fold k uses `set.seed(314 + k)` before inner CV and before any forest.
- CV MSE = mean of fold MSEs; SE = sd / sqrt(10).
- Scripts: `select_x/variable_selection.R` (sections 1–4), `select_x/rule_comparison.R` (section 5).

Methods:

- **Forward stepwise:** `leaps::regsubsets`, sizes 1–32; each size's best model is scored on the
  held-out fold.
- **Lasso:** `glmnet`, `alpha = 1`, `standardize = TRUE`; lambda from inner 10-fold `cv.glmnet`, both
  `lambda.min` and `lambda.1se` reported. "Selected" = non-zero coefficient.
- **Random forest:** all 32 predictors, `ntree = 1000`, default `mtry = 10`; unscaled permutation
  importance (`importance(type = 1, scale = FALSE)`), ranked within each fold (1 = most important).

## 1. Forward stepwise selection

**CV MSE (SE) by model size**

| Size | +0 | +1 | +2 | +3 | +4 | +5 | +6 | +7 |
|---|---|---|---|---|---|---|---|---|
| 1–8 | 0.7760 (0.1245) | 0.6571 (0.0951) | **0.5431 (0.0925)** | 0.5011 (0.0736) | 0.5013 (0.0695) | 0.4884 (0.0706) | **0.4854 (0.0727)** | 0.5022 (0.0756) |
| 9–16 | 0.5204 (0.0810) | 0.5298 (0.0801) | 0.5327 (0.0811) | 0.5323 (0.0804) | 0.5357 (0.0805) | 0.5413 (0.0804) | 0.5466 (0.0816) | 0.5489 (0.0834) |
| 17–24 | 0.5515 (0.0837) | 0.5589 (0.0889) | 0.5562 (0.0884) | 0.5553 (0.0887) | 0.5615 (0.0905) | 0.5616 (0.0921) | 0.5654 (0.0918) | 0.5657 (0.0923) |
| 25–32 | 0.5685 (0.0923) | 0.5677 (0.0932) | 0.5703 (0.0936) | 0.5709 (0.0930) | 0.5708 (0.0923) | 0.5707 (0.0923) | 0.5711 (0.0925) | 0.5713 (0.0925) |

- **Min-CV rule:** size **7** (0.4854).
- **1-SE rule:** threshold 0.4854 + 0.0727 = 0.5581; smallest qualifying size is **3** (0.5431).

Error falls sharply up to 4 variables, bottoms out at 6–7, then creeps up to the full model's 0.5713
(identical to the linear baseline). Beyond about 7 variables, extra predictors add variance rather
than signal.

**Forward path on all 200 observations (first 15 steps)**

| Step | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Added | X7 | X17 | X15 | X30 | X9 | X1 | X5 | X3 | X26 | X25 | X12 | X14 | X10 | X21 | X27 |

Hence the 1-SE model is {X7, X17, X15} and the min-CV model is {X7, X17, X15, X30, X9, X1, X5}.
Within individual folds the variables chosen at a given size may differ from this path.

## 2. Lasso

**Times selected out of 10 folds**

| Variable | lambda.min | lambda.1se |
|---|---|---|
| X5, X7, X15, X17, X30 | 10 | 10 |
| X9  | 10 | 9 |
| X3  | 10 | 0 |
| X26 | 7 | 0 |
| X25 | 6 | 0 |
| X10 | 4 | 0 |
| X12, X19 | 2 | 0 |
| X1, X8, X28 | 1 | 0 |
| X2, X4, X6, X11, X13, X14, X16, X18, X20, X21, X22, X23, X24, X27, X29, X31, X32 | 0 | 0 |

Six variables (X5, X7, X15, X17, X30, X9) survive even the stronger 1-SE penalty in nearly every
fold; X3 is always kept at `lambda.min`. Seventeen predictors are never selected.

**Lambda and number of selected variables per fold**

| Fold | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| lambda.min | 0.05206 | 0.03572 | 0.05151 | 0.05557 | 0.04995 | 0.07044 | 0.07523 | 0.06062 | 0.05223 | 0.06296 |
| # selected | 9 | 14 | 11 | 10 | 10 | 9 | 7 | 8 | 8 | 8 |
| lambda.1se | 0.1203 | 0.1314 | 0.1433 | 0.1546 | 0.1267 | 0.1627 | 0.1584 | 0.1400 | 0.1324 | 0.1454 |
| # selected | 6 | 6 | 6 | 6 | 6 | 5 | 6 | 6 | 6 | 6 |

`lambda.1se` gives a stable 5–6-variable model in every fold, whereas `lambda.min` ranges from 7 to 14
variables, so the extras it admits (e.g. X26, X25, X10) are the less reliable part of the selection.

## 3. Random forest importance

| Variable | Mean importance | Mean rank | Rank range |
|---|---|---|---|
| X7  | 0.3824 | 1.0 | 1–1 |
| X15 | 0.3016 | 2.0 | 2–2 |
| X17 | 0.1377 | 3.3 | 3–5 |
| X1  | 0.1039 | 4.5 | 3–6 |
| X14 | 0.1012 | 4.9 | 4–6 |
| X5  | 0.0952 | 5.5 | 3–7 |
| X3  | 0.0722 | 6.8 | 5–7 |
| X12 | 0.0202 | 8.3 | 8–10 |
| X30 | 0.0137 | 9.4 | 8–11 |
| X9  | 0.0132 | 9.5 | 8–10 |
| X26 | 0.0057 | 12.9 | 9–18 |
| X24 | 0.0051 | 13.6 | 11–19 |
| X27 | 0.0044 | 13.6 | 12–18 |
| X18 | 0.0033 | 15.7 | 11–25 |
| X25 | 0.0023 | 17.7 | 12–26 |
| X31 | 0.0018 | 18.9 | 11–29 |
| X21 | 0.0024 | 19.1 | 11–31 |
| X13 | 0.0006 | 21.4 | 13–30 |
| X29 | 0.0002 | 21.4 | 13–31 |
| X20 | 0.0004 | 21.5 | 14–31 |
| X28 | 0.0004 | 21.6 | 12–32 |
| X4  | 0.0002 | 22.1 | 18–26 |
| X23 | 0.0002 | 23.1 | 19–30 |
| X19 | 0.0002 | 23.4 | 15–31 |
| X22 | -0.0002 | 23.7 | 16–32 |
| X16 | -0.0001 | 24.0 | 19–29 |
| X10 | -0.0001 | 24.2 | 19–28 |
| X11 | -0.0006 | 24.6 | 18–30 |
| X2  | -0.0007 | 25.3 | 15–32 |
| X6  | -0.0013 | 26.7 | 14–32 |
| X32 | -0.0022 | 28.8 | 26–32 |
| X8  | -0.0029 | 29.5 | 22–32 |

The top 10 are stable (every fold ranks them within 1–11), and X7 and X15 dominate. Below rank 10,
importances are near zero and ranks swing widely between folds, i.e. those variables are
indistinguishable from noise for the forest.

## 4. Agreement across methods

- **Selected by all three:** X7, X15, X17, X5, X30, X9 (forward first 7 steps, Lasso `lambda.1se` in
  >= 9/10 folds, forest top 10). X3 is nearly as strong: Lasso `lambda.min` 10/10, forest rank 5–7,
  forward step 8.
- **X14:** never chosen by Lasso and only at forward step 12, yet forest rank 4–6. Consistent with
  r = 0.92 with X7: linear methods treat it as redundant, while the forest spreads importance across
  correlated predictors.
- **X1:** forward step 6 and forest rank 3–6, but Lasso only 1/10.
- **X26, X25:** forward steps 9–10 and Lasso `lambda.min` 7/10 and 6/10, but dropped at `lambda.1se`,
  weak in the forest (mean rank 12.9, 17.7), and without visible marginal pattern in exploration.
- **Never selected by Lasso and outside the forest top 10:** X2, X4, X6, X11, X13, X16, X18, X20, X21,
  X22, X23, X24, X27, X29, X31, X32 — matching the exploration drop list
  (`exploration/variable_screening.md`) except X31, which was kept tentatively there.

## 5. Comparison of selection rules (downstream: random forest)

> Superseded by `select_x/rule_comparison.md` (adds c10 and c12, restricts the automatic choice to
> rules (a) and (b), and adds paired comparisons).

**Setup.** Downstream `randomForest`, `ntree = 500`, default `mtry = max(floor(#vars / 3), 1)`, with
the same seed 314 + k for every rule in fold k. Rules:

- **(a)** all 32 predictors;
- **(b)** top-m by forest importance, m in {4, 6, 8, 10, 12, 14, 16, 20}, ranked inside each fold's
  training part with the section 3 forest (recomputed; reproduces section 3);
- **(c)** fixed sets from section 4: c6 = {X7, X15, X17, X5, X30, X9}; c7 = c6 + X3;
  c9 = c7 + X1, X14.

**Caveat:** the (c) sets were chosen after inspecting results computed on all 200 observations, so the
held-out folds influenced the choice and their CV MSE is optimistically biased. Rules (a) and (b)
select inside each training fold and are unbiased.

**CV MSE by rule**

| Rule | # vars | CV MSE | SE |
|---|---|---|---|
| (a) all 32 | 32 | 0.4253 | 0.0933 |
| (b) top 4  | 4  | 0.4484 | 0.1039 |
| (b) top 6  | 6  | 0.3895 | 0.0895 |
| (b) top 8  | 8  | 0.3832 | 0.0906 |
| (b) top 10 | 10 | **0.3442** | 0.0843 |
| (b) top 12 | 12 | 0.3582 | 0.0822 |
| (b) top 14 | 14 | 0.3790 | 0.0849 |
| (b) top 16 | 16 | 0.3780 | 0.0851 |
| (b) top 20 | 20 | 0.3967 | 0.0884 |
| (c) c6     | 6  | 0.3452 | 0.0805 |
| (c) c7     | 7  | 0.3436 | 0.0821 |
| (c) c9     | 9  | **0.3335** | 0.0783 |

Every rule with m >= 6 beats the forest on all 32 predictors (0.4253), and all forests are well below
the linear baseline (0.5713), so screening out noise predictors pays off. The best rules (b top 10,
c6, c7, c9: 0.3335–0.3452) differ by far less than one SE (~0.08) and cannot be separated with these
data.

**Per-fold MSE**

| Rule | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 | F10 |
|---|---|---|---|---|---|---|---|---|---|---|
| (a) all 32 | 0.2954 | 0.6067 | 1.0773 | 0.7066 | 0.2114 | 0.2612 | 0.1250 | 0.2080 | 0.2933 | 0.4687 |
| (b) top 4  | 0.4376 | 0.6762 | 1.1334 | 0.7931 | 0.3795 | 0.1880 | 0.0707 | 0.2105 | 0.2110 | 0.3843 |
| (b) top 6  | 0.2821 | 0.6915 | 1.0189 | 0.5696 | 0.2361 | 0.2415 | 0.1511 | 0.2087 | 0.1633 | 0.3328 |
| (b) top 8  | 0.2244 | 0.6169 | 1.0460 | 0.5941 | 0.1990 | 0.2415 | 0.1523 | 0.1785 | 0.2252 | 0.3542 |
| (b) top 10 | 0.1874 | 0.5733 | 0.9690 | 0.5055 | 0.1490 | 0.1969 | 0.1381 | 0.1780 | 0.2203 | 0.3240 |
| (b) top 12 | 0.2308 | 0.5622 | 0.9438 | 0.5882 | 0.1607 | 0.2322 | 0.1373 | 0.1725 | 0.2354 | 0.3186 |
| (b) top 14 | 0.2443 | 0.5961 | 0.9764 | 0.6036 | 0.1707 | 0.2610 | 0.1234 | 0.1747 | 0.2750 | 0.3653 |
| (b) top 16 | 0.2370 | 0.5733 | 0.9985 | 0.5836 | 0.1798 | 0.2635 | 0.1300 | 0.1840 | 0.2568 | 0.3731 |
| (b) top 20 | 0.2387 | 0.5613 | 1.0255 | 0.6609 | 0.1920 | 0.2527 | 0.1330 | 0.2143 | 0.2594 | 0.4293 |
| (c) c6     | 0.2066 | 0.5406 | 0.9246 | 0.5592 | 0.1660 | 0.1866 | 0.1373 | 0.2047 | 0.1922 | 0.3343 |
| (c) c7     | 0.1638 | 0.5642 | 0.9363 | 0.5390 | 0.1728 | 0.1958 | 0.1423 | 0.1847 | 0.2032 | 0.3337 |
| (c) c9     | 0.2139 | 0.5363 | 0.9223 | 0.4784 | 0.1807 | 0.2067 | 0.1384 | 0.1720 | 0.1787 | 0.3076 |

Fold 3 remains the hardest for every rule (0.92–1.13), and no rule wins every fold. Relative to
(a), c9's largest gains come on the harder folds F3, F4 and F10 (0.16–0.23 each).

**Choice of m within (b)**

- **Min-CV rule:** m = **10** (0.3442).
- **1-SE rule:** threshold 0.3442 + 0.0843 = 0.4285; smallest qualifying m is **6** (0.3895);
  m = 4 (0.4484) exceeds it.

**Best rule and final variable set**

Lowest CV MSE overall is **(c) c9** (0.3335, SE 0.0783). As a fixed set it needs no refitting on the
full training data, giving:

**X7, X15, X17, X5, X30, X9, X3, X1, X14** (9 variables)

Because c9's CV MSE is biased downward, the best unbiased rule, (b) top 10 (0.3442), is the honest
benchmark. The two are nearly the same model: inside the folds the top 10 is
{X7, X15, X17, X1, X14, X5, X3, X12, X9, X30} in 9 of 10 folds (fold 3 has X26 instead of X30),
i.e. c9 plus X12.
