# Variable Screening Based on Exploration

**Data:** `data/trainingdata.csv`, n = 200, X1–X32, no missing values.
**Evidence:** Pearson r with y (`pearson_correlation_ranking.csv`); scatter plots for predictors with
> 12 unique values (`scatter_y_vs_X.png`); box plots for those with <= 12 (`boxplot_y_by_X.png`);
pairwise predictor correlations (Section 3).

**Caveat:** all evidence is *marginal*. A predictor with no marginal signal may still matter jointly
(interactions, masking); one with a strong signal may be redundant given others. This screening is a
prior only; final selection must use the course methods (subset/stepwise with CV or AIC/BIC, Lasso,
tree importance) with CV on the training data, never the public leaderboard.

## 1. Response y

y ranges from -1.09 to 3.99, is right-skewed, and has many observations at a floor near -1.09.
Several predictors appear to decide whether an observation sits on the floor (X3 = 0, X30 = 0, X9 > 0,
low X7 / X14 / X15).

## 2. Predictor assessment

### 2.1 Keep — clear marginal relationship

| Variable | r | Evidence |
|---|---|---|
| X7  | 0.517 | Strongest; y at floor for X7 < ~5, rising afterwards. |
| X15 | 0.406 | Integers 0–23; y near floor for X15 <= ~7, higher afterwards. |
| X3  | 0.373 | Levels {0,1,3,4}, balanced (45/53/49/53); X3 = 0 → y always low; medians rise with level. |
| X14 | 0.335 | Same shape as X7; highly correlated with X7 (Section 3). |
| X5  | 0.321 | Many values capped at 2000; high y concentrated there. |
| X17 | -0.319 | Hump-shaped (high y at middle values), so r understates it. |
| X1  | 0.303 | Mostly 0; non-zero values tend to have higher y. |

These seven carry the clearest signal. Four of them (X7, X14, X15, X17) are clearly nonlinear, so a
model linear in these variables is likely to underfit.

### 2.2 Keep for now — weak or sparse evidence

| Variable | r | Evidence |
|---|---|---|
| X30 | 0.199 | Binary, 7 zeros / 193 ones; all 7 zeros at the floor. |
| X9  | -0.187 | 187 zeros; all 13 non-zero obs at y ≈ -1. Useful as a zero / non-zero indicator. |
| X10 | -0.105 | Binary, 12 zeros / 188 ones; zeros have a higher median. |
| X12 | 0.131 | Weak positive trend. |
| X28 | -0.124 | Levels {0,1,3,4}; medians fall slightly, distributions overlap heavily. |
| X31 | -0.116 | Weak; no clear shape. |

X30, X9 and X10 show sharp patterns backed by only 7–13 observations; X12, X28 and X31 are merely weak.
None is safe to drop or to trust without CV.

### 2.3 Candidates to drop — no visible marginal relationship

| Variable | r | Evidence |
|---|---|---|
| X13, X18, X21, X24, X27 | -0.045 to -0.008 | Approx. standard normal, no pattern; inter-correlated at r ≈ 0.91–0.93. |
| X8, X19, X25, X26, X32 | -0.109 to 0.006 | Six standardized levels each; box plots overlap almost fully. X26 has the largest abs r (0.109) but no monotone pattern. |
| X2  | 0.037 | Capped at 2000 like X5, but unrelated to y. |
| X6  | 0.054 | Integers 0–23 like X15, but no pattern. |
| X11, X20, X29 | -0.029, -0.019, -0.028 | No pattern. |
| X22 | -0.003 | Mostly near 0, no pattern. |

Dropping these removes 16 dimensions that show no signal, reducing variance at no visible cost.

### 2.4 Not judgeable — sparse non-zero values

| Variable | Non-zero obs | Obs per non-zero level |
|---|---|---|
| X4  | 14 / 200 | 1–4 |
| X16 | 19 / 200 | 1–6 |
| X23 | 13 / 200 | 1–3 |

Any apparent effect rests on a handful of points and risks overfitting. Lean towards dropping, or at
most use a single zero / non-zero indicator, and let CV decide.

## 3. Redundancy among predictors (abs r > 0.5)

| Pair | r |
|---|---|
| All 10 pairs within {X13, X18, X21, X24, X27} | 0.91–0.93 |
| X7–X14 | 0.920 |
| X3–X7 | 0.611 |
| X5–X17 | -0.588 |
| X3–X14 | 0.546 |
| X14–X17 | 0.501 |

The five-variable block is one shared signal that is itself unrelated to y, which reinforces dropping
all five. X7 and X14 are near-duplicates; X7 correlates more strongly with y, and keeping both mainly
adds variance. The moderate pairs (0.50–0.61) are not grounds for removal.

## 4. Recommendation

- **Drop (16):** X2, X6, X8, X11, X13, X18, X19, X20, X21, X22, X24, X25, X26, X27, X29, X32
- **Likely drop, test via CV (3):** X4, X16, X23
- **Keep; resolve X7/X14 redundancy by CV (7):** X7, X15, X3, X14, X5, X17, X1
- **Keep tentatively (6):** X30, X9, X10, X12, X28, X31

Further notes: X3 could be treated as qualitative; the drop list should be verified by running a
selection method (e.g. Lasso or stepwise with CV) on all 32 predictors to check for joint signal.

## 5. Predictors with nearly identical distributions

Script: `exploration/distribution_similarity.R`. Distributions use the predictors of the training and
test data combined (8200 rows); correlations r with y use the training data only.
Distance d(a, b) = max over q = 0.05, 0.10, ..., 0.95 of |Q_a(q) - Q_b(q)|, divided by the mean of the
two SDs (0 = identical quantiles).

### 5.1 Nearest variable by quantile distance

| Variable | Nearest | d | r (variable) | r (nearest) |
|---|---|---|---|---|
| X10 | X30 | 0.0000 | -0.1048 | 0.1994 |
| X17 | X20 | 0.0000 | -0.3195 | -0.0190 |
| X14 | X31 | 0.0077 | 0.3349 | -0.1163 |
| X2  | X5  | 0.0086 | 0.0366 | 0.3209 |
| X7  | X11 | 0.0096 | 0.5171 | -0.0288 |
| X19 | X32 | 0.0109 | -0.0383 | -0.0689 |
| X1  | X22 | 0.0115 | 0.3034 | -0.0028 |
| X21 | X27 | 0.0193 | -0.0211 | -0.0081 |
| X18 | X21 | 0.0203 | -0.0152 | -0.0211 |
| X24 | X21 | 0.0210 | -0.0447 | -0.0211 |
| X13 | X27 | 0.0240 | -0.0130 | -0.0081 |
| X9  | X16 | 0.0869 | -0.1868 | 0.0591 |
| X12 | X29 | 0.0963 | 0.1314 | -0.0277 |
| X6  | X15 | 0.1444 | 0.0538 | 0.4060 |
| X4  | X23 | 0.2343 | -0.1257 | 0.0367 |
| X25 | X27 | 0.3663 | -0.0851 | -0.0081 |
| X8  | X21 | 0.4433 | 0.0056 | -0.0211 |
| X26 | X21 | 0.4531 | -0.1086 | -0.0211 |
| X3  | X28 | 0.6335 | 0.3727 | -0.1238 |

Mutual nearest pairs are listed once (X30, X20, X31, X5, X11, X32, X22, X27, X16, X29, X15, X23 and
X28 each have the variable on the left as their nearest, at the same d).

Most predictors come in distribution twins, and in almost every twin pair one member is a selected
predictor while the other shows no signal: X7/X11, X14/X31, X5/X2, X1/X22, X15/X6, X17/X20, X12/X29,
X9/X16, X30/X10. The continuous block X13, X18, X21, X24, X27 forms one group of five standard-normal
variables, none related to y. The distance is unreliable for few-level discrete variables (e.g. X3/X28,
d = 0.63, despite identical value sets; see 5.3), and the six-level standardized variables
(X8, X19, X25, X26, X32) differ slightly in their level values, so their distances vary (0.01–0.45).

### 5.2 Variables with more than 30% zeros

| Variable | Zero proportion | Non-zero count |
|---|---|---|
| X1  | 0.4911 | 4173 |
| X22 | 0.4904 | 4179 |
| X4  | 0.9499 | 411 |
| X9  | 0.9395 | 496 |
| X16 | 0.9398 | 494 |
| X23 | 0.9491 | 417 |

| Variable | Nearest (non-zero part) | Zero prop. (variable) | Zero prop. (nearest) | d (non-zero part) | r (variable) | r (nearest) |
|---|---|---|---|---|---|---|
| X1 | X22 | 0.4911 | 0.4904 | 0.0107 | 0.3034 | -0.0028 |
| X9 | X16 | 0.9395 | 0.9398 | 0.0699 | -0.1868 | 0.0591 |
| X4 | X23 | 0.9499 | 0.9491 | 0.1588 | -0.1257 | 0.0367 |

(Each pair is mutual nearest.) The zero-inflated variables also come in twins with matching zero
proportions (to within 0.001) and similar non-zero parts. Within each twin pair only one member shows
a sizeable correlation with y (X1, X9; for X4 vs. X23 both are weak).

### 5.3 Discrete variables (< 15 unique values): identical value sets

| Pair | r (var 1) | r (var 2) |
|---|---|---|
| X3, X28 | 0.3727 | -0.1238 |
| X10, X30 | -0.1048 | 0.1994 |

**X3 and X28 have identical value sets: yes**, both {0, 1, 3, 4}, with near-uniform frequencies
(train + test):

| | 0 | 1 | 3 | 4 |
|---|---|---|---|---|
| X3  | 2035 | 2056 | 2065 | 2044 |
| X28 | 2022 | 2053 | 2074 | 2051 |

The six-level variables X8, X19, X25, X26, X32 do not share exact value sets (levels differ in the
second decimal, e.g. X8: -1.684, ..., 1.652; X19: -1.634, ..., 1.676).

X3 and X28 are indistinguishable by distribution, yet only X3 is associated with y (r = 0.373 vs.
-0.124). The same holds for X30 vs. X10. So distribution shape gives no clue to which twin is
informative; the selection must come from the relationship with y, as in sections 2–4.
