# Comparison of Variable Selection Rules

Script: `select_x/rule_comparison.R`. Supersedes section 5 of `select_x/variable_selection.md`.

## Setup

- Fixed 10 outer folds (`10_fold/folds.csv`); CV MSE = mean fold MSE, SE = sd / sqrt(10).
- Downstream model: `randomForest`, `ntree = 500`, default `mtry = max(floor(#vars / 3), 1)`, seed
  314 + k for every rule in fold k.
- **(a)** all 32 predictors.
- **(b)** top-m by forest importance, m in {4, 6, 8, 10, 12, 14, 16, 20}, ranked inside each fold's
  training part (`set.seed(314 + k)`, `ntree = 1000`, unscaled permutation importance; identical to
  `variable_selection.md` section 3).
- **(c)** fixed sets: c6 = {X7, X15, X17, X5, X30, X9}; c7 = c6 + X3; c9 = c7 + X1, X14;
  c10 = c9 + X12; c12 = c10 + X4, X10.
- The final variable set is chosen automatically by lowest CV MSE among (a) and (b) only.

## Rules (a) and (b)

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

- **Min-CV m:** 10 (0.3442).
- **1-SE m:** threshold 0.3442 + 0.0843 = 0.4285; smallest qualifying m is **6** (0.3895);
  m = 4 (0.4484) exceeds it.

CV MSE is U-shaped in m with its minimum at 10. Every m >= 6 beats using all 32 predictors (0.4253),
so discarding low-importance predictors helps the forest; m = 4 is too few.

## Final variable set (best of (a) and (b): top 10)

Forest importance on all 200 observations (`set.seed(314)`, `ntree = 1000`):

| Rank | Variable | Importance | | Rank | Variable | Importance |
|---|---|---|---|---|---|---|
| 1 | X7  | 0.3973 | | 17 | X27 | 0.0025 |
| 2 | X15 | 0.3259 | | 18 | X13 | 0.0023 |
| 3 | X17 | 0.1454 | | 19 | X31 | 0.0016 |
| 4 | X1  | 0.1010 | | 20 | X19 | 0.0015 |
| 5 | X14 | 0.0974 | | 21 | X28 | 0.0014 |
| 6 | X5  | 0.0968 | | 22 | X25 | 0.0006 |
| 7 | X3  | 0.0759 | | 23 | X23 | 0.0006 |
| 8 | X12 | 0.0250 | | 24 | X29 | 0.0004 |
| 9 | X9  | 0.0156 | | 25 | X4  | 0.0001 |
| 10 | X30 | 0.0148 | | 26 | X16 | -0.0002 |
| 11 | X26 | 0.0078 | | 27 | X10 | -0.0004 |
| 12 | X18 | 0.0051 | | 28 | X22 | -0.0015 |
| 13 | X24 | 0.0043 | | 29 | X11 | -0.0025 |
| 14 | X6  | 0.0035 | | 30 | X8  | -0.0033 |
| 15 | X21 | 0.0033 | | 31 | X2  | -0.0038 |
| 16 | X20 | 0.0026 | | 32 | X32 | -0.0043 |

**Final set (10):** X7, X15, X17, X1, X14, X5, X3, X12, X9, X30

The full-data top 10 matches the top 10 of 9 of the 10 training folds (fold 3 had X26 instead of
X30), so the selection is stable. There is a clear gap after rank 10 (0.0148 → 0.0078), and the
remaining 22 variables contribute almost nothing.

## Rules (c) — reference only

> **Variables were chosen after looking at all data; results are optimistic, for reference only.**
> Not used in the automatic choice.

| Rule | # vars | CV MSE | SE |
|---|---|---|---|
| c6  | 6  | 0.3452 | 0.0805 |
| c7  | 7  | 0.3436 | 0.0821 |
| c9  | 9  | 0.3335 | 0.0783 |
| c10 | 10 | 0.3467 | 0.0810 |
| c12 | 12 | 0.3374 | 0.0803 |

All five lie within 0.013 of each other and of (b) top 10. Adding X12 (c9 → c10) or X4 and X10
(c10 → c12) changes CV MSE by about 0.01 in either direction, i.e. no detectable effect.

## Paired comparison: each (c) set vs. (b) top 10

Difference = fold MSE of (c) minus fold MSE of (b) top 10 (negative = (c) better); SE = sd / sqrt(10).

| Rule | Mean diff | SE of diff | Folds where (c) is better |
|---|---|---|---|
| c6  | 0.0011 | 0.0096 | 5 / 10 |
| c7  | -0.0006 | 0.0065 | 5 / 10 |
| c9  | -0.0107 | 0.0088 | 6 / 10 |
| c10 | 0.0025 | 0.0070 | 5 / 10 |
| c12 | -0.0067 | 0.0045 | 6 / 10 |

Pairing removes the fold-to-fold variation, so the SEs shrink from ~0.08 to 0.005–0.010. Even so, no
(c) set differs from (b) top 10 by more than about 1.5 SE (c12: -0.0067 ± 0.0045), and each wins only
5–6 of 10 folds. Given the optimistic bias of (c), there is no evidence that any hand-picked set beats
the automatically chosen top 10.

c10 contains exactly the same variables as the final set, yet its CV MSE (0.3467) differs from that of
(b) top 10 (0.3442). In folds other than fold 3 the two use the same variables in a different column
order, so the differences there (e.g. fold 1: 0.1959 vs. 0.1874) are pure forest randomness. Differences
of about 0.01 between rules are therefore at the level of this noise.

## Per-fold MSE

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
| c6  | 0.2066 | 0.5406 | 0.9246 | 0.5592 | 0.1660 | 0.1866 | 0.1373 | 0.2047 | 0.1922 | 0.3343 |
| c7  | 0.1638 | 0.5642 | 0.9363 | 0.5390 | 0.1728 | 0.1958 | 0.1423 | 0.1847 | 0.2032 | 0.3337 |
| c9  | 0.2139 | 0.5363 | 0.9223 | 0.4784 | 0.1807 | 0.2067 | 0.1384 | 0.1720 | 0.1787 | 0.3076 |
| c10 | 0.1959 | 0.5502 | 0.9372 | 0.5479 | 0.1665 | 0.2102 | 0.1572 | 0.1735 | 0.2101 | 0.3180 |
| c12 | 0.1938 | 0.5568 | 0.9331 | 0.4878 | 0.1491 | 0.2062 | 0.1429 | 0.1760 | 0.2054 | 0.3231 |

Fold 3 is the hardest for every rule (0.92–1.13) and no rule wins every fold. The fold-to-fold spread
(about 0.07–1.13) dwarfs the differences between the good rules, which is why only paired comparisons
are informative here.
