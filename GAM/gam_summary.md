# GAM with Natural Splines on Variable Set S

## Setup

- Variables: S = {X7, X15, X17, X1, X14, X5, X3, X12, X9, X30} (`select_x/rule_comparison.md`).
- Model: `lm` with `splines::ns` terms (additive model); fixed 10 folds (`10_fold/folds.csv`);
  CV MSE = mean fold MSE, SE = sd / sqrt(10). Script: `GAM/gam_ns.R`.
- Below-minimum check: every version is refit on all 200 observations and the number of the 8000
  test predictions below the training minimum of y (-1.0924) is counted.

**Variable treatment**

| Variable | Treatment | Reason |
|---|---|---|
| X3, X30 | factor | 4 and 2 levels |
| X9 | factor(X9 != 0) | 94% zeros; test max 35 vs. train max 6.5 (41 rows beyond), so linear or spline terms would extrapolate wildly |
| X1 | factor(X1 != 0) + linear X1 | 60% zeros; default `ns` knots collapse onto 0 |
| X5 | factor(X5 == 2000) + `ns(X5, df)` | 24% at the cap 2000; interior knots at quantiles of X5 < 2000, recomputed in every training fold |
| X7, X17, X14, X12 | `ns(x, df)` | shared df in {2, 3, 4, 6, 8} (X5 uses the same df) |
| X15 | `ns(X15, df)`, df in {4, 6, 8, 10, 12}, or factor (24 levels) | integer hour 0–23; all 24 levels occur in every training fold |

## Additive models

**CV MSE (SE)**

| X15 \ shared df | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| ns, df 4  | 0.4701 (0.1011) | 0.3875 (0.0733) | 0.3959 (0.0781) | 0.6713 (0.3237) | 0.4674 (0.1039) |
| ns, df 6  | 0.4258 (0.0897) | 0.3576 (0.0666) | 0.4139 (0.1217) | 0.6938 (0.3757) | 0.3999 (0.0696) |
| ns, df 8  | 0.4286 (0.0848) | **0.3572 (0.0619)** | 0.4258 (0.1354) | 0.6887 (0.3777) | 0.4070 (0.0798) |
| ns, df 10 | 0.4357 (0.0839) | 0.3614 (0.0605) | 0.4118 (0.1175) | 0.5973 (0.2798) | 0.4384 (0.0982) |
| ns, df 12 | 0.4551 (0.0937) | 0.3632 (0.0584) | 0.4185 (0.1166) | 0.5805 (0.2558) | 0.4828 (0.1313) |
| factor    | 0.4948 (0.0969) | 0.4035 (0.0675) | 0.4791 (0.1439) | 0.6061 (0.2484) | 0.4458 (0.0610) |

**Number of coefficients**

| X15 \ shared df | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| ns, df 4  | 23 | 28 | 33 | 43 | 53 |
| ns, df 6  | 25 | 30 | 35 | 45 | 55 |
| ns, df 8  | 27 | 32 | 37 | 47 | 57 |
| ns, df 10 | 29 | 34 | 39 | 49 | 59 |
| ns, df 12 | 31 | 36 | 41 | 51 | 61 |
| factor    | 42 | 47 | 52 | 62 | 72 |

- **Min-CV:** X15 `ns` df 8, shared df 3 — CV MSE **0.3572** (SE 0.0619), 32 coefficients.
- **1-SE** (simplicity = fewer coefficients; ties broken by lower CV MSE): threshold
  0.3572 + 0.0619 = 0.4191 → X15 `ns` df 4, shared df 3 — CV MSE **0.3875** (SE 0.0733),
  28 coefficients.

Shared df = 3 is best in every row; df 2 underfits the nonlinear effects. Beyond 3 the CV MSE is erratic
rather than smoothly rising: at df 6 the SE jumps to 0.25–0.38 because a single fold explodes (fold 3:
4.067 at df 6 vs. 0.835 at df 3, for X15 df 8; from a one-off diagnostic run, not part of
`gam_ns.R`). Higher shared df is therefore unsafe on new data. For X15, a spline with df 6–12 is
equivalent (0.3572–0.3632 at shared df 3), and the 24-level factor is worse than the best spline in every column
(0.4035 at best) while costing 15 more coefficients than `ns` df 8, so X15 should be a spline.

The best GAM (0.3572) improves strongly on the 32-variable linear baseline (0.5713) and is on par with
the random forest on the same variables (0.3442, `select_x/rule_comparison.md`), with a gap far below
one SE.

## Interactions (added one at a time to the min-CV additive model)

Base: X15 `ns` df 8, shared df 3, CV MSE 0.3572 (SE 0.0619). Difference = fold MSE with the interaction
minus base (negative = better). Keep rule: mean difference < -1 paired SE.

| # | Term | CV MSE | SE | Mean diff | Paired SE | Folds better | Coefs | Kept |
|---|---|---|---|---|---|---|---|---|
| 1 | `ns(X15, df = 8):X7` | 0.3343 | 0.0758 | -0.0229 | 0.0240 | 6 / 10 | 40 | no |
| 2 | `ns(X15, df = 4):factor(X3)` | 0.3364 | 0.0767 | -0.0208 | 0.0323 | 7 / 10 | 48 | no |
| 3 | `factor(X3):X7` | 0.3691 | 0.0645 | 0.0119 | 0.0069 | 3 / 10 | 36 | no |
| 4 | `X7:X17` | 0.4078 | 0.1043 | 0.0506 | 0.0468 | 4 / 10 | 33 | no |

No interaction passes the rule, so no combined model was fit. Interactions 1 and 2 lower CV MSE by
about 0.02 but within one paired SE (1 is closest: -0.0229 vs. 0.0240); 3 and 4 make things worse.
Fits 2 and 3 are rank-deficient (the interaction columns overlap the main-effect spline / factor
spans); `lm` drops the redundant columns, so predictions remain valid. The final GAM therefore stays
additive.

## Test predictions below the training minimum of y (-1.0924)

**Count of test rows below -1.0924 (minimum prediction)**, out of 8000

| X15 \ shared df | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| ns, df 4  | 770 (-3.0786) | 836 (-3.1797) | 798 (-3.0689) | 864 (-3.1777) | 932 (-3.2104) |
| ns, df 6  | 818 (-2.8848) | 832 (-3.0477) | 816 (-2.9445) | 857 (-3.0094) | 922 (-3.0063) |
| ns, df 8  | 789 (-3.0457) | **786 (-3.1390)** | 787 (-2.9083) | 885 (-3.0858) | 966 (-2.9677) |
| ns, df 10 | 797 (-3.0597) | 830 (-3.1380) | 841 (-2.9679) | 946 (-3.0760) | 1023 (-3.0468) |
| ns, df 12 | 818 (-3.1276) | 852 (-3.3026) | 851 (-3.1831) | 939 (-3.2529) | 1047 (-3.2956) |
| factor    | 848 (-3.2166) | 891 (-3.3245) | 900 (-3.2524) | 1012 (-3.2582) | 1103 (-3.3206) |

| Interaction model | Rows below | Min prediction |
|---|---|---|
| 1 `ns(X15, df = 8):X7` | 600 | -3.1434 |
| 2 `ns(X15, df = 4):factor(X3)` | 750 | -4.1271 |
| 3 `factor(X3):X7` | 789 | -3.1723 |
| 4 `X7:X17` | 770 | -3.0915 |

Every version predicts below the observed floor for 7.5–14% of test rows, down to about -3
(interaction 2: -4.13). The count tends to grow with model flexibility (larger df, X15 as factor). A one-off diagnostic on the min-CV
model (not part of `gam_ns.R`) shows this is not mainly extrapolation: 747 of its 786 below-minimum
rows have all S predictors inside the training ranges, and 22 of the 200 training fitted values are
already below -1.0924 (lowest -1.928). An additive model cannot represent the floor of y, so these
predictions carry systematic error that CV MSE on the training data reflects only partly.

## Diagnostics and post-processing rules

The two diagnostics described above as one-off runs are now produced by `GAM/gam_ns.R`, together with
the X30 == 0 count and the post-processing comparison below. All numbers in the previous sections are
reproduced unchanged.

### Fold-wise MSE

| Version | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 | F10 |
|---|---|---|---|---|---|---|---|---|---|---|
| X15 ns4, df 2 | 0.3366 | 0.7267 | 1.2578 | 0.5636 | 0.1972 | 0.3269 | 0.2958 | 0.2091 | 0.4304 | 0.3567 |
| X15 ns4, df 3 | 0.2526 | 0.5755 | 0.9309 | 0.4903 | 0.1632 | 0.3040 | 0.2986 | 0.1493 | 0.3581 | 0.3531 |
| X15 ns4, df 4 | 0.2723 | 0.6026 | 0.9963 | 0.4844 | 0.2011 | 0.3327 | 0.2433 | 0.1842 | 0.3442 | 0.2983 |
| X15 ns4, df 6 | 0.3535 | 0.8354 | 3.5283 | 0.5116 | 0.1678 | 0.3054 | 0.2408 | 0.1297 | 0.3425 | 0.2980 |
| X15 ns4, df 8 | 0.3154 | 0.9991 | 1.1272 | 0.5488 | 0.2832 | 0.3196 | 0.2480 | 0.1856 | 0.3239 | 0.3234 |
| X15 ns6, df 2 | 0.3228 | 0.6224 | 1.1424 | 0.4135 | 0.1297 | 0.3346 | 0.3273 | 0.1995 | 0.3782 | 0.3873 |
| X15 ns6, df 3 | 0.2301 | 0.4935 | 0.8701 | 0.3893 | 0.1135 | 0.3045 | 0.3358 | 0.1686 | 0.3139 | 0.3573 |
| X15 ns6, df 4 | 0.2429 | 0.4854 | 1.4727 | 0.3953 | 0.1299 | 0.3491 | 0.2584 | 0.2146 | 0.2867 | 0.3039 |
| X15 ns6, df 6 | 0.3133 | 0.6699 | 4.0483 | 0.4319 | 0.1163 | 0.3206 | 0.2826 | 0.1730 | 0.2964 | 0.2853 |
| X15 ns6, df 8 | 0.2752 | 0.7683 | 0.8345 | 0.4098 | 0.2387 | 0.3434 | 0.3697 | 0.2244 | 0.2535 | 0.2814 |
| X15 ns8, df 2 | 0.3617 | 0.5771 | 1.1102 | 0.4387 | 0.1480 | 0.3348 | 0.3752 | 0.1830 | 0.3770 | 0.3802 |
| **X15 ns8, df 3** | 0.2483 | 0.4482 | 0.8346 | 0.3989 | 0.1321 | 0.2988 | 0.3772 | 0.1604 | 0.3188 | 0.3544 |
| X15 ns8, df 4 | 0.2759 | 0.4146 | 1.6187 | 0.4266 | 0.1422 | 0.3251 | 0.2681 | 0.1893 | 0.2837 | 0.3140 |
| X15 ns8, df 6 | 0.3360 | 0.5897 | 4.0669 | 0.4407 | 0.1360 | 0.2950 | 0.3017 | 0.1361 | 0.3016 | 0.2838 |
| X15 ns8, df 8 | 0.3168 | 0.6833 | 1.0158 | 0.4124 | 0.2379 | 0.2896 | 0.3460 | 0.2085 | 0.2866 | 0.2728 |
| X15 ns10, df 2 | 0.3750 | 0.5693 | 1.0914 | 0.4408 | 0.1347 | 0.3245 | 0.4079 | 0.1587 | 0.3953 | 0.4591 |
| X15 ns10, df 3 | 0.2652 | 0.4314 | 0.8078 | 0.4015 | 0.1197 | 0.2952 | 0.3927 | 0.1429 | 0.3426 | 0.4148 |
| X15 ns10, df 4 | 0.2905 | 0.3918 | 1.4344 | 0.4362 | 0.1183 | 0.3293 | 0.2958 | 0.1674 | 0.3102 | 0.3439 |
| X15 ns10, df 6 | 0.3618 | 0.5704 | 3.0875 | 0.4392 | 0.1225 | 0.2948 | 0.3396 | 0.1259 | 0.3216 | 0.3096 |
| X15 ns10, df 8 | 0.3302 | 0.6660 | 1.2461 | 0.4144 | 0.2420 | 0.3012 | 0.3570 | 0.1997 | 0.3224 | 0.3048 |
| X15 ns12, df 2 | 0.3446 | 0.5446 | 1.2244 | 0.4511 | 0.1379 | 0.3198 | 0.4683 | 0.2205 | 0.3995 | 0.4407 |
| X15 ns12, df 3 | 0.2345 | 0.4074 | 0.7697 | 0.3980 | 0.1175 | 0.2817 | 0.4722 | 0.1619 | 0.3726 | 0.4165 |
| X15 ns12, df 4 | 0.2531 | 0.3630 | 1.4352 | 0.4179 | 0.1150 | 0.3253 | 0.3660 | 0.1992 | 0.3441 | 0.3665 |
| X15 ns12, df 6 | 0.3294 | 0.5377 | 2.8567 | 0.4128 | 0.1232 | 0.2921 | 0.4119 | 0.1538 | 0.3632 | 0.3242 |
| X15 ns12, df 8 | 0.2886 | 0.6170 | 1.6185 | 0.3978 | 0.2296 | 0.3039 | 0.4330 | 0.2192 | 0.3743 | 0.3463 |
| X15 factor, df 2 | 0.3955 | 0.5360 | 1.2897 | 0.4842 | 0.1536 | 0.3096 | 0.5607 | 0.2951 | 0.4188 | 0.5053 |
| X15 factor, df 3 | 0.2547 | 0.3713 | 0.9095 | 0.4020 | 0.1185 | 0.2867 | 0.4922 | 0.2712 | 0.4238 | 0.5054 |
| X15 factor, df 4 | 0.2871 | 0.3367 | 1.7447 | 0.4280 | 0.1194 | 0.3137 | 0.4047 | 0.3040 | 0.3862 | 0.4660 |
| X15 factor, df 6 | 0.3419 | 0.5106 | 2.8163 | 0.4277 | 0.1387 | 0.2705 | 0.4359 | 0.2222 | 0.4618 | 0.4349 |
| X15 factor, df 8 | 0.3122 | 0.5548 | 0.9016 | 0.4278 | 0.2096 | 0.3413 | 0.4093 | 0.2969 | 0.4886 | 0.5154 |
| int1 | 0.2273 | 0.4909 | 0.9306 | 0.3414 | 0.0859 | 0.3118 | 0.3182 | 0.1841 | 0.1320 | 0.3203 |
| int2 | 0.2090 | 0.3955 | 0.9457 | 0.3801 | 0.1247 | 0.4671 | 0.2589 | 0.1735 | 0.1443 | 0.2650 |
| int3 | 0.2429 | 0.4488 | 0.8546 | 0.4371 | 0.1259 | 0.2931 | 0.3806 | 0.1610 | 0.3333 | 0.4134 |
| int4 | 0.2760 | 0.4703 | 1.3038 | 0.3929 | 0.1392 | 0.3167 | 0.3618 | 0.1689 | 0.3053 | 0.3428 |

The instability sits in fold 3: at shared df 6 its MSE is 2.82–4.07 for every X15 treatment, and at
df 4 it is 1.43–1.74 (except X15 ns4: 0.9963), whereas at df 3 it is 0.77–0.93. No other fold shows
jumps of this size. This confirms shared df 3 as the safe choice.

### Test predictions below the training minimum: location

Of the 8000 test rows, 7706 have all continuous S predictors (X7, X15, X17, X1, X14, X5, X12) inside
their training ranges, and 276 have X30 == 0.

**Rows below -1.0924 / of which in range / of which X30 == 0**

| X15 \ shared df | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| ns, df 4  | 770 / 734 / 119 | 836 / 788 / 126 | 798 / 737 / 134 | 864 / 807 / 147 | 932 / 841 / 145 |
| ns, df 6  | 818 / 785 / 127 | 832 / 783 / 133 | 816 / 751 / 144 | 857 / 800 / 165 | 922 / 825 / 164 |
| ns, df 8  | 789 / 753 / 130 | **786 / 747 / 134** | 787 / 734 / 148 | 885 / 839 / 165 | 966 / 876 / 165 |
| ns, df 10 | 797 / 765 / 124 | 830 / 796 / 133 | 841 / 794 / 143 | 946 / 902 / 166 | 1023 / 935 / 160 |
| ns, df 12 | 818 / 786 / 129 | 852 / 825 / 139 | 851 / 809 / 147 | 939 / 897 / 168 | 1047 / 960 / 169 |
| factor    | 848 / 818 / 137 | 891 / 849 / 146 | 900 / 848 / 154 | 1012 / 962 / 175 | 1103 / 1020 / 175 |

| Interaction model | Below | In range | X30 == 0 |
|---|---|---|---|
| int1 | 600 | 580 | 133 |
| int2 | 750 | 725 | 129 |
| int3 | 789 | 752 | 139 |
| int4 | 770 | 742 | 136 |

In every version 90–97% of the below-minimum rows lie inside the training ranges, so extrapolation
explains only a small part. X30 == 0 rows are 3.5% of the test set but 15–22% of the below-minimum rows
(min-CV: 134 of 786, about half of all 276 X30 == 0 rows). In the training data all 7 X30 == 0
observations have y = -1.0924, which motivates rule (a).

### Post-processing rules

Applied inside every CV fold, using the training fold's minimum of y:

- **(a) X30 rule:** fit without the X30 == 0 rows and without the X30 term; predict the training-fold
  minimum for X30 == 0 rows.
- **(b) Clipping:** raise predictions below the training-fold minimum to that minimum.

Difference = fold MSE with the rule minus fold MSE without post-processing (negative = better).

| Config | Rule | CV MSE | SE | Mean diff | Paired SE | Folds better |
|---|---|---|---|---|---|---|
| Additive min-CV (X15 ns8, df 3) | none | 0.3572 | 0.0619 | – | – | – |
| | (a) | 0.3457 | 0.0565 | -0.0115 | 0.0104 | 6 / 10 |
| | (b) | 0.3345 | 0.0615 | -0.0227 | 0.0071 | 10 / 10 |
| | (a)+(b) | **0.3313** | 0.0552 | -0.0259 | 0.0119 | 7 / 10 |
| Additive 1-SE (X15 ns4, df 3) | none | 0.3875 | 0.0733 | – | – | – |
| | (a) | 0.3788 | 0.0696 | -0.0087 | 0.0076 | 5 / 10 |
| | (b) | 0.3713 | 0.0726 | -0.0162 | 0.0055 | 9 / 10 |
| | (a)+(b) | **0.3699** | 0.0683 | -0.0176 | 0.0092 | 6 / 10 |
| int1 `ns(X15, df = 8):X7` | none | 0.3343 | 0.0758 | – | – | – |
| | (a) | 0.3129 | 0.0630 | -0.0214 | 0.0174 | 6 / 10 |
| | (b) | 0.3009 | 0.0657 | -0.0334 | 0.0138 | 10 / 10 |
| | (a)+(b) | **0.2905** | 0.0542 | -0.0438 | 0.0272 | 7 / 10 |
| int2 `ns(X15, df = 4):factor(X3)` | none | 0.3364 | 0.0767 | – | – | – |
| | (a) | 0.3153 | 0.0643 | -0.0211 | 0.0179 | 5 / 10 |
| | (b) | 0.2932 | 0.0592 | -0.0431 | 0.0224 | 9 / 10 |
| | (a)+(b) | **0.2903** | 0.0517 | -0.0461 | 0.0307 | 5 / 10 |

- **(b) clipping** is the most reliable rule: it improves every configuration by 1.9–3.2 paired SE and
  wins 9–10 of 10 folds.
- **(a) alone** gains 0.009–0.021 (about 1.1–1.2 paired SE) and wins only 5–6 folds.
- **(a)+(b)** gives the lowest CV MSE in every configuration, but adds only 0.0014–0.0104 over (b)
  alone, with a larger paired SE and only 5–7 folds better than no post-processing.
- With post-processing, interactions 1 and 2 reach about 0.29 versus 0.3313 for the additive model.
  The interaction keep rule was evaluated without post-processing and has not been re-run with it.

### Fold-wise MSE with post-processing

| Config / rule | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 | F10 |
|---|---|---|---|---|---|---|---|---|---|---|
| min-CV none | 0.2483 | 0.4482 | 0.8346 | 0.3989 | 0.1321 | 0.2988 | 0.3772 | 0.1604 | 0.3188 | 0.3544 |
| min-CV (a) | 0.2396 | 0.4614 | 0.7599 | 0.3966 | 0.1372 | 0.2431 | 0.4063 | 0.1746 | 0.3160 | 0.3220 |
| min-CV (b) | 0.2410 | 0.4360 | 0.8092 | 0.3844 | 0.1205 | 0.2161 | 0.3562 | 0.1549 | 0.3036 | 0.3234 |
| min-CV (a)+(b) | 0.2322 | 0.4565 | 0.7296 | 0.3861 | 0.1215 | 0.2210 | 0.3831 | 0.1679 | 0.2939 | 0.3209 |
| 1-SE none | 0.2526 | 0.5755 | 0.9309 | 0.4903 | 0.1632 | 0.3040 | 0.2986 | 0.1493 | 0.3581 | 0.3531 |
| 1-SE (a) | 0.2479 | 0.5824 | 0.8717 | 0.4985 | 0.1574 | 0.2585 | 0.3099 | 0.1529 | 0.3627 | 0.3466 |
| 1-SE (b) | 0.2210 | 0.5528 | 0.9102 | 0.4831 | 0.1610 | 0.2471 | 0.2923 | 0.1493 | 0.3544 | 0.3418 |
| 1-SE (a)+(b) | 0.2166 | 0.5760 | 0.8469 | 0.4927 | 0.1543 | 0.2584 | 0.3040 | 0.1524 | 0.3558 | 0.3420 |
| int1 none | 0.2273 | 0.4909 | 0.9306 | 0.3414 | 0.0859 | 0.3118 | 0.3182 | 0.1841 | 0.1320 | 0.3203 |
| int1 (a) | 0.2223 | 0.4969 | 0.7768 | 0.3343 | 0.0942 | 0.2617 | 0.3416 | 0.2195 | 0.1218 | 0.2598 |
| int1 (b) | 0.2206 | 0.4853 | 0.8004 | 0.3290 | 0.0833 | 0.2323 | 0.2886 | 0.1823 | 0.1289 | 0.2580 |
| int1 (a)+(b) | 0.2148 | 0.4939 | 0.6591 | 0.3261 | 0.0896 | 0.2406 | 0.2934 | 0.2184 | 0.1141 | 0.2545 |
| int2 none | 0.2090 | 0.3955 | 0.9457 | 0.3801 | 0.1247 | 0.4671 | 0.2589 | 0.1735 | 0.1443 | 0.2650 |
| int2 (a) | 0.2033 | 0.4080 | 0.8224 | 0.3891 | 0.1348 | 0.3475 | 0.2897 | 0.1956 | 0.1398 | 0.2223 |
| int2 (b) | 0.2090 | 0.3953 | 0.7552 | 0.3742 | 0.1235 | 0.3125 | 0.2475 | 0.1662 | 0.1426 | 0.2063 |
| int2 (a)+(b) | 0.2033 | 0.4080 | 0.6668 | 0.3866 | 0.1315 | 0.3123 | 0.2654 | 0.1879 | 0.1371 | 0.2038 |

The 7 training rows with X30 == 0 fall in folds 1, 2, 3 (two rows), 4, 6 and 10. Rule (a) helps in
folds 3, 6 and 10 in all four configurations, but worsens folds 2, 7 and 8 in all four (folds 7 and 8
contain no X30 == 0 rows, so they only feel the refit without those rows); this is why its gain is
inconsistent. Clipping (b) never increases any fold's MSE (ties: 1-SE F8, int2 F1) and helps most in
folds 3 and 6.

## Final post-processing, re-checks and final GAM

All steps are run by `GAM/gam_ns.R` (final-stage block); earlier results are unchanged. A third rule
is added:

- **(a') X30 rule at prediction only:** fit on all rows with the X30 term as before; set predictions
  for X30 == 0 rows to the training-fold minimum of y.

### Step 1: post-processing for the min-CV additive model (X15 ns8, shared df 3)

| Rule | CV MSE | SE | Mean diff vs. (b) | Paired SE | Folds better than (b) |
|---|---|---|---|---|---|
| (b) | 0.3345 | 0.0615 | – | – | – |
| (a')+(b) | **0.3253** | 0.0542 | -0.0092 | 0.0088 | 2 / 10 |
| (a)+(b) | 0.3313 | 0.0552 | -0.0033 | 0.0093 | 4 / 10 |

| Rule | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 | F10 |
|---|---|---|---|---|---|---|---|---|---|---|
| (b) | 0.2410 | 0.4360 | 0.8092 | 0.3844 | 0.1205 | 0.2161 | 0.3562 | 0.1549 | 0.3036 | 0.3234 |
| (a')+(b) | 0.2375 | 0.4360 | 0.7209 | 0.3844 | 0.1205 | 0.2161 | 0.3562 | 0.1549 | 0.3036 | 0.3234 |
| (a)+(b) | 0.2322 | 0.4565 | 0.7296 | 0.3861 | 0.1215 | 0.2210 | 0.3831 | 0.1679 | 0.2939 | 0.3209 |

(a') only touches X30 == 0 rows, so it equals (b) in 8 folds and is better in folds 1 and 3; it never
hurts. (a), by refitting without those rows, also changes predictions elsewhere and worsens folds 2,
4, 5, 6, 7 and 8, which is why it trails (a').

### Step 2: chosen post-processing

Rule: use (a')+(b) if its paired difference vs. (b) is <= 0, otherwise (b). The difference is
-0.0092 <= 0, so **(a')+(b)** is chosen. It is never worse than (b) in any fold, and in the training
data all 7 X30 == 0 observations sit exactly at the minimum, so the rule encodes an observed pattern
without changing the fit for other rows.

### Step 3: interactions under (a')+(b), original base (X15 ns8, shared df 3)

Base CV MSE 0.3253 (SE 0.0542). Keep rule: mean difference < -1 paired SE.

| # | Term | CV MSE | SE | Mean diff | Paired SE | Folds better | Kept |
|---|---|---|---|---|---|---|---|
| 1 | `ns(X15, df = 8):X7` | 0.2850 | 0.0533 | -0.0404 | 0.0203 | 7 / 10 | yes |
| 2 | `ns(X15, df = 4):factor(X3)` | 0.2844 | 0.0519 | -0.0409 | 0.0235 | 7 / 10 | yes |
| 3 | `factor(X3):X7` | 0.3351 | 0.0566 | 0.0098 | 0.0059 | 3 / 10 | no |
| 4 | `X7:X17` | 0.3324 | 0.0562 | 0.0071 | 0.0055 | 4 / 10 | no |
| 1+2 | both | 0.2924 | 0.0447 | -0.0329 | 0.0280 | 5 / 10 | – |

Under post-processing, interactions 1 and 2 now pass (about 2.0 and 1.7 paired SE), whereas without
post-processing they did not. Post-processing lowers their CV MSE more than the base's (-0.049 and
-0.052 vs. -0.032). Combining them is worse than either alone.

### Step 4: re-check of the additive configuration under (a')+(b)

Original min-CV and 1-SE configurations plus their grid neighbours (one step in shared df or X15 df).
Paired columns: configuration minus the original min-CV configuration.

| X15 | Shared df | CV MSE | SE | Coefs | Mean diff | Paired SE | Folds better |
|---|---|---|---|---|---|---|---|
| ns8 | 3 (original min-CV) | 0.3253 | 0.0542 | 32 | – | – | – |
| ns4 | 3 (original 1-SE) | 0.3636 | 0.0664 | 28 | 0.0382 | 0.0186 | 3 / 10 |
| ns8 | 2 | 0.3939 | 0.0786 | 27 | 0.0686 | 0.0287 | 1 / 10 |
| ns8 | 4 | **0.3033** | 0.0486 | 37 | -0.0220 | 0.0138 | 6 / 10 |
| ns6 | 3 | 0.3264 | 0.0581 | 30 | 0.0011 | 0.0071 | 5 / 10 |
| ns10 | 3 | 0.3262 | 0.0531 | 34 | 0.0009 | 0.0070 | 6 / 10 |
| ns4 | 2 | 0.4434 | 0.0975 | 23 | 0.1181 | 0.0487 | 1 / 10 |
| ns4 | 4 | 0.3521 | 0.0624 | 33 | 0.0268 | 0.0228 | 4 / 10 |

- **New min-CV:** X15 ns8, shared df **4** (0.3033), better than the original by 0.0220 ± 0.0138
  (1.6 paired SE).
- **New 1-SE:** threshold 0.3033 + 0.0486 = 0.3520 (0.3519 before rounding); X15 ns6, shared df 3
  (0.3264, 30 coefficients). The original 1-SE configuration (0.3636) is no longer within the threshold.

Clipping removes the fold-3 blow-ups that made shared df 4 unstable without post-processing (fold 3:
1.6187 → 0.6614), so df 4 now wins. Because the gain exceeds 1 paired SE, the configuration changes and
the interactions are re-checked on it (as agreed).

### Step 3 repeated on the new base (X15 ns8, shared df 4)

Base CV MSE 0.3033 (SE 0.0486).

| # | Term | CV MSE | SE | Mean diff | Paired SE | Folds better | Kept |
|---|---|---|---|---|---|---|---|
| 1 | `ns(X15, df = 8):X7` | 0.2594 | 0.0441 | -0.0440 | 0.0219 | 7 / 10 | yes |
| 2 | `ns(X15, df = 4):factor(X3)` | **0.2590** | 0.0426 | -0.0444 | 0.0239 | 7 / 10 | yes |
| 3 | `factor(X3):X7` | 0.3162 | 0.0531 | 0.0128 | 0.0068 | 5 / 10 | no |
| 4 | `X7:X17` | 0.3073 | 0.0477 | 0.0040 | 0.0019 | 3 / 10 | no |
| 1+2 | both | 0.2745 | 0.0357 | -0.0289 | 0.0301 | 6 / 10 | – |

| Model | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 | F10 |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.2659 | 0.3979 | 0.6614 | 0.4000 | 0.1236 | 0.1767 | 0.2489 | 0.1893 | 0.2777 | 0.2920 |
| int1 | 0.1984 | 0.4365 | 0.5403 | 0.3241 | 0.1060 | 0.1881 | 0.2399 | 0.2206 | 0.0986 | 0.2410 |
| int2 | 0.2178 | 0.4100 | 0.5131 | 0.3896 | 0.1047 | 0.2662 | 0.1850 | 0.1900 | 0.1235 | 0.1900 |
| int3 | 0.3017 | 0.4293 | 0.7132 | 0.4105 | 0.1470 | 0.1720 | 0.2429 | 0.1876 | 0.2655 | 0.2920 |
| int4 | 0.2689 | 0.4049 | 0.6566 | 0.3986 | 0.1338 | 0.1842 | 0.2497 | 0.1878 | 0.2931 | 0.2955 |
| 1+2 | 0.2477 | 0.4136 | 0.4877 | 0.3412 | 0.2083 | 0.2637 | 0.2108 | 0.2361 | 0.0910 | 0.2446 |

The conclusion is the same as on the original base: interactions 1 and 2 pass (2.0 and 1.9 paired
SE), 3 and 4 do not, and the combination (0.2745) is worse than either single interaction. Both
single interactions owe much of their gain to folds 3 and 9; the combination loses ground in folds 5,
6 and 8.

**Decision on the combination (made by the user):** since the combined model is worse than either
single interaction, the final GAM uses **interaction 1 only**. Its CV MSE (0.2594) is within 0.0004
of interaction 2 (0.2590), and it adds fewer columns (8 vs. 16).

### Step 5: final GAM

**Formula** (knots of the X5 term from all 200 rows):

```
y ~ ns(X7, df = 4) + ns(X17, df = 4) + ns(X14, df = 4) + ns(X12, df = 4)
    + ns(X5, knots = c(650.5, 1201, 1806.5), Boundary.knots = c(105, 2000)) + X5cap
    + X1nz + X1 + ns(X15, df = 8) + factor(X3) + factor(X30) + X9nz
    + ns(X15, df = 8):X7
```

where X5cap = factor(X5 == 2000), X1nz = factor(X1 != 0), X9nz = factor(X9 != 0).

**Post-processing:** (a')+(b). Predictions for X30 == 0 rows are set to -1.0924, the minimum of y
in the training data, and every prediction below -1.0924 is raised to -1.0924.

**CV MSE 0.2594, SE 0.0441**

| F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 | F10 |
|---|---|---|---|---|---|---|---|---|---|
| 0.1984 | 0.4365 | 0.5403 | 0.3241 | 0.1060 | 0.1881 | 0.2399 | 0.2206 | 0.0986 | 0.2410 |

**Submission:** `GAM/submission_gam.csv`, fit on all 200 rows. It has 8000 rows with ids matching
the test set and no missing values. Predictions range from -1.0924 to 2.8857; 753 rows sit at the
floor, including all 276 X30 == 0 rows.

This is the lowest CV MSE so far, compared with 0.3572 for the plain additive GAM, 0.3442 for the
random forest on S and 0.5713 for the linear baseline. However, it is the result of several
successive choices made on the same 10 folds (post-processing rule, interaction terms, shared df,
interaction 1 vs. 2). Each choice favours what happened to fit these folds, so 0.2594 is optimistic,
and the true gain over the simpler versions is likely smaller than the table differences suggest.
