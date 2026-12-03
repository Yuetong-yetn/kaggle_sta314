# Log-Link GAMs (mgcv)

## Setup

- Variable set S, fixed 10 folds (`10_fold/folds.csv`), `set.seed(314 + fold)` in fold k. Script:
  `gam_log/gam_log.R`. No submission file.
- Response z = y − min(training-fold y), so the floor sits at 0. Rows with X30 == 0 are dropped from
  training (their z is always 0, which makes log-link coefficients diverge).
- Prediction: X30 == 0 rows get the training-fold minimum of y. All other rows get
  `predict(type = "response")` + the training-fold minimum.
- The smoothness of every smooth term is chosen by REML (`method = "REML"`); no df was set by hand.
  - **M1:** s(X15, bs = "cc", k = 12) + s(X7) + s(X17) + s(X14) + s(X5) + s(X12) + I(X5 == 2000) +
    I(X1 > 0) + X1 + factor(X3) + I(X9 > 0). The X15 cycle is `knots = list(X15 = c(-0.5, 23.5))`,
    so hour 23 joins hour 0.
  - **M2:** M1 + ti(X15, X7, bs = c("cc", "tp")).
- Families: quasipoisson (qp) and Tweedie `tw()` (tw), both with log link.
- **Control (gauss):** M2 terms, gaussian family, fitted to y directly. It uses the same training
  rows, the same X30 == 0 rule, and clips other predictions below the minimum ((a')+(b)).
- References: the final GAM (A) and the random forest (B), using their out-of-fold predictions
  from `final/oof_predictions.csv`.
- No fit produced a warning.

## CV MSE

| Version | Model | Family | CV MSE | SE | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 | F10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gamlog_m1_qp    | M1 | quasipoisson | 0.2492 | 0.0418 | 0.1092 | 0.4368 | 0.3979 | 0.3448 | 0.0642 | 0.1144 | 0.2717 | 0.1804 | 0.2115 | 0.3606 |
| gamlog_m1_tw    | M1 | Tweedie      | 0.2468 | 0.0463 | 0.0735 | 0.4206 | 0.4367 | 0.3664 | 0.0858 | 0.1054 | 0.2809 | 0.1327 | 0.1843 | 0.3813 |
| gamlog_m2_qp    | M2 | quasipoisson | **0.2317** | 0.0432 | 0.0684 | 0.4215 | 0.3384 | 0.3131 | 0.0590 | 0.1144 | 0.2792 | 0.1929 | 0.1276 | 0.4027 |
| gamlog_m2_tw    | M2 | Tweedie      | 0.2353 | 0.0449 | 0.0684 | 0.4318 | 0.3428 | 0.3209 | 0.0763 | 0.1038 | 0.2970 | 0.1418 | 0.1507 | 0.4191 |
| gamlog_m2_gauss | M2 | gaussian (y) | 0.2398 | 0.0443 | 0.1971 | 0.4803 | 0.4298 | 0.3248 | 0.0737 | 0.1855 | 0.2764 | 0.1000 | 0.0897 | 0.2410 |
| Final GAM (A)   | –  | –            | 0.2594 | 0.0441 | 0.1984 | 0.4365 | 0.5403 | 0.3241 | 0.1060 | 0.1881 | 0.2399 | 0.2206 | 0.0986 | 0.2410 |
| Random forest (B) | – | –           | 0.2633 | 0.0480 | 0.1395 | 0.5245 | 0.4638 | 0.4445 | 0.1433 | 0.2091 | 0.1266 | 0.1788 | 0.1991 | 0.2035 |

All five versions have lower CV MSE than A and B. Adding the hour × X7 surface lowers CV MSE for
both families: from 0.2492 to 0.2317 with qp, and from 0.2468 to 0.2353 with tw. The two families
are close (within 0.004 for M2). The best version is **gamlog_m2_qp (0.2317)**. The fold pattern
differs from the gaussian fits. Against the control, the log-link versions are much better in folds
1 and 6 (all four), and the M2 versions also in fold 3. In folds 8–10, all four are clearly worse
(fold 10: 0.36–0.42 vs. 0.24).

## Paired comparisons

Each difference is the fold MSE of the version minus that of the reference; negative means the
version is better.

| Version | − A: mean diff | Paired SE | Folds better | − B: mean diff | Paired SE | Folds better |
|---|---|---|---|---|---|---|
| gamlog_m1_qp    | -0.0102 | 0.0268 | 5 / 10 | -0.0141 | 0.0302 | 6 / 10 |
| gamlog_m1_tw    | -0.0126 | 0.0280 | 6 / 10 | -0.0165 | 0.0318 | 8 / 10 |
| gamlog_m2_qp    | -0.0276 | 0.0311 | 7 / 10 | -0.0315 | 0.0370 | 7 / 10 |
| gamlog_m2_tw    | -0.0241 | 0.0337 | 7 / 10 | -0.0280 | 0.0381 | 8 / 10 |
| gamlog_m2_gauss | -0.0195 | 0.0174 | 7 / 10 | -0.0234 | 0.0264 | 7 / 10 |

| Log link vs. control (same M2 terms) | Mean diff | Paired SE | Folds better |
|---|---|---|---|
| gamlog_m2_qp − gamlog_m2_gauss | -0.0081 | 0.0278 | 6 / 10 |
| gamlog_m2_tw − gamlog_m2_gauss | -0.0046 | 0.0280 | 5 / 10 |

No log-link version beats A or B by more than one paired SE. The best one, gamlog_m2_qp, is
0.028 ± 0.031 better than A and 0.032 ± 0.037 better than B. Most of its gain over A is already
present in the gaussian control (0.0195 of 0.0276). The control is also the version closest to a
reliable gain (1.1 paired SE versus A, better in 7 folds). The log link adds only 0.005–0.008 on top
of the control, far below one paired SE (about 0.028), and wins only 5–6 folds. So the improvement
comes mainly from the mgcv specification, not from the log link.

That specification differs from A in several ways at once:

- REML smoothing;
- a cyclic X15 basis;
- a ti() surface instead of ns(X15, 8):X7;
- X30 == 0 rows dropped from training.

These comparisons cannot separate those four effects. The five versions were also compared on the
same folds, so the best of them carries some selection optimism. Within each version, though, the
smoothness was chosen by REML and not tuned on the folds.

## Best log-link version on the test set

gamlog_m2_qp was refit on all 200 training rows (rows with X30 == 0 dropped, `set.seed(314)`), then
used to predict the test set.

| Quantity | Value |
|---|---|
| Test predictions at the floor (-1.0924) | 276 of 8000 (all of them are the 276 X30 == 0 rows) |
| Smallest prediction among X30 == 1 rows | -1.0809 |
| Maximum test prediction | 3.5637 (training maximum of y: 3.9882) |

With the log link, the predicted z is always positive, so only the X30 == 0 rows sit exactly at the
floor. The other rows can get close to it (-1.0809) but do not need clipping. A put 753 test rows at
the floor; this version puts only 276, the same count as B. Its maximum (3.56) is much higher than
A (2.89) or B (2.84) and closer to the training maximum. So the multiplicative structure lets this
version reach high y values that the additive GAM and the forest shrink.

## Out-of-fold predictions

The five versions' out-of-fold predictions were appended to `final/oof_predictions.csv` as columns
`gamlog_m1_qp`, `gamlog_m1_tw`, `gamlog_m2_qp`, `gamlog_m2_tw` and `gamlog_m2_gauss`. Recomputing CV
MSE from the file reproduces the table above. The original columns (row, fold, y, gam, rf, gbm,
bart) are unchanged.

## Adding a rain indicator (X4)

Script: `gam_log/x4_rain.R`. Settings are identical to before: same folds, seeds and
post-processing. The "before" models reproduce the stored out-of-fold predictions and `final_B.csv`
exactly.

- (a) gamlog_m2_qp + I(X4 > 0).
- (b) Random forest, mtry 9, ntree 1000, with variables S + X4 (raw numeric).

| Rows with X4 > 0 | Count | X4 range | Note |
|---|---|---|---|
| Training | 14 of 200 | 0.3–3.5 | per fold: 0 2 0 2 1 0 2 1 4 2; none has X30 == 0 |
| Test | 397 of 8000 | 0.1–8.8 | none has X30 == 0 |

Rain is rare in training: three folds contain no rain row at all, and the test set reaches X4 values
2.5 times the training maximum. Training y averages -0.711 on rain rows versus 0.028 on dry rows.

**CV MSE**

| Model | Before | SE | After | SE | After − before | Paired SE | Folds better |
|---|---|---|---|---|---|---|---|
| (a) gamlog_m2_qp | 0.2317 | 0.0432 | 0.2319 | 0.0433 | +0.0002 | 0.0006 | 4 / 10 |
| (b) Random forest | 0.2633 | 0.0480 | 0.2677 | 0.0476 | +0.0045 | 0.0020 | 2 / 10 |

Adding X4 does not lower CV MSE for either model. For the GAM the change is negligible. For the
forest, CV MSE gets worse by 0.0045, which is 2.2 paired SE, in 8 of 10 folds. X4 has the lowest
forest permutation importance of the 11 variables (0.0004, against 0.0108 for the next, X9). Adding
it mainly replaces useful candidate variables at some splits.

**Rain rows**

| | Training rain rows: mean OOF prediction (observed y = -0.711) | MSE on these 14 rows | Test X4 > 0 rows: mean prediction | Test X4 == 0 rows: mean prediction |
|---|---|---|---|---|
| (a) before | -0.7174 | 0.0104 | -0.7852 | 0.0199 |
| (a) after  | -0.7092 | 0.0126 | -0.7726 | 0.0177 |
| (b) before | -0.6639 | 0.0409 | -0.6893 | 0.0385 |
| (b) after  | -0.6706 | 0.0404 | -0.6933 | 0.0394 |

(Test predictions come from models refit on all training rows with `set.seed(314)`.)

On the 397 test rain rows, adding X4 changes the mean prediction by +0.0126 for the GAM, which is
lower in only 3 rows. For the forest the change is -0.0040, lower in 242 rows.

**Are the rain-row predictions lower and more sensible after adding X4? No, not in a meaningful way.**

- **The models without X4 already handle rain well.** On the 14 training rain rows, their
  out-of-fold predictions average -0.717 (GAM) and -0.664 (forest), against an observed -0.711. On
  the test rain rows they predict about -0.79 and -0.69, versus about +0.02 to +0.04 on dry rows.
  The predictors in S already carry the rain information.
- **GAM:** adding I(X4 > 0) makes the rain predictions slightly higher, not lower. Its coefficient
  on all training rows is +0.056 (SE 0.183, p = 0.76), a multiplicative effect of 1.06 on E(z) that
  is indistinguishable from none. The MSE on the 14 rain rows rises from 0.0104 to 0.0126.
- **Forest:** adding X4 lowers the rain predictions by 0.004–0.007 on average and slightly reduces
  the bias on the training rain rows (-0.047 to -0.040). The gain is tiny (MSE 0.0409 to 0.0404) and
  is outweighed by the loss on the other rows.
- **Extrapolation:** a tree cannot distinguish X4 values above 3.5, so heavy test rain (up to 8.8) is
  treated like the heaviest training rain. The indicator in (a) avoids this but has no estimated
  effect.

Neither model should include X4. With 14 rain rows, this conclusion rests on a small sample, but the
direct check on those rows agrees with the CV result.
