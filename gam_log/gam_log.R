# Log-link GAMs with mgcv on variable set S, fixed 10 folds, set.seed(314 + fold) in fold k.
# Response z = y - min(training-fold y), so the floor of y is shifted to 0.
# Training drops X30 == 0 rows (z is 0 for all of them, which makes log-link coefficients diverge).
# Prediction: X30 == 0 rows = training-fold minimum of y; other rows =
#   predict(type = "response") + training-fold minimum of y.
# Smoothness of every smooth term is chosen by REML (method = "REML"); no manual df.
#   M1: z ~ s(X15, bs = "cc", k = 12) + s(X7) + s(X17) + s(X14) + s(X5) + s(X12) + I(X5 == 2000)
#           + I(X1 > 0) + X1 + factor(X3) + I(X9 > 0), knots = list(X15 = c(-0.5, 23.5))
#   M2: M1 + ti(X15, X7, bs = c("cc", "tp"))
# Families: quasipoisson and tw() (Tweedie), both with log link.
# Control: M2 terms with the gaussian family fitted to y directly (same training rows,
#   X30 == 0 rows set to the training-fold minimum, other predictions below it raised to it).
# Reports: CV MSE and SE of each version; paired comparisons with the final GAM (final_A) and the
#   random forest (final_B) using their out-of-fold predictions in final/oof_predictions.csv;
#   for the best log-link version (lowest CV MSE), a refit on all training rows (set.seed(314)) and
#   the number of test predictions at the floor and the maximum test prediction.
# The out-of-fold predictions of each version are appended as new columns to
# final/oof_predictions.csv. No submission file is written.

suppressPackageStartupMessages(library(mgcv))

args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("^--file=", "", args[grep("^--file=", args)])
root <- if (length(script_path) == 1) normalizePath(file.path(dirname(script_path), "..")) else getwd()
source(file.path(root, "10_fold", "cv_utils.R"))
oof_path <- file.path(root, "final", "oof_predictions.csv")

K <- 10
prep <- function(d) {
  d$X3 <- factor(d$X3, levels = c(0, 1, 3, 4))
  d
}
train <- prep(load_train(root))
test <- prep(load_test(root))
folds <- load_folds(root)

rhs_m1 <- paste("s(X15, bs = \"cc\", k = 12) + s(X7) + s(X17) + s(X14) + s(X5) + s(X12) +",
                "I(X5 == 2000) + I(X1 > 0) + X1 + factor(X3) + I(X9 > 0)")
rhs_m2 <- paste(rhs_m1, "+ ti(X15, X7, bs = c(\"cc\", \"tp\"))")
knots_x15 <- list(X15 = c(-0.5, 23.5))

versions <- list(
  gamlog_m1_qp    = list(rhs = rhs_m1, family = quasipoisson(link = "log"), resp = "z"),
  gamlog_m1_tw    = list(rhs = rhs_m1, family = tw(link = "log"),           resp = "z"),
  gamlog_m2_qp    = list(rhs = rhs_m2, family = quasipoisson(link = "log"), resp = "z"),
  gamlog_m2_tw    = list(rhs = rhs_m2, family = tw(link = "log"),           resp = "z"),
  gamlog_m2_gauss = list(rhs = rhs_m2, family = gaussian(),                 resp = "y")
)
log_versions <- names(versions)[1:4]

n_warn <- setNames(integer(length(versions)), names(versions))

# Fit one version on tr (X30 == 0 rows removed inside) and predict newdata on the y scale.
fit_predict <- function(v, tr, newdata, name) {
  y_floor <- min(tr$y)
  fit_rows <- tr[tr$X30 != 0, ]
  fit_rows$z <- fit_rows$y - y_floor
  form <- as.formula(paste(v$resp, "~", v$rhs))
  fit <- withCallingHandlers(
    gam(form, data = fit_rows, family = v$family, method = "REML", knots = knots_x15),
    warning = function(w) {
      n_warn[[name]] <<- n_warn[[name]] + 1L
      invokeRestart("muffleWarning")
    })
  pred <- as.numeric(predict(fit, newdata = newdata, type = "response"))
  if (v$resp == "z") pred <- pred + y_floor
  pred[newdata$X30 == 0] <- y_floor
  pred <- pmax(pred, y_floor)
  list(pred = pred, fit = fit)
}

# ---- Cross-validation ----
oof_new <- matrix(NA_real_, nrow(train), length(versions), dimnames = list(NULL, names(versions)))
for (fold in seq_len(K)) {
  idx <- which(folds == fold)
  tr <- train[-idx, ]
  va <- train[idx, ]
  for (nm in names(versions)) {
    set.seed(314 + fold)
    oof_new[idx, nm] <- fit_predict(versions[[nm]], tr, va, nm)$pred
  }
}
stopifnot(!anyNA(oof_new))

fold_mse <- sapply(names(versions), function(nm)
  tapply((train$y - oof_new[, nm])^2, folds, mean))
cv_tab <- data.frame(version = names(versions), cv_mse = colMeans(fold_mse),
                     se = apply(fold_mse, 2, sd) / sqrt(K), fitting_warnings = n_warn,
                     row.names = NULL)
cat("== CV MSE by version ==\n")
print(transform(cv_tab, cv_mse = round(cv_mse, 4), se = round(se, 4)), row.names = FALSE)

fm <- t(fold_mse)
colnames(fm) <- paste0("F", seq_len(K))
cat("\n== Fold-wise MSE ==\n")
print(round(fm, 4))

# ---- Paired comparisons with the final GAM (A) and random forest (B) ----
oof <- read.csv(oof_path)
stopifnot(identical(oof$row, seq_len(nrow(train))), identical(as.integer(oof$fold), as.integer(folds)),
          all(abs(oof$y - train$y) < 1e-12))
ref_mse <- sapply(c(gam = "gam", rf = "rf"), function(m) tapply((oof$y - oof[[m]])^2, oof$fold, mean))
stopifnot(round(mean(ref_mse[, "gam"]), 4) == 0.2594, round(mean(ref_mse[, "rf"]), 4) == 0.2633)
pair_tab <- do.call(rbind, lapply(names(versions), function(nm) {
  do.call(rbind, lapply(c("gam", "rf"), function(r) {
    d <- fold_mse[, nm] - ref_mse[, r]
    data.frame(comparison = paste(nm, "minus", c(gam = "final GAM (A)", rf = "random forest (B)")[[r]]),
               mean_diff = round(mean(d), 4), paired_se = round(sd(d) / sqrt(K), 4),
               folds_version_better = sum(d < 0))
  }))
}))
cat("\n== Paired comparisons (version minus reference; negative = version better) ==\n")
print(pair_tab, row.names = FALSE)

# Control: log link vs. gaussian with the same M2 terms
cat("\n== M2 log-link versions minus gaussian control ==\n")
for (nm in c("gamlog_m2_qp", "gamlog_m2_tw")) {
  d <- fold_mse[, nm] - fold_mse[, "gamlog_m2_gauss"]
  cat(sprintf("%s minus gamlog_m2_gauss: mean = %.4f, paired SE = %.4f, folds better = %d\n",
              nm, mean(d), sd(d) / sqrt(K), sum(d < 0)))
}

# ---- Append out-of-fold predictions to final/oof_predictions.csv ----
existing <- intersect(names(versions), names(oof))
if (length(existing)) {
  # re-run: the columns must be reproduced exactly, otherwise stop without writing
  stopifnot(all(abs(as.matrix(oof[, existing]) - oof_new[, existing]) < 1e-10))
  oof[, existing] <- NULL
}
oof <- cbind(oof, as.data.frame(oof_new))
write.csv(oof, oof_path, row.names = FALSE)
chk <- read.csv(oof_path)
stopifnot(nrow(chk) == 200, all(names(versions) %in% names(chk)))
for (nm in names(versions)) {
  stopifnot(abs(mean(tapply((chk$y - chk[[nm]])^2, chk$fold, mean)) - cv_tab$cv_mse[cv_tab$version == nm]) < 1e-10)
}
cat(sprintf("\nAppended %d columns to %s; columns now: %s\n", length(versions), oof_path,
            paste(names(chk), collapse = ", ")))

# ---- Best log-link version: refit on all training rows, predict the test set ----
best <- log_versions[which.min(cv_tab$cv_mse[match(log_versions, cv_tab$version)])]
set.seed(314)
res_all <- fit_predict(versions[[best]], train, test, best)
p <- res_all$pred
y_min_all <- min(train$y)
cat(sprintf("\n== Best log-link version: %s (refit on all training rows with X30 != 0) ==\n", best))
cat(sprintf("Test predictions at the floor (%.4f): %d of %d (X30 == 0 rows: %d)\n", y_min_all,
            sum(abs(p - y_min_all) < 1e-12), length(p), sum(test$X30 == 0)))
cat(sprintf("Smallest test prediction among X30 != 0 rows: %.4f\n", min(p[test$X30 != 0])))
cat(sprintf("Maximum test prediction: %.4f (training max of y: %.4f)\n", max(p), max(train$y)))
