# Effect of adding a rain variable (X4) to two models, with settings identical to before
# (variable set S, fixed 10 folds, set.seed(314 + fold) in fold k, post-processing as before):
#   (a) gamlog_m2_qp (best log-link GAM in gam_log/gam_log.R) + I(X4 > 0)
#   (b) random forest, ntree = 1000, mtry = 9, variables S + X4 (raw numeric), (a')+(b)
# Reports: CV MSE before/after and paired comparisons (after minus before); number of rows with
# X4 > 0 in training and test data; for the X4 > 0 test rows, the mean prediction before and after
# (models refit on all training rows with set.seed(314)); and, to judge whether the rain rows get
# lower and more sensible predictions, the out-of-fold predictions on the training rows with X4 > 0
# compared with their observed y.
# "Before" out-of-fold predictions are read from final/oof_predictions.csv (columns gamlog_m2_qp, rf).

suppressPackageStartupMessages({
  library(mgcv)
  library(randomForest)
})

args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("^--file=", "", args[grep("^--file=", args)])
root <- if (length(script_path) == 1) normalizePath(file.path(dirname(script_path), "..")) else getwd()
source(file.path(root, "10_fold", "cv_utils.R"))

K <- 10
S <- c("X7", "X15", "X17", "X1", "X14", "X5", "X3", "X12", "X9", "X30")
prep <- function(d) {
  d$X3 <- factor(d$X3, levels = c(0, 1, 3, 4))
  d$X30 <- factor(d$X30, levels = c(0, 1))
  d
}
train <- prep(load_train(root))
test <- prep(load_test(root))
folds <- load_folds(root)
oof <- read.csv(file.path(root, "final", "oof_predictions.csv"))
stopifnot(identical(oof$row, seq_len(nrow(train))), all(abs(oof$y - train$y) < 1e-12))

# ---- Model definitions ----
rhs_m2 <- paste("s(X15, bs = \"cc\", k = 12) + s(X7) + s(X17) + s(X14) + s(X5) + s(X12) +",
                "I(X5 == 2000) + I(X1 > 0) + X1 + factor(X3) + I(X9 > 0) +",
                "ti(X15, X7, bs = c(\"cc\", \"tp\"))")
rhs_m2_rain <- paste(rhs_m2, "+ I(X4 > 0)")
knots_x15 <- list(X15 = c(-0.5, 23.5))

fit_gamlog <- function(rhs) function(tr, newdata) {
  y_floor <- min(tr$y)
  d <- tr[tr$X30 != "0", ]
  d$z <- d$y - y_floor
  fit <- gam(as.formula(paste("z ~", rhs)), data = d, family = quasipoisson(link = "log"),
             method = "REML", knots = knots_x15)
  pred <- as.numeric(predict(fit, newdata = newdata, type = "response")) + y_floor
  pred[newdata$X30 == "0"] <- y_floor
  pmax(pred, y_floor)
}
fit_rf <- function(vars) function(tr, newdata) {
  y_floor <- min(tr$y)
  fit <- randomForest(x = tr[, vars], y = tr$y, ntree = 1000, mtry = 9)
  pred <- predict(fit, newdata[, vars])
  pred[newdata$X30 == "0"] <- y_floor
  pmax(pred, y_floor)
}
models <- list(
  gamlog_before = fit_gamlog(rhs_m2),
  gamlog_after  = fit_gamlog(rhs_m2_rain),
  rf_before     = fit_rf(S),
  rf_after      = fit_rf(c(S, "X4"))
)

# ---- Cross-validation ----
oof_pred <- sapply(names(models), function(m) {
  p <- rep(NA_real_, nrow(train))
  for (fold in seq_len(K)) {
    idx <- which(folds == fold)
    set.seed(314 + fold)
    p[idx] <- models[[m]](train[-idx, ], train[idx, ])
  }
  p
})
# the "before" models must reproduce the stored out-of-fold predictions
stopifnot(max(abs(oof_pred[, "gamlog_before"] - oof$gamlog_m2_qp)) < 1e-8,
          max(abs(oof_pred[, "rf_before"] - oof$rf)) < 1e-8)
fold_mse <- apply(oof_pred, 2, function(p) tapply((train$y - p)^2, folds, mean))

cat("== CV MSE ==\n")
print(data.frame(model = colnames(fold_mse), cv_mse = round(colMeans(fold_mse), 4),
                 se = round(apply(fold_mse, 2, sd) / sqrt(K), 4), row.names = NULL), row.names = FALSE)
cat("\n== Paired comparisons (after minus before; negative = adding X4 helps) ==\n")
for (m in c("gamlog", "rf")) {
  d <- fold_mse[, paste0(m, "_after")] - fold_mse[, paste0(m, "_before")]
  cat(sprintf("%s: mean = %.4f, paired SE = %.4f, folds better = %d, folds equal = %d\n",
              m, mean(d), sd(d) / sqrt(K), sum(d < 0), sum(d == 0)))
}
fm <- t(fold_mse)
colnames(fm) <- paste0("F", seq_len(K))
cat("\n== Fold-wise MSE ==\n")
print(round(fm, 4))

# ---- Rain rows ----
rain_tr <- train$X4 > 0
rain_te <- test$X4 > 0
cat("\n== Rows with X4 > 0 ==\n")
cat(sprintf("Training: %d of %d (of which X30 == 0: %d); folds: %s\n", sum(rain_tr), nrow(train),
            sum(rain_tr & train$X30 == "0"), paste(tabulate(folds[rain_tr], K), collapse = " ")))
cat(sprintf("Test: %d of %d (of which X30 == 0: %d)\n", sum(rain_te), nrow(test),
            sum(rain_te & test$X30 == "0")))
cat(sprintf("X4 range, training X4 > 0: %.4f to %.4f; test X4 > 0: %.4f to %.4f\n",
            min(train$X4[rain_tr]), max(train$X4[rain_tr]), min(test$X4[rain_te]), max(test$X4[rain_te])))
cat(sprintf("Training y: mean on X4 > 0 rows = %.4f, mean on X4 == 0 rows = %.4f\n",
            mean(train$y[rain_tr]), mean(train$y[!rain_tr])))

cat("\n== Training rows with X4 > 0: out-of-fold predictions vs. observed y ==\n")
tr_tab <- data.frame(row = which(rain_tr), fold = folds[rain_tr], X4 = train$X4[rain_tr],
                     X30 = train$X30[rain_tr], y = train$y[rain_tr], round(oof_pred[rain_tr, ], 4))
tr_tab$y <- round(tr_tab$y, 4)
print(tr_tab, row.names = FALSE)
summ_rows <- t(sapply(colnames(oof_pred), function(m) {
  r <- train$y[rain_tr] - oof_pred[rain_tr, m]
  c(mean_pred = mean(oof_pred[rain_tr, m]), mean_y = mean(train$y[rain_tr]),
    mean_residual = mean(r), mse = mean(r^2))
}))
print(round(summ_rows, 4))
cat(sprintf("Rows where after < before: gamlog %d of %d, rf %d of %d\n",
            sum(oof_pred[rain_tr, "gamlog_after"] < oof_pred[rain_tr, "gamlog_before"] - 1e-12), sum(rain_tr),
            sum(oof_pred[rain_tr, "rf_after"] < oof_pred[rain_tr, "rf_before"] - 1e-12), sum(rain_tr)))

# ---- Test set: refit on all training rows ----
test_pred <- sapply(names(models), function(m) {
  set.seed(314)
  models[[m]](train, test)
})
final_B <- read.csv(file.path(root, "final", "final_B.csv"))
stopifnot(max(abs(test_pred[, "rf_before"] - final_B$y)) < 1e-8)
cat("\n== Test predictions (models refit on all training rows, set.seed(314)) ==\n")
te_tab <- t(sapply(colnames(test_pred), function(m) {
  p <- test_pred[, m]
  c(mean_X4_pos = mean(p[rain_te]), mean_X4_pos_X30_1 = mean(p[rain_te & test$X30 == "1"]),
    mean_X4_zero = mean(p[!rain_te]), mean_all = mean(p))
}))
print(round(te_tab, 4))
for (m in c("gamlog", "rf")) {
  b <- test_pred[rain_te, paste0(m, "_before")]
  a <- test_pred[rain_te, paste0(m, "_after")]
  cat(sprintf("%s, X4 > 0 test rows: mean change (after - before) = %.4f; lower after: %d of %d\n",
              m, mean(a - b), sum(a < b - 1e-12), sum(rain_te)))
  b0 <- test_pred[!rain_te, paste0(m, "_before")]
  a0 <- test_pred[!rain_te, paste0(m, "_after")]
  cat(sprintf("%s, X4 == 0 test rows: mean change (after - before) = %.4f\n", m, mean(a0 - b0)))
}

# Coefficient of I(X4 > 0) in the log-link GAM fitted on all training rows
d_all <- train[train$X30 != "0", ]
d_all$z <- d_all$y - min(train$y)
g_all <- gam(as.formula(paste("z ~", rhs_m2_rain)), data = d_all, family = quasipoisson(link = "log"),
             method = "REML", knots = knots_x15)
ct <- summary(g_all)$p.table
cat("\n== I(X4 > 0) in the log-link GAM (all training rows with X30 != 0) ==\n")
print(round(ct[grep("X4", rownames(ct)), , drop = FALSE], 4))
cat(sprintf("Multiplicative effect on E(z): exp(coef) = %.4f\n", exp(ct[grep("X4", rownames(ct)), 1])))

# Random forest variable importance of X4 (all training rows)
set.seed(314)
rf_all <- randomForest(x = train[, c(S, "X4")], y = train$y, ntree = 1000, mtry = 9, importance = TRUE)
imp <- importance(rf_all, type = 1, scale = FALSE)
cat("\n== Random forest permutation importance (unscaled %IncMSE), S + X4 ==\n")
print(round(imp[order(-imp[, 1]), , drop = FALSE], 4))
