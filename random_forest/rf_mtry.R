# Random forest on variable set S with the fixed 10 folds.
# S = X7, X15, X17, X1, X14, X5, X3, X12, X9, X30 (p = 10); X3 and X30 as factors, others numeric.
# mtry = 1..10 (mtry = 10 is bagging), ntree = 1000, set.seed(314 + k) before each fit in fold k.
# Post-processing compared: none vs. (a')+(b):
#   (a') predictions for X30 == 0 rows set to min(training-fold y);
#   (b)  predictions below min(training-fold y) raised to that minimum.
# mtry selection: min CV and 1-SE (simplest = smallest mtry), under each post-processing.
# No submission file is written.

suppressPackageStartupMessages(library(randomForest))

args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("^--file=", "", args[grep("^--file=", args)])
root <- if (length(script_path) == 1) normalizePath(file.path(dirname(script_path), "..")) else getwd()
source(file.path(root, "10_fold", "cv_utils.R"))

S <- c("X7", "X15", "X17", "X1", "X14", "X5", "X3", "X12", "X9", "X30")
p <- length(S)
K <- 10

train <- load_train(root)
folds <- load_folds(root)
train$X3 <- factor(train$X3, levels = c(0, 1, 3, 4))
train$X30 <- factor(train$X30, levels = c(0, 1))

mse_none <- matrix(NA_real_, K, p, dimnames = list(paste0("F", 1:K), paste0("mtry", 1:p)))
mse_pp <- mse_none
n_changed_pp <- matrix(0L, K, p)

for (k in seq_len(K)) {
  tr <- train[folds != k, ]
  va <- train[folds == k, ]
  y_floor <- min(tr$y)
  for (m in seq_len(p)) {
    set.seed(314 + k)
    fit <- randomForest(x = tr[, S], y = tr$y, ntree = 1000, mtry = m)
    pred <- predict(fit, va[, S])
    pred_pp <- pred
    pred_pp[va$X30 == "0"] <- y_floor
    pred_pp <- pmax(pred_pp, y_floor)
    n_changed_pp[k, m] <- sum(pred_pp != pred)
    mse_none[k, m] <- mean((va$y - pred)^2)
    mse_pp[k, m] <- mean((va$y - pred_pp)^2)
  }
  cat("Fold", k, "done\n")
}

summarise <- function(mse) {
  data.frame(mtry = 1:p, cv_mse = colMeans(mse), se = apply(mse, 2, sd) / sqrt(K), row.names = NULL)
}
select_mtry <- function(tab) {
  i_min <- which.min(tab$cv_mse)
  thr <- tab$cv_mse[i_min] + tab$se[i_min]
  c(min = tab$mtry[i_min], one_se = min(tab$mtry[tab$cv_mse <= thr]), threshold = thr)
}
paired <- function(a, b) {
  d <- a - b
  c(mean_diff = mean(d), se_diff = sd(d) / sqrt(K), folds_better = sum(d < 0))
}

tab_none <- summarise(mse_none)
tab_pp <- summarise(mse_pp)
pp_vs_none <- t(sapply(1:p, function(m) paired(mse_pp[, m], mse_none[, m])))
out <- data.frame(mtry = 1:p,
                  cv_none = tab_none$cv_mse, se_none = tab_none$se,
                  cv_pp = tab_pp$cv_mse, se_pp = tab_pp$se,
                  pp_minus_none = pp_vs_none[, "mean_diff"], paired_se = pp_vs_none[, "se_diff"],
                  folds_pp_better = pp_vs_none[, "folds_better"])
cat("\n== CV MSE by mtry (mtry = 10 is bagging) ==\n")
num <- sapply(out, is.numeric)
out[num] <- lapply(out[num], function(x) round(x, 4))
print(out, row.names = FALSE)

sel_none <- select_mtry(tab_none)
sel_pp <- select_mtry(tab_pp)
cat(sprintf("\nNo post-processing: min-CV mtry = %d, 1-SE threshold = %.4f, 1-SE mtry = %d\n",
            sel_none[["min"]], sel_none[["threshold"]], sel_none[["one_se"]]))
cat(sprintf("(a')+(b):           min-CV mtry = %d, 1-SE threshold = %.4f, 1-SE mtry = %d\n",
            sel_pp[["min"]], sel_pp[["threshold"]], sel_pp[["one_se"]]))

cat("\n== Bagging (mtry = 10) minus selected mtry (paired) ==\n")
bag_rows <- rbind(
  none_vs_min = paired(mse_none[, p], mse_none[, sel_none[["min"]]]),
  none_vs_1se = paired(mse_none[, p], mse_none[, sel_none[["one_se"]]]),
  pp_vs_min   = paired(mse_pp[, p], mse_pp[, sel_pp[["min"]]]),
  pp_vs_1se   = paired(mse_pp[, p], mse_pp[, sel_pp[["one_se"]]])
)
print(round(bag_rows, 4))

cat("\n== Fold-wise MSE, no post-processing ==\n")
print(round(mse_none, 4))
cat("\n== Fold-wise MSE, (a')+(b) ==\n")
print(round(mse_pp, 4))
cat("\nValidation predictions changed by (a')+(b), summed over folds, per mtry:\n")
print(colSums(n_changed_pp))
cat("Training rows with X30 == 0 per fold:\n")
print(table(factor(folds[train$X30 == "0"], levels = 1:K)))
