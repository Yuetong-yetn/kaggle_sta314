# Boosting (gbm, gaussian) on variable set S with the fixed 10 folds.
# S = X7, X15, X17, X1, X14, X5, X3, X12, X9, X30; X3 and X30 as factors, others numeric.
# Grid: interaction.depth d in {1,2,3,4}, shrinkage lambda in {0.005, 0.01},
#       n.minobsinnode in {5, 10}, bag.fraction = 0.5; 5000 trees per fit, predictions for
#       B = 100, 200, ..., 5000. set.seed(314 + k) before every fit in fold k.
# Post-processing compared: none vs. (a')+(b):
#   (a') predictions for X30 == 0 rows set to min(training-fold y);
#   (b)  predictions below min(training-fold y) raised to that minimum.
# Selection (separately for each post-processing): min CV MSE, and 1-SE rule where, within the
# threshold, "simpler" = smallest d, then smallest B * lambda, then largest n.minobsinnode,
# then lowest CV MSE. No submission file is written.

suppressPackageStartupMessages(library(gbm))

args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("^--file=", "", args[grep("^--file=", args)])
root <- if (length(script_path) == 1) normalizePath(file.path(dirname(script_path), "..")) else getwd()
source(file.path(root, "10_fold", "cv_utils.R"))

S <- c("X7", "X15", "X17", "X1", "X14", "X5", "X3", "X12", "X9", "X30")
K <- 10
B_grid <- seq(100, 5000, by = 100)

train <- load_train(root)
folds <- load_folds(root)
train$X3 <- factor(train$X3, levels = c(0, 1, 3, 4))
train$X30 <- factor(train$X30, levels = c(0, 1))
dat <- train[, c("y", S)]

settings <- expand.grid(d = 1:4, lambda = c(0.005, 0.01), minobs = c(5, 10))
n_set <- nrow(settings)

# fold MSE arrays: [setting, B, fold]
mse_none <- array(NA_real_, c(n_set, length(B_grid), K))
mse_pp <- mse_none
n_clipped <- array(0L, c(n_set, length(B_grid), K))

for (k in seq_len(K)) {
  tr <- dat[folds != k, ]
  va <- dat[folds == k, ]
  y_floor <- min(tr$y)
  for (s in seq_len(n_set)) {
    set.seed(314 + k)
    fit <- gbm(y ~ ., data = tr, distribution = "gaussian", n.trees = max(B_grid),
               interaction.depth = settings$d[s], shrinkage = settings$lambda[s],
               bag.fraction = 0.5, n.minobsinnode = settings$minobs[s],
               train.fraction = 1, verbose = FALSE)
    pred <- predict(fit, newdata = va, n.trees = B_grid)          # rows x length(B_grid)
    pred_pp <- pred
    pred_pp[va$X30 == "0", ] <- y_floor
    n_clipped[s, , k] <- colSums(pred_pp < y_floor)
    pred_pp <- pmax(pred_pp, y_floor)
    mse_none[s, , k] <- colMeans((va$y - pred)^2)
    mse_pp[s, , k] <- colMeans((va$y - pred_pp)^2)
  }
  cat("Fold", k, "done\n")
}

make_table <- function(mse) {
  rows <- expand.grid(B_idx = seq_along(B_grid), s = seq_len(n_set))
  data.frame(
    d = settings$d[rows$s], lambda = settings$lambda[rows$s], minobs = settings$minobs[rows$s],
    B = B_grid[rows$B_idx],
    cv_mse = mapply(function(s, b) mean(mse[s, b, ]), rows$s, rows$B_idx),
    se = mapply(function(s, b) sd(mse[s, b, ]) / sqrt(K), rows$s, rows$B_idx),
    s = rows$s, b = rows$B_idx
  )
}
select <- function(tab) {
  i_min <- which.min(tab$cv_mse)
  thr <- tab$cv_mse[i_min] + tab$se[i_min]
  ok <- which(tab$cv_mse <= thr)
  o <- ok[order(tab$d[ok], tab$B[ok] * tab$lambda[ok], -tab$minobs[ok], tab$cv_mse[ok])]
  list(i_min = i_min, i_1se = o[1], threshold = thr)
}
paired <- function(a, b) {
  d <- a - b
  c(mean_diff = mean(d), se_diff = sd(d) / sqrt(K), folds_better = sum(d < 0))
}
show <- function(tab, i) {
  sprintf("d = %d, lambda = %g, minobs = %d, B = %d: CV MSE = %.4f, SE = %.4f",
          tab$d[i], tab$lambda[i], tab$minobs[i], tab$B[i], tab$cv_mse[i], tab$se[i])
}

tab_none <- make_table(mse_none)
tab_pp <- make_table(mse_pp)
sel_none <- select(tab_none)
sel_pp <- select(tab_pp)

# Best B within each of the 16 settings
best_per_setting <- function(tab) {
  do.call(rbind, lapply(seq_len(n_set), function(s) {
    t <- tab[tab$s == s, ]
    i <- which.min(t$cv_mse)
    data.frame(d = t$d[i], lambda = t$lambda[i], minobs = t$minobs[i], best_B = t$B[i],
               cv_mse = round(t$cv_mse[i], 4), se = round(t$se[i], 4),
               cv_B1000 = round(t$cv_mse[t$B == 1000], 4), cv_B5000 = round(t$cv_mse[t$B == 5000], 4))
  }))
}
cat("\n== Best B per setting, no post-processing ==\n")
print(best_per_setting(tab_none), row.names = FALSE)
cat("\n== Best B per setting, (a')+(b) ==\n")
print(best_per_setting(tab_pp), row.names = FALSE)

cat("\n== Selection, no post-processing ==\n")
cat("Min-CV:", show(tab_none, sel_none$i_min), "\n")
cat(sprintf("1-SE threshold = %.4f\n", sel_none$threshold))
cat("1-SE:  ", show(tab_none, sel_none$i_1se), "\n")
cat("\n== Selection, (a')+(b) ==\n")
cat("Min-CV:", show(tab_pp, sel_pp$i_min), "\n")
cat(sprintf("1-SE threshold = %.4f\n", sel_pp$threshold))
cat("1-SE:  ", show(tab_pp, sel_pp$i_1se), "\n")

fold_vec <- function(mse, tab, i) mse[tab$s[i], tab$b[i], ]
sel_folds <- rbind(
  none_min = fold_vec(mse_none, tab_none, sel_none$i_min),
  none_1se = fold_vec(mse_none, tab_none, sel_none$i_1se),
  pp_min   = fold_vec(mse_pp, tab_pp, sel_pp$i_min),
  pp_1se   = fold_vec(mse_pp, tab_pp, sel_pp$i_1se)
)
colnames(sel_folds) <- paste0("F", seq_len(K))
cat("\n== Fold-wise MSE of selected combinations ==\n")
print(round(sel_folds, 4))

cat("\n== Paired comparisons ==\n")
pc <- rbind(
  `none: 1-SE minus min-CV` = paired(sel_folds["none_1se", ], sel_folds["none_min", ]),
  `pp: 1-SE minus min-CV` = paired(sel_folds["pp_1se", ], sel_folds["pp_min", ]),
  `pp min-CV combo: pp minus none` = paired(sel_folds["pp_min", ],
                                            fold_vec(mse_none, tab_pp, sel_pp$i_min)),
  `none min-CV combo: pp minus none` = paired(fold_vec(mse_pp, tab_none, sel_none$i_min),
                                              sel_folds["none_min", ])
)
print(round(pc, 4))
cat(sprintf("\nCV MSE without post-processing at the (a')+(b) min-CV combination: %.4f\n",
            mean(fold_vec(mse_none, tab_pp, sel_pp$i_min))))
cat(sprintf("CV MSE with (a')+(b) at the no-post-processing min-CV combination: %.4f\n",
            mean(fold_vec(mse_pp, tab_none, sel_none$i_min))))

cat("\nValidation predictions below the training-fold minimum (after (a'), before (b)),",
    "summed over folds, at the selected combinations:\n")
cat("  none min-CV combo:", sum(n_clipped[tab_none$s[sel_none$i_min], tab_none$b[sel_none$i_min], ]), "\n")
cat("  pp min-CV combo:  ", sum(n_clipped[tab_pp$s[sel_pp$i_min], tab_pp$b[sel_pp$i_min], ]), "\n")

# CV curve summary for every setting: CV MSE at selected B values
cat("\n== CV MSE (no post-processing) at B = 500, 1000, 2000, 3000, 4000, 5000 ==\n")
curve <- do.call(rbind, lapply(seq_len(n_set), function(s) {
  t <- tab_none[tab_none$s == s, ]
  c(d = settings$d[s], lambda = settings$lambda[s], minobs = settings$minobs[s],
    round(t$cv_mse[match(c(500, 1000, 2000, 3000, 4000, 5000), t$B)], 4))
}))
colnames(curve)[4:9] <- paste0("B", c(500, 1000, 2000, 3000, 4000, 5000))
print(curve)
cat("\n== CV MSE ((a')+(b)) at B = 500, 1000, 2000, 3000, 4000, 5000 ==\n")
curve_pp <- do.call(rbind, lapply(seq_len(n_set), function(s) {
  t <- tab_pp[tab_pp$s == s, ]
  c(d = settings$d[s], lambda = settings$lambda[s], minobs = settings$minobs[s],
    round(t$cv_mse[match(c(500, 1000, 2000, 3000, 4000, 5000), t$B)], 4))
}))
colnames(curve_pp)[4:9] <- paste0("B", c(500, 1000, 2000, 3000, 4000, 5000))
print(curve_pp)
