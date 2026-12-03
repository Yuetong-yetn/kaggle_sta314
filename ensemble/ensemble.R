# Ensembles built only from the existing out-of-fold predictions in final/oof_predictions.csv
# (no model is retrained). Model pool: gam, rf, gbm, bart, gamlog_m2_qp.
# 1. Simple averages of every pair and every triple of models, followed by post-processing (a')+(b):
#      (a') X30 == 0 rows set to min(training-fold y); (b) predictions below that minimum raised to it.
#    CV MSE = mean fold MSE, SE = sd / sqrt(10).
# 2. Weighted averages of every pair: w * first + (1 - w) * second, w in {0, 0.1, ..., 1}, then (a')+(b).
#    Nested selection: for fold k, w is the value with the lowest mean fold MSE over the other 9 folds
#    (ties: smallest w); fold k's MSE is then computed with that w. Nested CV MSE = mean of these.
# 3. The 3 best combinations (simple and weighted ranked together) are compared with the best single
#    model by paired fold differences.
# No submission file is written.

args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("^--file=", "", args[grep("^--file=", args)])
root <- if (length(script_path) == 1) normalizePath(file.path(dirname(script_path), "..")) else getwd()
source(file.path(root, "10_fold", "cv_utils.R"))

K <- 10
pool <- c("gam", "rf", "gbm", "bart", "gamlog_m2_qp")
oof <- read.csv(file.path(root, "final", "oof_predictions.csv"))
train <- load_train(root)
stopifnot(identical(oof$row, seq_len(nrow(train))), all(abs(oof$y - train$y) < 1e-12),
          all(pool %in% names(oof)))
y <- oof$y
fold <- oof$fold
x30_zero <- train$X30 == 0
# training-fold minimum of y for every row (minimum over the rows outside its fold)
floor_row <- sapply(fold, function(k) min(y[fold != k]))

post_process <- function(pred) {
  pred[x30_zero] <- floor_row[x30_zero]
  pmax(pred, floor_row)
}
fold_mse_of <- function(pred) as.numeric(tapply((y - pred)^2, fold, mean))
summ <- function(fm) c(cv_mse = mean(fm), se = sd(fm) / sqrt(K))

# ---- Single models (reference) ----
single_fm <- sapply(pool, function(m) fold_mse_of(oof[[m]]))
single_tab <- data.frame(model = pool, t(apply(single_fm, 2, summ)), row.names = NULL)
cat("== Single models ==\n")
print(transform(single_tab, cv_mse = round(cv_mse, 4), se = round(se, 4)), row.names = FALSE)
best_single <- single_tab$model[which.min(single_tab$cv_mse)]
cat("Best single model:", best_single, "\n")

# ---- 1. Simple averages ----
combos <- c(combn(pool, 2, simplify = FALSE), combn(pool, 3, simplify = FALSE))
n_changed <- integer(length(combos))
simple_fm <- sapply(seq_along(combos), function(j) {
  raw <- rowMeans(oof[, combos[[j]]])
  pp <- post_process(raw)
  n_changed[j] <<- sum(abs(pp - raw) > 1e-12)
  fold_mse_of(pp)
})
colnames(simple_fm) <- sapply(combos, paste, collapse = " + ")
simple_tab <- data.frame(combination = colnames(simple_fm), n_models = lengths(combos),
                         t(apply(simple_fm, 2, summ)), pp_changed = n_changed, row.names = NULL)
simple_tab <- simple_tab[order(simple_tab$cv_mse), ]
cat("\n== Simple averages with (a')+(b), sorted by CV MSE ==\n")
print(transform(simple_tab, cv_mse = round(cv_mse, 4), se = round(se, 4)), row.names = FALSE)

# ---- 2. Weighted averages of pairs, nested selection of w ----
w_grid <- seq(0, 1, by = 0.1)
pairs <- combn(pool, 2, simplify = FALSE)
weighted_fm <- matrix(NA_real_, K, length(pairs))
w_chosen <- matrix(NA_real_, K, length(pairs))
w_changed <- integer(length(pairs))
for (j in seq_along(pairs)) {
  a <- oof[[pairs[[j]][1]]]
  b <- oof[[pairs[[j]][2]]]
  # fold MSE for every w (rows = folds, columns = w)
  fm_w <- sapply(w_grid, function(w) {
    raw <- w * a + (1 - w) * b
    pp <- post_process(raw)
    w_changed[j] <<- w_changed[j] + sum(abs(pp - raw) > 1e-12)
    fold_mse_of(pp)
  })
  for (k in seq_len(K)) {
    inner <- colMeans(fm_w[-k, , drop = FALSE])
    i_best <- which(inner == min(inner))[1]
    w_chosen[k, j] <- w_grid[i_best]
    weighted_fm[k, j] <- fm_w[k, i_best]
  }
}
pair_names <- sapply(pairs, function(p) sprintf("%s (w) + %s (1 - w)", p[1], p[2]))
colnames(weighted_fm) <- colnames(w_chosen) <- pair_names
weighted_tab <- data.frame(combination = pair_names, t(apply(weighted_fm, 2, summ)),
                           w_folds = apply(w_chosen, 2, function(w) paste(sprintf("%.1f", w), collapse = " ")),
                           pp_changed = w_changed, row.names = NULL)
weighted_tab <- weighted_tab[order(weighted_tab$cv_mse), ]
cat("\n== Weighted averages (pairs), nested CV, sorted by nested CV MSE ==\n")
cat("w = weight of the first model; w_folds = w chosen for folds 1..10\n")
print(transform(weighted_tab, cv_mse = round(cv_mse, 4), se = round(se, 4)), row.names = FALSE)

# ---- 3. Top 3 combinations vs. best single model ----
all_fm <- cbind(simple_fm, weighted_fm)
all_tab <- rbind(data.frame(combination = colnames(simple_fm), type = "simple",
                            cv_mse = colMeans(simple_fm), row.names = NULL),
                 data.frame(combination = pair_names, type = "weighted (nested)",
                            cv_mse = colMeans(weighted_fm), row.names = NULL))
top3 <- all_tab[order(all_tab$cv_mse), ][1:3, ]
ref <- single_fm[, best_single]
cmp <- do.call(rbind, lapply(seq_len(3), function(i) {
  col <- if (top3$type[i] == "simple") simple_fm[, top3$combination[i]] else weighted_fm[, top3$combination[i]]
  d <- col - ref
  data.frame(rank = i, combination = top3$combination[i], type = top3$type[i],
             cv_mse = round(mean(col), 4), se = round(sd(col) / sqrt(K), 4),
             mean_diff = round(mean(d), 4), paired_se = round(sd(d) / sqrt(K), 4),
             folds_combination_better = sum(d < 0))
}))
cat(sprintf("\n== Top 3 combinations minus best single model (%s, CV MSE %.4f) ==\n",
            best_single, mean(ref)))
print(cmp, row.names = FALSE)

cat("\n== Fold-wise MSE: best single model and top 3 combinations ==\n")
ft <- rbind(ref, sapply(seq_len(3), function(i) {
  if (top3$type[i] == "simple") simple_fm[, top3$combination[i]] else weighted_fm[, top3$combination[i]]
}) |> t())
rownames(ft) <- c(best_single, paste0("top", 1:3))
colnames(ft) <- paste0("F", seq_len(K))
print(round(ft, 4))
