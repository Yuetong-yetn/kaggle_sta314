# Variable selection using the fixed 10 folds (10_fold/folds.csv).
# Within the training part of each outer fold:
#   (a) Forward stepwise selection (linear model), sizes 1..32, validation MSE per size
#   (b) Lasso (glmnet, standardize = TRUE), lambda chosen by inner 10-fold cv.glmnet
#   (c) Random forest on all 32 predictors, ntree = 1000, default mtry,
#       permutation importance (unscaled increase in MSE)
# Seeds: outer fold k uses set.seed(314 + k) before inner CV and before the random forest.
# All predictors are treated as numeric.

suppressPackageStartupMessages({
  library(leaps)
  library(glmnet)
  library(randomForest)
})

args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("^--file=", "", args[grep("^--file=", args)])
root <- if (length(script_path) == 1) normalizePath(file.path(dirname(script_path), "..")) else getwd()
source(file.path(root, "10_fold", "cv_utils.R"))

train <- load_train(root)
folds <- load_folds(root)
x_names <- setdiff(names(train), "y")
p <- length(x_names)
K <- 10

predict_regsubsets <- function(fit, newdata, id) {
  coefs <- coef(fit, id = id)
  mm <- model.matrix(y ~ ., data = newdata)
  drop(mm[, names(coefs), drop = FALSE] %*% coefs)
}

fwd_val_mse <- matrix(NA_real_, nrow = K, ncol = p)
lasso_sel_min <- matrix(0L, nrow = K, ncol = p, dimnames = list(NULL, x_names))
lasso_sel_1se <- matrix(0L, nrow = K, ncol = p, dimnames = list(NULL, x_names))
lasso_lambda <- data.frame(fold = 1:K, lambda_min = NA_real_, lambda_1se = NA_real_,
                           n_min = NA_integer_, n_1se = NA_integer_)
rf_imp <- matrix(NA_real_, nrow = K, ncol = p, dimnames = list(NULL, x_names))

for (k in seq_len(K)) {
  tr <- train[folds != k, ]
  va <- train[folds == k, ]

  # (a) Forward stepwise
  fwd <- regsubsets(y ~ ., data = tr, nvmax = p, method = "forward")
  for (s in seq_len(p)) {
    fwd_val_mse[k, s] <- mean((va$y - predict_regsubsets(fwd, va, s))^2)
  }

  # (b) Lasso with inner 10-fold CV
  set.seed(314 + k)
  x_tr <- as.matrix(tr[, x_names])
  cvl <- cv.glmnet(x_tr, tr$y, alpha = 1, nfolds = 10, standardize = TRUE)
  b_min <- as.matrix(coef(cvl, s = "lambda.min"))[x_names, 1]
  b_1se <- as.matrix(coef(cvl, s = "lambda.1se"))[x_names, 1]
  lasso_sel_min[k, ] <- as.integer(b_min != 0)
  lasso_sel_1se[k, ] <- as.integer(b_1se != 0)
  lasso_lambda[k, 2:5] <- c(cvl$lambda.min, cvl$lambda.1se, sum(b_min != 0), sum(b_1se != 0))

  # (c) Random forest
  set.seed(314 + k)
  rf <- randomForest(y ~ ., data = tr, ntree = 1000, importance = TRUE)
  rf_imp[k, ] <- importance(rf, type = 1, scale = FALSE)[x_names, 1]

  cat("Fold", k, "done\n")
}

# ---- (a) Forward stepwise: CV MSE by size ----
fwd_table <- data.frame(
  param = seq_len(p),
  cv_mse = colMeans(fwd_val_mse),
  se = apply(fwd_val_mse, 2, sd) / sqrt(K)
)
size_min <- fwd_table$param[which.min(fwd_table$cv_mse)]
size_1se <- one_se_select(fwd_table, complexity = fwd_table$param)$param

cat("\n== (a) Forward stepwise: CV MSE by model size ==\n")
print(transform(fwd_table, cv_mse = round(cv_mse, 4), se = round(se, 4)), row.names = FALSE)
cat(sprintf("\nMin-CV size = %d (CV MSE = %.4f, SE = %.4f)\n", size_min,
            fwd_table$cv_mse[size_min], fwd_table$se[size_min]))
cat(sprintf("1-SE threshold = %.4f\n", fwd_table$cv_mse[size_min] + fwd_table$se[size_min]))
cat(sprintf("1-SE size = %d (CV MSE = %.4f, SE = %.4f)\n", size_1se,
            fwd_table$cv_mse[size_1se], fwd_table$se[size_1se]))

# Forward path on the full training data: variable added at each step
fwd_full <- regsubsets(y ~ ., data = train, nvmax = p, method = "forward")
which_mat <- summary(fwd_full)$which[, x_names]
added <- character(p)
for (s in seq_len(p)) {
  prev <- if (s == 1) rep(FALSE, p) else which_mat[s - 1, ]
  added[s] <- x_names[which_mat[s, ] & !prev]
}
cat("\n== (a) Forward path on full data: variable added at each step (1-15) ==\n")
print(data.frame(step = 1:15, added = added[1:15]), row.names = FALSE)

# ---- (b) Lasso: selection counts ----
lasso_counts <- data.frame(
  variable = x_names,
  count_lambda_min = colSums(lasso_sel_min),
  count_lambda_1se = colSums(lasso_sel_1se),
  row.names = NULL
)
lasso_counts <- lasso_counts[order(-lasso_counts$count_lambda_min, -lasso_counts$count_lambda_1se), ]
cat("\n== (b) Lasso: lambda and number of selected variables per fold ==\n")
print(transform(lasso_lambda, lambda_min = signif(lambda_min, 4), lambda_1se = signif(lambda_1se, 4)),
      row.names = FALSE)
cat("\n== (b) Lasso: times selected (non-zero coefficient) out of 10 folds ==\n")
print(lasso_counts, row.names = FALSE)

# ---- (c) Random forest: importance summary ----
rf_rank <- t(apply(-rf_imp, 1, rank, ties.method = "min"))  # rank 1 = most important
rf_summary <- data.frame(
  variable = x_names,
  mean_importance = colMeans(rf_imp),
  mean_rank = colMeans(rf_rank),
  min_rank = apply(rf_rank, 2, min),
  max_rank = apply(rf_rank, 2, max),
  row.names = NULL
)
rf_summary <- rf_summary[order(rf_summary$mean_rank), ]
cat("\n== (c) Random forest: permutation importance (unscaled %IncMSE) across 10 folds ==\n")
print(transform(rf_summary, mean_importance = round(mean_importance, 4), mean_rank = round(mean_rank, 1)),
      row.names = FALSE)
