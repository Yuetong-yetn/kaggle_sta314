# Baselines evaluated with the fixed 10 folds (10_fold/folds.csv):
#   1. Mean prediction
#   2. Linear regression on all 32 predictors
#   3. K-nn regression on all 32 predictors, standardized within each training fold, k = 1..50
# No submission files are written.

suppressPackageStartupMessages(library(caret))

args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("^--file=", "", args[grep("^--file=", args)])
root <- if (length(script_path) == 1) normalizePath(file.path(dirname(script_path), "..")) else getwd()
source(file.path(root, "10_fold", "cv_utils.R"))

train <- load_train(root)
folds <- load_folds(root)
x_names <- setdiff(names(train), "y")

print_res <- function(name, res) {
  cat(sprintf("\n== %s ==\nCV MSE = %.4f, SE = %.4f\nFold MSE: %s\n", name, res$cv_mse, res$se,
              paste(sprintf("%.4f", res$fold_mse), collapse = ", ")))
}

# ---- 1. Mean ----
res_mean <- cv_eval(function(tr, va) rep(mean(tr$y), nrow(va)), train, folds)
print_res("Mean prediction", res_mean)

# ---- 2. Linear regression (all 32 predictors, all numeric) ----
res_lm <- cv_eval(function(tr, va) predict(lm(y ~ ., data = tr), newdata = va), train, folds)
print_res("Linear regression (32 predictors)", res_lm)

# ---- 3. K-nn regression ----
# Standardize using training-fold mean and sd only; apply the same transform to the validation fold.
knn_fit_predict <- function(k) {
  function(tr, va) {
    mu <- colMeans(tr[, x_names])
    s <- apply(tr[, x_names], 2, sd)
    s[s == 0] <- 1
    x_tr <- scale(tr[, x_names], center = mu, scale = s)
    x_va <- scale(va[, x_names], center = mu, scale = s)
    fit <- knnreg(x = x_tr, y = tr$y, k = k)
    predict(fit, x_va)
  }
}

k_grid <- 1:50
knn_res <- lapply(k_grid, function(k) cv_eval(knn_fit_predict(k), train, folds))
knn_table <- data.frame(
  param = k_grid,
  cv_mse = sapply(knn_res, `[[`, "cv_mse"),
  se = sapply(knn_res, `[[`, "se")
)
# Larger k = smoother = simpler model, so complexity = -k
k_min <- knn_table$param[which.min(knn_table$cv_mse)]
k_1se <- one_se_select(knn_table, complexity = -knn_table$param)$param

cat("\n== K-nn: CV MSE by k ==\n")
print(transform(knn_table, cv_mse = round(cv_mse, 4), se = round(se, 4)), row.names = FALSE)
cat(sprintf("\nMin-CV k = %d (CV MSE = %.4f, SE = %.4f)\n", k_min,
            knn_table$cv_mse[k_min], knn_table$se[k_min]))
cat(sprintf("1-SE threshold = %.4f\n", knn_table$cv_mse[k_min] + knn_table$se[k_min]))
cat(sprintf("1-SE k = %d (CV MSE = %.4f, SE = %.4f)\n", k_1se,
            knn_table$cv_mse[k_1se], knn_table$se[k_1se]))
print_res(sprintf("K-nn, k = %d (min CV)", k_min), knn_res[[k_min]])
print_res(sprintf("K-nn, k = %d (1-SE)", k_1se), knn_res[[k_1se]])
