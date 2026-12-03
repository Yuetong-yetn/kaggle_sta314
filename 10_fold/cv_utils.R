# Shared utilities for all models.
# Usage: source("10_fold/cv_utils.R") after setting `root` to the project root.

# ---- Data and folds ----
load_train <- function(root) read.csv(file.path(root, "data", "trainingdata.csv"))
load_test  <- function(root) read.csv(file.path(root, "data", "test_predictors.csv"))
load_folds <- function(root) {
  f <- read.csv(file.path(root, "10_fold", "folds.csv"))
  f$fold[order(f$row)]
}

# ---- K-fold cross-validation ----
# fit_predict: function(train_df, valid_df) returning numeric predictions for valid_df.
# train_df / valid_df contain y and all predictors.
# Returns list: fold_mse (one MSE per fold), cv_mse (mean of fold MSEs), se (sd(fold_mse)/sqrt(K)).
cv_eval <- function(fit_predict, data, folds) {
  K <- length(unique(folds))
  fold_mse <- numeric(K)
  for (k in seq_len(K)) {
    tr <- data[folds != k, , drop = FALSE]
    va <- data[folds == k, , drop = FALSE]
    pred <- fit_predict(tr, va)
    fold_mse[k] <- mean((va$y - pred)^2)
  }
  list(fold_mse = fold_mse, cv_mse = mean(fold_mse), se = sd(fold_mse) / sqrt(K))
}

# ---- 1-SE rule ----
# results: data.frame with columns param, cv_mse, se.
# complexity: numeric vector (same length) where larger = more complex model.
# Returns the row of the simplest model whose cv_mse <= min(cv_mse) + se at the minimum.
one_se_select <- function(results, complexity) {
  i_min <- which.min(results$cv_mse)
  threshold <- results$cv_mse[i_min] + results$se[i_min]
  ok <- which(results$cv_mse <= threshold)
  results[ok[which.min(complexity[ok])], , drop = FALSE]
}

# ---- Submission file ----
# Writes id,y and checks: 8000 rows, ids identical to the test set (same order), no missing values.
write_submission <- function(pred, test, path) {
  sub <- data.frame(id = test$id, y = as.numeric(pred))
  stopifnot(
    nrow(sub) == 8000,
    nrow(sub) == nrow(test),
    identical(sub$id, test$id),
    !anyNA(sub$id), !anyNA(sub$y),
    all(is.finite(sub$y))
  )
  write.csv(sub, path, row.names = FALSE)
  chk <- read.csv(path)
  stopifnot(identical(names(chk), c("id", "y")), nrow(chk) == 8000,
            identical(chk$id, test$id), !anyNA(chk$y))
  invisible(path)
}
