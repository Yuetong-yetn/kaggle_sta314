# Out-of-fold (cross-validated) predictions of the four final models, with post-processing (a')+(b):
#   (a') predictions for X30 == 0 rows set to min(training-fold y);
#   (b)  predictions below min(training-fold y) raised to that minimum.
# Model definitions, folds and seeds are identical to final/final_compare.R
# (variable set S, fixed 10 folds, set.seed(314 + fold) before every fit in a fold):
#   GAM  : final GAM (ns df 4, X15 ns df 8, + ns(X15, df = 8):X7)
#   RF   : randomForest, ntree = 1000, mtry = 9, X3/X30 factors
#   GBM  : gbm gaussian, depth 3, shrinkage 0.01, n.minobsinnode 5, bag.fraction 0.5, 1900 trees
#   BART : wbart, 200 trees, k = 1, nskip = 1000, ndpost = 2000
# Output: final/oof_predictions.csv with columns row, fold, y, gam, rf, gbm, bart
# (row = row number in the training data). The file is then read back and the CV MSE of each
# model is recomputed from it and compared with the values in final/final_summary.md.

suppressPackageStartupMessages({
  library(splines)
  library(randomForest)
  library(gbm)
  library(BART)
})

args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("^--file=", "", args[grep("^--file=", args)])
root <- if (length(script_path) == 1) normalizePath(file.path(dirname(script_path), "..")) else getwd()
source(file.path(root, "10_fold", "cv_utils.R"))
out_path <- file.path(root, "final", "oof_predictions.csv")

S <- c("X7", "X15", "X17", "X1", "X14", "X5", "X3", "X12", "X9", "X30")
K <- 10

prep <- function(d) {
  d$X3f <- factor(d$X3, levels = c(0, 1, 3, 4))
  d$X30f <- factor(d$X30, levels = c(0, 1))
  d$X9nz <- factor(as.integer(d$X9 != 0), levels = c(0, 1))
  d$X1nz <- factor(as.integer(d$X1 != 0), levels = c(0, 1))
  d$X5cap <- factor(as.integer(d$X5 == 2000), levels = c(0, 1))
  # factor versions used by the tree models
  d$X3 <- d$X3f
  d$X30 <- d$X30f
  d
}
train <- prep(load_train(root))
folds <- load_folds(root)

post_process <- function(pred, newdata, y_floor) {
  pred[newdata$X30 == "0"] <- y_floor
  pmax(pred, y_floor)
}

# ---- Model definitions (same as final/final_compare.R) ----
x5_term <- function(d, df) {
  x <- d$X5[d$X5 < 2000]
  knots <- quantile(x, probs = seq(0, 1, length.out = df + 1)[-c(1, df + 1)], names = FALSE)
  kn <- if (length(knots)) sprintf("knots = c(%s), ", paste(sprintf("%.10g", knots), collapse = ", ")) else ""
  sprintf("ns(X5, %sBoundary.knots = c(%.10g, %.10g))", kn, min(d$X5), max(d$X5))
}
gam_formula <- function(d) {
  df <- 4
  terms <- c(sprintf("ns(%s, df = %d)", c("X7", "X17", "X14", "X12"), df), x5_term(d, df), "X5cap",
             "X1nz", "X1", "ns(X15, df = 8)", "X3f", "X30f", "X9nz", "ns(X15, df = 8):X7")
  as.formula(paste("y ~", paste(terms, collapse = " + ")))
}
fit_gam <- function(tr, newdata) predict(lm(gam_formula(tr), data = tr), newdata = newdata)

fit_rf <- function(tr, newdata) {
  fit <- randomForest(x = tr[, S], y = tr$y, ntree = 1000, mtry = 9)
  predict(fit, newdata[, S])
}

fit_gbm <- function(tr, newdata) {
  fit <- gbm(y ~ ., data = tr[, c("y", S)], distribution = "gaussian", n.trees = 1900,
             interaction.depth = 3, shrinkage = 0.01, bag.fraction = 0.5, n.minobsinnode = 5,
             train.fraction = 1, verbose = FALSE)
  predict(fit, newdata = newdata[, S], n.trees = 1900)
}

fit_bart <- function(tr, newdata) {
  invisible(capture.output(
    f <- wbart(x.train = tr[, S], y.train = tr$y, x.test = newdata[, S], ntree = 200, k = 1,
               ndpost = 2000, nskip = 1000, printevery = 100000L)
  ))
  f$yhat.test.mean
}

# ---- Out-of-fold predictions with post-processing ----
oof_model <- function(fit_fun) {
  pred_all <- rep(NA_real_, nrow(train))
  for (fold in seq_len(K)) {
    idx <- which(folds == fold)
    tr <- train[folds != fold, ]
    va <- train[idx, ]
    set.seed(314 + fold)
    pred_all[idx] <- post_process(fit_fun(tr, va), va, min(tr$y))
  }
  pred_all
}

oof <- data.frame(row = seq_len(nrow(train)), fold = folds, y = train$y)
oof$gam <- oof_model(fit_gam)
oof$rf <- oof_model(fit_rf)
oof$gbm <- oof_model(fit_gbm)
oof$bart <- oof_model(fit_bart)
stopifnot(!anyNA(oof))
write.csv(oof, out_path, row.names = FALSE)
cat(sprintf("Saved %s (%d rows)\n", out_path, nrow(oof)))

# ---- Verification: recompute CV MSE from the saved file ----
chk <- read.csv(out_path)
stopifnot(nrow(chk) == 200, identical(chk$row, 1:200), all(chk$fold %in% 1:K),
          all(abs(chk$y - train$y) < 1e-12))
expected <- data.frame(model = c("gam", "rf", "gbm", "bart"),
                       cv_expected = c(0.2594, 0.2633, 0.2864, 0.2860),
                       se_expected = c(0.0441, 0.0480, 0.0458, 0.0318))
fold_mse <- sapply(expected$model, function(m)
  tapply((chk$y - chk[[m]])^2, chk$fold, mean))
cat("\n== Fold-wise MSE recomputed from oof_predictions.csv ==\n")
fm <- t(fold_mse)
colnames(fm) <- paste0("F", seq_len(K))
print(round(fm, 4))
expected$cv_from_file <- colMeans(fold_mse)
expected$se_from_file <- apply(fold_mse, 2, sd) / sqrt(K)
expected$pooled_mse <- sapply(expected$model, function(m) mean((chk$y - chk[[m]])^2))
expected$match <- round(expected$cv_from_file, 4) == expected$cv_expected &
  round(expected$se_from_file, 4) == expected$se_expected
cat("\n== CV MSE recomputed from oof_predictions.csv vs. final_summary.md ==\n")
num <- sapply(expected, is.numeric)
o <- expected
o[num] <- lapply(o[num], function(x) round(x, 4))
print(o, row.names = FALSE)
stopifnot(all(expected$match))
cat("All four models match final_summary.md.\n")
