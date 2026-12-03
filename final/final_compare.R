# Final comparison of the best model of each type, all with post-processing (a')+(b):
#   (a') predictions for X30 == 0 rows set to min(training y);
#   (b)  predictions below min(training y) raised to that minimum.
# Models (variable set S, fixed 10 folds, set.seed(314 + fold) before every fit in a fold):
#   GAM   : final GAM from GAM/gam_summary.md (ns df 4, X15 ns df 8, + ns(X15, df = 8):X7)
#   RF    : randomForest, ntree = 1000, mtry = 9, X3/X30 factors
#   GBM   : gbm gaussian, depth 3, shrinkage 0.01, n.minobsinnode 5, bag.fraction 0.5, 1900 trees
#   BART  : wbart, 200 trees, nskip = 1000, ndpost = 2000, k in {0.5, 1} (lower CV MSE kept)
# Outputs: pairwise paired comparisons, fold-MSE box plot, recommendations A and B,
#          final/final_A.csv and final/final_B.csv (fit on all 200 rows, set.seed(314)).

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
out_dir <- file.path(root, "final")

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
test <- prep(load_test(root))
folds <- load_folds(root)
y_min_all <- min(train$y)

post_process <- function(pred, newdata, y_floor) {
  pred[newdata$X30 == "0"] <- y_floor
  pmax(pred, y_floor)
}

# ---- Model definitions: each returns raw predictions for newdata ----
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

bart_run <- function(tr, newdata, k) {
  invisible(capture.output(
    f <- wbart(x.train = tr[, S], y.train = tr$y, x.test = newdata[, S], ntree = 200, k = k,
               ndpost = 2000, nskip = 1000, printevery = 100000L)
  ))
  f
}
make_fit_bart <- function(k) function(tr, newdata) bart_run(tr, newdata, k)$yhat.test.mean

# ---- CV with post-processing ----
cv_model <- function(fit_fun) {
  fold_mse <- numeric(K)
  for (fold in seq_len(K)) {
    tr <- train[folds != fold, ]
    va <- train[folds == fold, ]
    set.seed(314 + fold)
    pred <- post_process(fit_fun(tr, va), va, min(tr$y))
    fold_mse[fold] <- mean((va$y - pred)^2)
  }
  list(fold_mse = fold_mse, cv_mse = mean(fold_mse), se = sd(fold_mse) / sqrt(K))
}

res <- list()
res$GAM <- cv_model(fit_gam)
cat(sprintf("GAM:  CV MSE = %.4f (expected 0.2594)\n", res$GAM$cv_mse))
res$RF <- cv_model(fit_rf)
cat(sprintf("RF:   CV MSE = %.4f (expected 0.2633)\n", res$RF$cv_mse))
res$GBM <- cv_model(fit_gbm)
cat(sprintf("GBM:  CV MSE = %.4f (expected 0.2864)\n", res$GBM$cv_mse))

bart_cv <- list(`0.5` = cv_model(make_fit_bart(0.5)), `1` = cv_model(make_fit_bart(1)))
cat(sprintf("BART k = 0.5: CV MSE = %.4f, SE = %.4f\n", bart_cv$`0.5`$cv_mse, bart_cv$`0.5`$se))
cat(sprintf("BART k = 1:   CV MSE = %.4f, SE = %.4f\n", bart_cv$`1`$cv_mse, bart_cv$`1`$se))
d_k <- bart_cv$`0.5`$fold_mse - bart_cv$`1`$fold_mse
cat(sprintf("BART k = 0.5 minus k = 1 (paired): mean = %.4f, SE = %.4f, folds better = %d\n",
            mean(d_k), sd(d_k) / sqrt(K), sum(d_k < 0)))
bart_k <- as.numeric(names(bart_cv)[which.min(sapply(bart_cv, `[[`, "cv_mse"))])
res$BART <- bart_cv[[as.character(bart_k)]]
cat("BART k chosen:", bart_k, "\n")

# sigma diagnostics of the longer chain on all 200 rows, for both k
cat("\n== BART sigma diagnostics (all 200 rows, nskip = 1000, ndpost = 2000, set.seed(314)) ==\n")
sig_store <- list()
for (k in c(0.5, 1)) {
  set.seed(314)
  f <- bart_run(train, test[1:2, ], k)
  sig <- f$sigma
  kept <- sig[1001:3000]
  sig_store[[as.character(k)]] <- sig
  cat(sprintf("k = %.1f: kept mean = %.4f, sd = %.4f, lag-1 acf = %.4f, first-half mean = %.4f, second-half mean = %.4f, difference = %.4f\n",
              k, mean(kept), sd(kept), acf(kept, plot = FALSE)$acf[2],
              mean(kept[1:1000]), mean(kept[1001:2000]), mean(kept[1001:2000]) - mean(kept[1:1000])))
}
png(file.path(out_dir, "bart_sigma_trace_long.png"), width = 1600, height = 900, res = 150)
par(mfrow = c(2, 1), mar = c(4, 4, 2, 1))
for (k in c("0.5", "1")) {
  sig <- sig_store[[k]]
  plot(sig, type = "l", col = "grey30", xlab = "MCMC iteration", ylab = "sigma",
       main = sprintf("BART sigma trace, 200 trees, k = %s (nskip 1000, ndpost 2000)", k))
  abline(v = 1000.5, col = "red", lty = 2)
  lines(stats::filter(sig, rep(1 / 50, 50), sides = 2), col = "blue", lwd = 2)
}
dev.off()

# ---- Summary and pairwise comparisons ----
models <- c("GAM", "RF", "GBM", "BART")
summary_tab <- data.frame(model = models, cv_mse = sapply(res[models], `[[`, "cv_mse"),
                          se = sapply(res[models], `[[`, "se"), row.names = NULL)
cat("\n== CV MSE with (a')+(b) ==\n")
print(transform(summary_tab, cv_mse = round(cv_mse, 4), se = round(se, 4)), row.names = FALSE)

fm <- t(sapply(res[models], `[[`, "fold_mse"))
colnames(fm) <- paste0("F", seq_len(K))
cat("\n== Fold-wise MSE ==\n")
print(round(fm, 4))

pairs <- combn(models, 2)
pair_tab <- do.call(rbind, lapply(seq_len(ncol(pairs)), function(j) {
  a <- pairs[1, j]; b <- pairs[2, j]
  d <- res[[a]]$fold_mse - res[[b]]$fold_mse
  data.frame(comparison = paste(a, "minus", b), mean_diff = round(mean(d), 4),
             paired_se = round(sd(d) / sqrt(K), 4), folds_first_better = sum(d < 0))
}))
cat("\n== Pairwise paired comparisons ==\n")
print(pair_tab, row.names = FALSE)

png(file.path(out_dir, "fold_mse_boxplot.png"), width = 1400, height = 900, res = 150)
boxplot(t(fm), names = sprintf("%s\n(CV %.3f)", models, summary_tab$cv_mse), ylab = "Fold MSE",
        main = "10-fold MSE with post-processing (a')+(b)", col = "grey90")
for (j in seq_len(K)) lines(seq_along(models), fm[, j], col = rgb(0, 0, 1, 0.25))
points(rep(seq_along(models), K), as.vector(fm), pch = 16, cex = 0.6, col = rgb(0, 0, 1, 0.6))
dev.off()

# ---- Recommendations ----
model_type <- c(GAM = "GAM", RF = "tree", GBM = "tree", BART = "tree")
A <- summary_tab$model[which.min(summary_tab$cv_mse)]
others <- summary_tab[model_type[summary_tab$model] != model_type[[A]], ]
B <- others$model[which.min(others$cv_mse)]
cat(sprintf("\nRecommendation A = %s, B = %s\n", A, B))

# ---- Fit A and B on all 200 rows and write files ----
fitters <- list(GAM = fit_gam, RF = fit_rf, GBM = fit_gbm, BART = make_fit_bart(bart_k))
final_pred <- function(m) {
  set.seed(314)
  post_process(fitters[[m]](train, test), test, y_min_all)
}
check_file <- function(pred, path) {
  write_submission(pred, test, path)
  chk <- read.csv(path)
  stopifnot(nrow(chk) == 8000, identical(chk$id, test$id), !anyNA(chk$y),
            all(chk$y >= y_min_all - 1e-12),
            all(abs(chk$y[test$X30 == "0"] - y_min_all) < 1e-12),
            sum(test$X30 == "0") == 276)
  cat(sprintf("%s: OK (8000 rows, ids match, no NA, none below %.4f, all 276 X30 == 0 rows at minimum)\n",
              basename(path), y_min_all))
}
pred_A <- final_pred(A)
pred_B <- final_pred(B)
check_file(pred_A, file.path(out_dir, "final_A.csv"))
check_file(pred_B, file.path(out_dir, "final_B.csv"))

cat(sprintf("\nCorrelation between A and B predictions: %.4f\n", cor(pred_A, pred_B)))
cat(sprintf("Correlation excluding the 276 X30 == 0 rows: %.4f\n",
            cor(pred_A[test$X30 == "1"], pred_B[test$X30 == "1"])))
desc <- function(x) c(mean = mean(x), sd = sd(x), min = min(x), max = max(x),
                      at_min = sum(abs(x - y_min_all) < 1e-12))
cat("\n== Prediction summaries vs. training y ==\n")
print(round(rbind(training_y = desc(train$y), A = desc(pred_A), B = desc(pred_B)), 4))
cat(sprintf("Share of training y at the minimum: %d of 200\n", sum(abs(train$y - y_min_all) < 1e-12)))
