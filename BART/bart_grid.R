# BART (BART::wbart) on variable set S with the fixed 10 folds.
# S = X7, X15, X17, X1, X14, X5, X3, X12, X9, X30; X3 and X30 as factors, others numeric.
# Grid: ntree in {50, 200}, prior parameter k in {1, 2, 3}; ndpost = 1000, nskip = 500.
# set.seed(314 + fold) before every fit in that fold; predictions = posterior mean (yhat.test.mean).
# Post-processing compared: none vs. (a')+(b):
#   (a') predictions for X30 == 0 rows set to min(training-fold y);
#   (b)  predictions below min(training-fold y) raised to that minimum.
# Selection (for each post-processing): min CV MSE, and 1-SE rule where, within the threshold,
# "simpler" = fewer trees, then larger k (stronger shrinkage), then lower CV MSE.
# Final parameters = min-CV combination under (a')+(b); refit on all 200 rows with set.seed(314)
# and save the sigma trace plot (burn-in included) to BART/sigma_trace.png.
# No submission file is written.

suppressPackageStartupMessages(library(BART))

args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("^--file=", "", args[grep("^--file=", args)])
root <- if (length(script_path) == 1) normalizePath(file.path(dirname(script_path), "..")) else getwd()
source(file.path(root, "10_fold", "cv_utils.R"))

S <- c("X7", "X15", "X17", "X1", "X14", "X5", "X3", "X12", "X9", "X30")
K <- 10
NDPOST <- 1000
NSKIP <- 500

train <- load_train(root)
folds <- load_folds(root)
train$X3 <- factor(train$X3, levels = c(0, 1, 3, 4))
train$X30 <- factor(train$X30, levels = c(0, 1))

grid <- expand.grid(ntree = c(50, 200), k = c(1, 2, 3))
n_g <- nrow(grid)

fit_bart <- function(x, y, x_test, ntree, k) {
  invisible(capture.output(
    f <- wbart(x.train = x, y.train = y, x.test = x_test, ntree = ntree, k = k,
               ndpost = NDPOST, nskip = NSKIP, printevery = 10000L)
  ))
  f
}

mse_none <- matrix(NA_real_, K, n_g)
mse_pp <- mse_none
n_changed <- matrix(0L, K, n_g)
n_clipped <- matrix(0L, K, n_g)

for (fold in seq_len(K)) {
  tr <- train[folds != fold, ]
  va <- train[folds == fold, ]
  y_floor <- min(tr$y)
  for (g in seq_len(n_g)) {
    set.seed(314 + fold)
    f <- fit_bart(tr[, S], tr$y, va[, S], grid$ntree[g], grid$k[g])
    pred <- f$yhat.test.mean
    pred_pp <- pred
    pred_pp[va$X30 == "0"] <- y_floor
    n_clipped[fold, g] <- sum(pred_pp < y_floor)
    pred_pp <- pmax(pred_pp, y_floor)
    n_changed[fold, g] <- sum(pred_pp != pred)
    mse_none[fold, g] <- mean((va$y - pred)^2)
    mse_pp[fold, g] <- mean((va$y - pred_pp)^2)
  }
  cat("Fold", fold, "done\n")
}

summ <- function(mse) {
  data.frame(ntree = grid$ntree, k = grid$k, cv_mse = colMeans(mse),
             se = apply(mse, 2, sd) / sqrt(K))
}
select <- function(tab) {
  i_min <- which.min(tab$cv_mse)
  thr <- tab$cv_mse[i_min] + tab$se[i_min]
  ok <- which(tab$cv_mse <= thr)
  i_1se <- ok[order(tab$ntree[ok], -tab$k[ok], tab$cv_mse[ok])][1]
  list(i_min = i_min, i_1se = i_1se, threshold = thr)
}
paired <- function(a, b) {
  d <- a - b
  c(mean_diff = mean(d), se_diff = sd(d) / sqrt(K), folds_better = sum(d < 0))
}

tab_none <- summ(mse_none)
tab_pp <- summ(mse_pp)
pp_vs_none <- t(sapply(seq_len(n_g), function(g) paired(mse_pp[, g], mse_none[, g])))
out <- data.frame(ntree = grid$ntree, k = grid$k,
                  cv_none = tab_none$cv_mse, se_none = tab_none$se,
                  cv_pp = tab_pp$cv_mse, se_pp = tab_pp$se,
                  pp_minus_none = pp_vs_none[, "mean_diff"], paired_se = pp_vs_none[, "se_diff"],
                  folds_pp_better = pp_vs_none[, "folds_better"],
                  n_changed = colSums(n_changed), n_clipped = colSums(n_clipped))
cat("\n== CV MSE by (ntree, k) ==\n")
num <- sapply(out, is.numeric)
o <- out
o[num] <- lapply(o[num], function(x) round(x, 4))
print(o, row.names = FALSE)

sel_none <- select(tab_none)
sel_pp <- select(tab_pp)
show <- function(tab, i) sprintf("ntree = %d, k = %d: CV MSE = %.4f, SE = %.4f",
                                 tab$ntree[i], tab$k[i], tab$cv_mse[i], tab$se[i])
cat("\n== Selection, no post-processing ==\n")
cat("Min-CV:", show(tab_none, sel_none$i_min), "\n")
cat(sprintf("1-SE threshold = %.4f\n", sel_none$threshold))
cat("1-SE:  ", show(tab_none, sel_none$i_1se), "\n")
cat("\n== Selection, (a')+(b) ==\n")
cat("Min-CV:", show(tab_pp, sel_pp$i_min), "\n")
cat(sprintf("1-SE threshold = %.4f\n", sel_pp$threshold))
cat("1-SE:  ", show(tab_pp, sel_pp$i_1se), "\n")

cat("\n== Paired comparisons ==\n")
pc <- rbind(
  `none: 1-SE minus min-CV` = paired(mse_none[, sel_none$i_1se], mse_none[, sel_none$i_min]),
  `pp: 1-SE minus min-CV` = paired(mse_pp[, sel_pp$i_1se], mse_pp[, sel_pp$i_min])
)
print(round(pc, 4))

colnames(mse_none) <- colnames(mse_pp) <- sprintf("nt%d_k%d", grid$ntree, grid$k)
rownames(mse_none) <- rownames(mse_pp) <- paste0("F", seq_len(K))
cat("\n== Fold-wise MSE, no post-processing ==\n")
print(round(t(mse_none), 4))
cat("\n== Fold-wise MSE, (a')+(b) ==\n")
print(round(t(mse_pp), 4))

# ---- Final fit on all 200 rows and sigma trace plot ----
final <- grid[sel_pp$i_min, ]
set.seed(314)
f_all <- fit_bart(train[, S], train$y, matrix(0, 0, 0), final$ntree, final$k)
sig <- f_all$sigma
cat(sprintf("\n== Final fit on all data: ntree = %d, k = %d ==\n", final$ntree, final$k))
cat(sprintf("sigma draws: %d (burn-in %d + kept %d)\n", length(sig), NSKIP, NDPOST))
kept <- sig[(NSKIP + 1):(NSKIP + NDPOST)]
cat(sprintf("Kept draws: mean = %.4f, sd = %.4f, 2.5%% = %.4f, 97.5%% = %.4f\n",
            mean(kept), sd(kept), quantile(kept, 0.025), quantile(kept, 0.975)))
cat(sprintf("Kept draws, first half mean = %.4f, second half mean = %.4f\n",
            mean(kept[1:(NDPOST / 2)]), mean(kept[(NDPOST / 2 + 1):NDPOST])))
cat(sprintf("Burn-in: first 50 draws mean = %.4f, last 100 burn-in draws mean = %.4f\n",
            mean(sig[1:50]), mean(sig[(NSKIP - 99):NSKIP])))
cat(sprintf("Lag-1 autocorrelation of kept draws = %.4f\n", acf(kept, plot = FALSE)$acf[2]))
cat(sprintf("Training-fit RMSE (posterior mean) = %.4f\n", sqrt(mean((train$y - f_all$yhat.train.mean)^2))))

png(file.path(root, "BART", "sigma_trace.png"), width = 1600, height = 700, res = 150)
plot(sig, type = "l", col = "grey30", xlab = "MCMC iteration", ylab = "sigma",
     main = sprintf("BART sigma trace (all 200 rows, ntree = %d, k = %d)", final$ntree, final$k))
abline(v = NSKIP + 0.5, col = "red", lty = 2)
lines(stats::filter(sig, rep(1 / 50, 50), sides = 2), col = "blue", lwd = 2)
legend("topright", c("draws", "50-draw moving average", "end of burn-in"),
       col = c("grey30", "blue", "red"), lty = c(1, 1, 2), lwd = c(1, 2, 1), bty = "n")
dev.off()
cat("Saved BART/sigma_trace.png\n")
