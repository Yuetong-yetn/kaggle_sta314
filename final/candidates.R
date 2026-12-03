# Overview of all models from gam_log/ and ensemble/ together with final_A (GAM) and final_B
# (random forest): CV MSE, SE and paired comparison with final_A (fold MSE differences).
# Fold MSEs are computed from final/oof_predictions.csv; the X4 variants of gam_log/x4_rain.R are
# re-run with the same settings (they are not stored in that file).
# Candidate rule for a new submission: CV MSE below final_A, and either
# mean difference beyond one paired SE or better than final_A in at least 7 of 10 folds.
# Submission files (models chosen by the user): final/final_C.csv (gamlog_m2_qp) and
# final/final_D.csv (simple average of gam, rf and gamlog_m2_qp), with format checks and
# correlations with final_A and final_B.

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
  d$X3f <- factor(d$X3, levels = c(0, 1, 3, 4))
  d$X30f <- factor(d$X30, levels = c(0, 1))
  d$X9nz <- factor(as.integer(d$X9 != 0), levels = c(0, 1))
  d$X1nz <- factor(as.integer(d$X1 != 0), levels = c(0, 1))
  d$X5cap <- factor(as.integer(d$X5 == 2000), levels = c(0, 1))
  d$X3 <- d$X3f
  d$X30 <- d$X30f
  d
}
train <- prep(load_train(root))
test <- prep(load_test(root))
folds <- load_folds(root)
oof <- read.csv(file.path(root, "final", "oof_predictions.csv"))
stopifnot(identical(oof$row, seq_len(nrow(train))), all(abs(oof$y - train$y) < 1e-12),
          identical(as.integer(oof$fold), as.integer(folds)))
y <- oof$y
floor_row <- sapply(folds, function(k) min(y[folds != k]))
x30_zero <- train$X30 == "0"
post_process <- function(pred) {
  pred[x30_zero] <- floor_row[x30_zero]
  pmax(pred, floor_row)
}
fold_mse_of <- function(pred) as.numeric(tapply((y - pred)^2, folds, mean))

fm <- list()   # fold MSE vectors
type <- c()    # model type label
add <- function(name, f, t) { fm[[name]] <<- f; type[name] <<- t }

# ---- final_A, final_B, gam_log versions ----
add("final_A: GAM", fold_mse_of(oof$gam), "GAM")
add("final_B: random forest", fold_mse_of(oof$rf), "tree")
for (v in c("gamlog_m1_qp", "gamlog_m1_tw", "gamlog_m2_qp", "gamlog_m2_tw", "gamlog_m2_gauss"))
  add(v, fold_mse_of(oof[[v]]), "GAM")

# ---- X4 variants (gam_log/x4_rain.R) ----
rhs_m2 <- paste("s(X15, bs = \"cc\", k = 12) + s(X7) + s(X17) + s(X14) + s(X5) + s(X12) +",
                "I(X5 == 2000) + I(X1 > 0) + X1 + factor(X3) + I(X9 > 0) +",
                "ti(X15, X7, bs = c(\"cc\", \"tp\"))")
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
cv_oof <- function(f) {
  p <- rep(NA_real_, nrow(train))
  for (fold in seq_len(K)) {
    idx <- which(folds == fold)
    set.seed(314 + fold)
    p[idx] <- f(train[-idx, ], train[idx, ])
  }
  p
}
add("gamlog_m2_qp + I(X4 > 0)", fold_mse_of(cv_oof(fit_gamlog(paste(rhs_m2, "+ I(X4 > 0)")))), "GAM")
add("random forest + X4", fold_mse_of(cv_oof(fit_rf(c(S, "X4")))), "tree")

# ---- Ensembles (ensemble/ensemble.R) ----
pool <- c("gam", "rf", "gbm", "bart", "gamlog_m2_qp")
for (cmb in c(combn(pool, 2, simplify = FALSE), combn(pool, 3, simplify = FALSE)))
  add(paste("avg:", paste(cmb, collapse = " + ")), fold_mse_of(post_process(rowMeans(oof[, cmb]))),
      "ensemble")
w_grid <- seq(0, 1, by = 0.1)
for (p in combn(pool, 2, simplify = FALSE)) {
  fm_w <- sapply(w_grid, function(w) fold_mse_of(post_process(w * oof[[p[1]]] + (1 - w) * oof[[p[2]]])))
  nested <- sapply(seq_len(K), function(k) {
    inner <- colMeans(fm_w[-k, , drop = FALSE])
    fm_w[k, which(inner == min(inner))[1]]
  })
  add(sprintf("wavg (nested): %s (w) + %s", p[1], p[2]), nested, "ensemble")
}

# ---- Overview table ----
ref <- fm[["final_A: GAM"]]
tab <- do.call(rbind, lapply(names(fm), function(n) {
  f <- fm[[n]]
  d <- f - ref
  data.frame(model = n, type = type[[n]], cv_mse = mean(f), se = sd(f) / sqrt(K),
             diff_vs_A = mean(d), paired_se = sd(d) / sqrt(K), folds_better = sum(d < 0))
}))
tab$candidate <- tab$cv_mse < mean(ref) & tab$model != "final_A: GAM" &
  ((tab$paired_se > 0 & -tab$diff_vs_A > tab$paired_se) | tab$folds_better >= 7)
tab <- tab[order(tab$cv_mse), ]
out <- tab
num <- sapply(out, is.numeric) & names(out) != "folds_better"
out[num] <- lapply(out[num], function(x) round(x, 4))
cat("== Overview: CV MSE, SE and paired comparison with final_A (model minus final_A) ==\n")
print(out, row.names = FALSE)

# ---- New submission files (models chosen by the user) ----
#   final_C.csv: gamlog_m2_qp alone (without X4).
#   final_D.csv: simple average of gam (final_A settings), rf (final_B settings) and gamlog_m2_qp
#                (final_C settings). Each member is fit on all 200 rows and gives its own
#                post-processed test predictions (as in the CV ensemble); the average then gets (a').
library(splines)
y_min_all <- min(train$y)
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
fit_final_gam <- function(tr, newdata) {
  y_floor <- min(tr$y)
  pred <- predict(lm(gam_formula(tr), data = tr), newdata = newdata)
  pred[newdata$X30 == "0"] <- y_floor
  pmax(pred, y_floor)
}
full_fit <- function(f) { set.seed(314); as.numeric(f(train, test)) }
pred_gam <- full_fit(fit_final_gam)
pred_rf <- full_fit(fit_rf(S))
pred_C <- full_fit(fit_gamlog(rhs_m2))
final_A <- read.csv(file.path(root, "final", "final_A.csv"))
final_B <- read.csv(file.path(root, "final", "final_B.csv"))
stopifnot(max(abs(pred_gam - final_A$y)) < 1e-8, max(abs(pred_rf - final_B$y)) < 1e-8)
cat("\nMembers refit on all 200 rows reproduce final_A.csv and final_B.csv.\n")

pred_D_raw <- (pred_gam + pred_rf + pred_C) / 3
pred_D <- pred_D_raw
pred_D[test$X30 == "0"] <- y_min_all
cat(sprintf("final_D: predictions changed by (a'): %d; predictions below the minimum: %d\n",
            sum(abs(pred_D - pred_D_raw) > 1e-12), sum(pred_D < y_min_all - 1e-12)))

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
check_file(pred_C, file.path(root, "final", "final_C.csv"))
check_file(pred_D, file.path(root, "final", "final_D.csv"))

preds <- cbind(A = final_A$y, B = final_B$y, C = pred_C, D = pred_D)
cat("\n== Correlations between test predictions ==\n")
print(round(cor(preds), 4))
cat("\n== Correlations excluding the 276 X30 == 0 rows ==\n")
print(round(cor(preds[test$X30 == "1", ]), 4))
desc <- function(x) c(mean = mean(x), sd = sd(x), min = min(x), max = max(x),
                      at_min = sum(abs(x - y_min_all) < 1e-12))
cat("\n== Prediction summaries vs. training y ==\n")
print(round(rbind(training_y = desc(train$y), t(apply(preds, 2, desc))), 4))
