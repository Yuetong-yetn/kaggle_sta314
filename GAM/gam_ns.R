# GAM with natural splines (lm + splines::ns) on variable set S, using the fixed 10 folds.
# S = X7, X15, X17, X1, X14, X5, X3, X12, X9, X30
#   Factors: X3 (levels 0,1,3,4), X30 (0/1), X9 as zero / non-zero indicator.
#   X1 (60% zeros): zero / non-zero indicator + linear X1.
#   X5 (24% at the cap 2000): cap indicator + ns(X5, df) with interior knots at quantiles of the
#     X5 < 2000 values of the training data in use (recomputed in every training fold).
#   Continuous with shared df in {2,3,4,6,8}: X7, X17, X14, X12 (default ns knots) and X5 (as above).
#   X15 (hour, 0-23): ns(X15, df) with df in {4,6,8,10,12}, or factor with 24 levels.
# Additive grid: 6 X15 treatments x 5 shared df = 30 versions.
# 1-SE rule: complexity = number of model coefficients (ties broken by lower CV MSE).
# Interactions: added one at a time to the min-CV additive model; kept if the paired improvement
# exceeds one paired SE; if two or more are kept, they are also tested together.
# For every version, the model is refit on all training data and the number of test predictions
# below min(training y) is reported, together with how many of those rows have all continuous S
# predictors inside the training ranges and how many have X30 == 0. Fold-wise MSEs are printed.
# Post-processing rules (applied inside every CV fold, and compared with no post-processing):
#   (a) X30 rule: fit without the X30 == 0 rows (and without the X30 term); predict
#       min(training-fold y) for X30 == 0 rows.
#   (b) Clipping: predictions below min(training-fold y) are set to that minimum.
# Evaluated for the min-CV and 1-SE additive models and interactions 1 and 2.
#   (a') X30 rule at prediction only: fit on all rows with the X30 term; predict min(training-fold y)
#        for X30 == 0 rows.
# Final stage (under the chosen post-processing):
#   1. Compare (b), (a')+(b), (a)+(b) for the min-CV additive model (paired vs. (b)).
#   2. Choose (a')+(b) if its paired difference vs. (b) is <= 0, otherwise (b).
#   3. Re-check the 4 interactions on the min-CV additive model (keep if improvement > 1 paired SE;
#      test kept ones together if >= 2).
#   4. Re-check min-CV / 1-SE among the original two configurations and their grid neighbours.
#      If the new min-CV configuration beats the original by more than 1 paired SE, step 3 is
#      repeated on the new configuration; otherwise the original configuration is kept.
#   5. Final GAM = min-CV additive configuration + kept interactions + chosen post-processing,
#      refit on all 200 rows; writes GAM/submission_gam.csv.

suppressPackageStartupMessages(library(splines))

args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("^--file=", "", args[grep("^--file=", args)])
root <- if (length(script_path) == 1) normalizePath(file.path(dirname(script_path), "..")) else getwd()
source(file.path(root, "10_fold", "cv_utils.R"))

prep <- function(d) {
  d$X3f <- factor(d$X3, levels = c(0, 1, 3, 4))
  d$X30f <- factor(d$X30, levels = c(0, 1))
  d$X9nz <- factor(as.integer(d$X9 != 0), levels = c(0, 1))
  d$X15f <- factor(d$X15, levels = 0:23)
  d$X1nz <- factor(as.integer(d$X1 != 0), levels = c(0, 1))
  d$X5cap <- factor(as.integer(d$X5 == 2000), levels = c(0, 1))
  d
}
train <- prep(load_train(root))
test <- prep(load_test(root))
folds <- load_folds(root)
K <- 10
y_min <- min(train$y)

# Every factor level must appear in every training fold
for (k in seq_len(K)) for (f in c("X3f", "X30f", "X9nz", "X15f", "X1nz", "X5cap")) {
  if (any(table(train[[f]][folds != k]) == 0)) stop("Level missing in training fold ", k, " for ", f)
}
# Same check for the training folds without X30 == 0 rows (rule (a))
for (k in seq_len(K)) for (f in c("X3f", "X9nz", "X15f", "X1nz", "X5cap")) {
  if (any(table(train[[f]][folds != k & train$X30 == 1]) == 0)) {
    stop("Level missing in X30 == 1 part of training fold ", k, " for ", f)
  }
}

# Continuous S predictors used for the in-range check
range_vars <- c("X7", "X15", "X17", "X1", "X14", "X5", "X12")
test_in_range <- Reduce(`&`, lapply(range_vars, function(v) {
  test[[v]] >= min(train[[v]]) & test[[v]] <= max(train[[v]])
}))

cont <- c("X7", "X17", "X14", "X12")
df_other_grid <- c(2, 3, 4, 6, 8)
x15_grid <- c("4", "6", "8", "10", "12", "factor")

# ns term for X5: interior knots at quantiles of X5 < 2000 in data d; boundary = range of X5 in d
x5_term <- function(d, df) {
  x <- d$X5[d$X5 < 2000]
  knots <- quantile(x, probs = seq(0, 1, length.out = df + 1)[-c(1, df + 1)], names = FALSE)
  kn <- if (length(knots)) sprintf("knots = c(%s), ", paste(sprintf("%.10g", knots), collapse = ", ")) else ""
  sprintf("ns(X5, %sBoundary.knots = c(%.10g, %.10g))", kn, min(d$X5), max(d$X5))
}

# Returns a function of the training data that builds the model formula
make_formula <- function(df_other, x15, extra = character(0), use_x30 = TRUE) {
  function(d) {
    terms <- c(sprintf("ns(%s, df = %d)", cont, df_other), x5_term(d, df_other), "X5cap",
               "X1nz", "X1",
               if (x15 == "factor") "X15f" else sprintf("ns(X15, df = %s)", x15),
               "X3f", if (use_x30) "X30f", "X9nz", extra)
    as.formula(paste("y ~", paste(terms, collapse = " + ")))
  }
}

evaluate <- function(fml_builder) {
  res <- cv_eval(function(tr, va) predict(lm(fml_builder(tr), data = tr), newdata = va), train, folds)
  fml <- fml_builder(train)
  full <- lm(fml, data = train)
  if (any(is.na(coef(full)))) warning("Rank-deficient fit: ", deparse(fml))
  pred_test <- predict(full, newdata = test)
  below <- pred_test < y_min
  c(res, list(n_coef = length(coef(full)), n_below = sum(below),
              n_below_in_range = sum(below & test_in_range),
              n_below_x30_0 = sum(below & test$X30 == 0),
              min_pred = min(pred_test)))
}

# CV with post-processing rules (a) X30 rule and/or (b) clipping, applied inside every fold
cv_post <- function(df_other, x15, extra, rule_a, rule_b) {
  fp <- function(tr, va) {
    y_floor <- min(tr$y)
    if (rule_a) {
      tr1 <- tr[tr$X30 == 1, ]
      fb <- make_formula(df_other, x15, extra, use_x30 = FALSE)
      pred <- predict(lm(fb(tr1), data = tr1), newdata = va)
      pred[va$X30 == 0] <- y_floor
    } else {
      fb <- make_formula(df_other, x15, extra)
      pred <- predict(lm(fb(tr), data = tr), newdata = va)
    }
    if (rule_b) pred <- pmax(pred, y_floor)
    pred
  }
  cv_eval(fp, train, folds)
}

# ---- Additive grid ----
grid <- expand.grid(df_other = df_other_grid, x15 = x15_grid, stringsAsFactors = FALSE)
add_res <- lapply(seq_len(nrow(grid)), function(i) evaluate(make_formula(grid$df_other[i], grid$x15[i])))
grid$cv_mse <- sapply(add_res, `[[`, "cv_mse")
grid$se <- sapply(add_res, `[[`, "se")
grid$n_coef <- sapply(add_res, `[[`, "n_coef")
grid$n_below <- sapply(add_res, `[[`, "n_below")
grid$n_below_in_range <- sapply(add_res, `[[`, "n_below_in_range")
grid$n_below_x30_0 <- sapply(add_res, `[[`, "n_below_x30_0")
grid$min_pred <- sapply(add_res, `[[`, "min_pred")

cat("== Additive models: CV MSE by (X15 treatment, shared df) ==\n")
print(transform(grid, cv_mse = round(cv_mse, 4), se = round(se, 4), min_pred = round(min_pred, 4)),
      row.names = FALSE)

i_min <- which.min(grid$cv_mse)
threshold <- grid$cv_mse[i_min] + grid$se[i_min]
ok <- which(grid$cv_mse <= threshold)
i_1se <- ok[order(grid$n_coef[ok], grid$cv_mse[ok])][1]
cat(sprintf("\nMin-CV: X15 = %s, shared df = %d, CV MSE = %.4f, SE = %.4f, n_coef = %d\n",
            grid$x15[i_min], grid$df_other[i_min], grid$cv_mse[i_min], grid$se[i_min], grid$n_coef[i_min]))
cat(sprintf("1-SE threshold = %.4f\n", threshold))
cat(sprintf("1-SE: X15 = %s, shared df = %d, CV MSE = %.4f, SE = %.4f, n_coef = %d\n",
            grid$x15[i_1se], grid$df_other[i_1se], grid$cv_mse[i_1se], grid$se[i_1se], grid$n_coef[i_1se]))

# ---- Interactions on top of the min-CV additive model ----
best_df <- grid$df_other[i_min]
best_x15 <- grid$x15[i_min]
base_fold <- add_res[[i_min]]$fold_mse
if (best_x15 == "factor") stop("Best additive model uses X15 as factor; interaction 1 needs a spline df.")

candidates <- c(
  int1 = sprintf("ns(X15, df = %s):X7", best_x15),
  int2 = "ns(X15, df = 4):X3f",
  int3 = "X3f:X7",
  int4 = "X7:X17"
)

int_fold_mse <- list()
paired_row <- function(name, terms) {
  r <- evaluate(make_formula(best_df, best_x15, terms))
  int_fold_mse[[name]] <<- r$fold_mse
  d <- r$fold_mse - base_fold
  data.frame(model = name, terms = paste(terms, collapse = " + "),
             cv_mse = r$cv_mse, se = r$se, mean_diff = mean(d), se_diff = sd(d) / sqrt(K),
             folds_better = sum(d < 0), n_coef = r$n_coef, n_below = r$n_below,
             n_below_in_range = r$n_below_in_range, n_below_x30_0 = r$n_below_x30_0,
             min_pred = r$min_pred, row.names = NULL)
}

int_table <- do.call(rbind, lapply(names(candidates), function(n) paired_row(n, candidates[[n]])))
int_table$keep <- int_table$mean_diff < -int_table$se_diff
kept <- int_table$model[int_table$keep]
if (length(kept) >= 2) {
  int_table <- rbind(int_table, transform(paired_row("combined", unname(candidates[kept])), keep = NA))
}

cat(sprintf("\n== Interactions added to the min-CV additive model (X15 df = %s, shared df = %d) ==\n",
            best_x15, best_df))
cat(sprintf("Base: CV MSE = %.4f, SE = %.4f\n", grid$cv_mse[i_min], grid$se[i_min]))
num <- sapply(int_table, is.numeric)
out <- int_table
out[num] <- lapply(out[num], function(x) round(x, 4))
print(out, row.names = FALSE)
cat("\nKept interactions:", if (length(kept)) paste(kept, collapse = ", ") else "none", "\n")
cat(sprintf("\nTraining y minimum = %.4f\n", y_min))
cat(sprintf("Test rows with all continuous S predictors in training range: %d of %d\n",
            sum(test_in_range), nrow(test)))
cat(sprintf("Test rows with X30 == 0: %d\n", sum(test$X30 == 0)))

# ---- Fold-wise MSE for every version ----
fold_detail <- rbind(
  t(sapply(add_res, `[[`, "fold_mse")),
  do.call(rbind, int_fold_mse)
)
rownames(fold_detail) <- c(sprintf("add_x15_%s_df%d", grid$x15, grid$df_other), names(int_fold_mse))
colnames(fold_detail) <- paste0("F", seq_len(K))
cat("\n== Fold-wise MSE ==\n")
print(round(fold_detail, 4))

# ---- Post-processing rules ----
configs <- list(
  add_min_cv = list(df = best_df, x15 = best_x15, extra = character(0)),
  add_1se    = list(df = grid$df_other[i_1se], x15 = grid$x15[i_1se], extra = character(0)),
  int1       = list(df = best_df, x15 = best_x15, extra = candidates[["int1"]]),
  int2       = list(df = best_df, x15 = best_x15, extra = candidates[["int2"]])
)
rules <- list(none = c(FALSE, FALSE), a_only = c(TRUE, FALSE), b_only = c(FALSE, TRUE),
              a_and_b = c(TRUE, TRUE))

post_rows <- list()
post_folds <- list()
for (cn in names(configs)) {
  cf <- configs[[cn]]
  res <- lapply(rules, function(r) cv_post(cf$df, cf$x15, cf$extra, r[1], r[2]))
  for (rn in names(rules)) {
    d <- res[[rn]]$fold_mse - res$none$fold_mse
    post_rows[[length(post_rows) + 1]] <- data.frame(
      config = cn, rule = rn, cv_mse = res[[rn]]$cv_mse, se = res[[rn]]$se,
      mean_diff = mean(d), se_diff = sd(d) / sqrt(K), folds_better = sum(d < 0))
    post_folds[[paste(cn, rn, sep = "_")]] <- res[[rn]]$fold_mse
  }
}
post_table <- do.call(rbind, post_rows)
cat("\n== Post-processing rules (paired comparison vs. none; negative = better) ==\n")
num <- sapply(post_table, is.numeric)
post_table[num] <- lapply(post_table[num], function(x) round(x, 4))
print(post_table, row.names = FALSE)
cat("\nFold-wise MSE with post-processing:\n")
pf <- do.call(rbind, post_folds)
colnames(pf) <- paste0("F", seq_len(K))
print(round(pf, 4))

# =====================================================================
# Final stage: rule (a'), choice of post-processing, re-checks, final GAM
# =====================================================================

# Fit / predict with a post-processing scheme pp in
#   "b"    : clipping only
#   "ap_b" : (a') X30 == 0 rows set to the minimum at prediction time + clipping
#   "a_b"  : (a) fit without X30 == 0 rows and without X30 term, X30 == 0 rows set to minimum + clipping
fit_predict_pp <- function(df_other, x15, extra, pp, tr, newdata) {
  y_floor <- min(tr$y)
  if (pp == "a_b") {
    tr1 <- tr[tr$X30 == 1, ]
    fb <- make_formula(df_other, x15, extra, use_x30 = FALSE)
    pred <- predict(lm(fb(tr1), data = tr1), newdata = newdata)
  } else {
    fb <- make_formula(df_other, x15, extra)
    pred <- predict(lm(fb(tr), data = tr), newdata = newdata)
  }
  if (pp %in% c("a_b", "ap_b")) pred[newdata$X30 == 0] <- y_floor
  pmax(pred, y_floor)
}
cv_pp <- function(df_other, x15, extra, pp) {
  cv_eval(function(tr, va) fit_predict_pp(df_other, x15, extra, pp, tr, va), train, folds)
}
paired <- function(new, ref) {
  d <- new$fold_mse - ref$fold_mse
  c(mean_diff = mean(d), se_diff = sd(d) / sqrt(K), folds_better = sum(d < 0))
}
fmt_row <- function(label, r, p = NULL) {
  out <- data.frame(model = label, cv_mse = round(r$cv_mse, 4), se = round(r$se, 4))
  if (!is.null(p)) out <- cbind(out, mean_diff = round(p[["mean_diff"]], 4),
                                se_diff = round(p[["se_diff"]], 4), folds_better = p[["folds_better"]])
  out
}

orig_df <- best_df
orig_x15 <- best_x15

# ---- Step 1: (b), (a')+(b), (a)+(b) for the min-CV additive model ----
pp_res <- lapply(c(b = "b", ap_b = "ap_b", a_b = "a_b"),
                 function(pp) cv_pp(orig_df, orig_x15, character(0), pp))
cat(sprintf("\n== Final stage, step 1: post-processing for min-CV additive model (X15 %s, df %d) ==\n",
            orig_x15, orig_df))
print(fmt_row("b", pp_res$b), row.names = FALSE)
print(rbind(fmt_row("ap_b vs b", pp_res$ap_b, paired(pp_res$ap_b, pp_res$b)),
            fmt_row("a_b vs b", pp_res$a_b, paired(pp_res$a_b, pp_res$b))), row.names = FALSE)
cat("Fold MSE:\n")
fm <- t(sapply(pp_res, `[[`, "fold_mse"))
colnames(fm) <- paste0("F", seq_len(K))
print(round(fm, 4))

# ---- Step 2: choose post-processing ----
d_ap <- paired(pp_res$ap_b, pp_res$b)[["mean_diff"]]
chosen_pp <- if (d_ap <= 0) "ap_b" else "b"
cat(sprintf("\nStep 2: paired difference (a')+(b) minus (b) = %.4f -> chosen post-processing: %s\n",
            d_ap, chosen_pp))

# ---- Step 3: interactions under the chosen post-processing ----
interaction_check <- function(df_other, x15) {
  base <- cv_pp(df_other, x15, character(0), chosen_pp)
  cands <- c(int1 = sprintf("ns(X15, df = %s):X7", x15), int2 = "ns(X15, df = 4):X3f",
             int3 = "X3f:X7", int4 = "X7:X17")
  res <- lapply(cands, function(term) cv_pp(df_other, x15, term, chosen_pp))
  tab <- do.call(rbind, lapply(names(cands), function(n) {
    p <- paired(res[[n]], base)
    data.frame(model = n, term = cands[[n]], cv_mse = res[[n]]$cv_mse, se = res[[n]]$se,
               mean_diff = p[["mean_diff"]], se_diff = p[["se_diff"]],
               folds_better = p[["folds_better"]])
  }))
  tab$keep <- tab$mean_diff < -tab$se_diff
  kept <- tab$model[tab$keep]
  folds_tab <- rbind(base = base$fold_mse, t(sapply(res, `[[`, "fold_mse")))
  if (length(kept) >= 2) {
    comb <- cv_pp(df_other, x15, unname(cands[kept]), chosen_pp)
    p <- paired(comb, base)
    tab <- rbind(tab, data.frame(model = "combined", term = paste(cands[kept], collapse = " + "),
                                 cv_mse = comb$cv_mse, se = comb$se, mean_diff = p[["mean_diff"]],
                                 se_diff = p[["se_diff"]], folds_better = p[["folds_better"]],
                                 keep = NA))
    folds_tab <- rbind(folds_tab, combined = comb$fold_mse)
  }
  list(base = base, table = tab, kept_terms = unname(cands[kept]), folds = folds_tab)
}
print_interactions <- function(ic, df_other, x15) {
  cat(sprintf("Base (X15 %s, df %d, %s): CV MSE = %.4f, SE = %.4f\n", x15, df_other, chosen_pp,
              ic$base$cv_mse, ic$base$se))
  tab <- ic$table
  num <- sapply(tab, is.numeric)
  tab[num] <- lapply(tab[num], function(x) round(x, 4))
  print(tab, row.names = FALSE)
  cat("Fold MSE:\n")
  f <- ic$folds
  colnames(f) <- paste0("F", seq_len(K))
  print(round(f, 4))
  cat("Kept:", if (length(ic$kept_terms)) paste(ic$kept_terms, collapse = " + ") else "none", "\n")
}
ic_orig <- interaction_check(orig_df, orig_x15)
cat("\n== Step 3: interactions under chosen post-processing ==\n")
print_interactions(ic_orig, orig_df, orig_x15)

# ---- Step 4: re-check min-CV and 1-SE among original configs and their grid neighbours ----
neighbour_set <- data.frame(
  x15 = c("8", "4", "8", "8", "6", "10", "4", "4"),
  df_other = c(3, 3, 2, 4, 3, 3, 2, 4),
  stringsAsFactors = FALSE
)
nb_res <- lapply(seq_len(nrow(neighbour_set)), function(i) {
  cv_pp(neighbour_set$df_other[i], neighbour_set$x15[i], character(0), chosen_pp)
})
neighbour_set$cv_mse <- sapply(nb_res, `[[`, "cv_mse")
neighbour_set$se <- sapply(nb_res, `[[`, "se")
neighbour_set$n_coef <- mapply(function(x, d) grid$n_coef[grid$x15 == x & grid$df_other == d],
                               neighbour_set$x15, neighbour_set$df_other)
orig_idx <- which(neighbour_set$x15 == orig_x15 & neighbour_set$df_other == orig_df)
pd <- t(sapply(nb_res, function(r) paired(r, nb_res[[orig_idx]])))
neighbour_set <- cbind(neighbour_set, pd)
j_min <- which.min(neighbour_set$cv_mse)
thr <- neighbour_set$cv_mse[j_min] + neighbour_set$se[j_min]
ok2 <- which(neighbour_set$cv_mse <= thr)
j_1se <- ok2[order(neighbour_set$n_coef[ok2], neighbour_set$cv_mse[ok2])][1]
cat("\n== Step 4: original configs and neighbours under chosen post-processing ==\n")
cat("(paired columns: config minus original min-CV config)\n")
nb_print <- neighbour_set
num <- sapply(nb_print, is.numeric)
nb_print[num] <- lapply(nb_print[num], function(x) round(x, 4))
print(nb_print, row.names = FALSE)
cat(sprintf("Min-CV: X15 %s, df %d (CV MSE %.4f, SE %.4f)\n", neighbour_set$x15[j_min],
            neighbour_set$df_other[j_min], neighbour_set$cv_mse[j_min], neighbour_set$se[j_min]))
cat(sprintf("1-SE threshold = %.4f; 1-SE: X15 %s, df %d (CV MSE %.4f, %d coefficients)\n", thr,
            neighbour_set$x15[j_1se], neighbour_set$df_other[j_1se], neighbour_set$cv_mse[j_1se],
            neighbour_set$n_coef[j_1se]))

new_better <- j_min != orig_idx &&
  neighbour_set$mean_diff[j_min] < -neighbour_set$se_diff[j_min]
if (new_better) {
  final_df <- neighbour_set$df_other[j_min]
  final_x15 <- neighbour_set$x15[j_min]
  cat("New min-CV config beats the original by more than 1 paired SE -> re-check interactions on it.\n")
  ic_final <- interaction_check(final_df, final_x15)
  print_interactions(ic_final, final_df, final_x15)
} else {
  final_df <- orig_df
  final_x15 <- orig_x15
  ic_final <- ic_orig
  cat("Original min-CV config kept (no configuration beats it by more than 1 paired SE).\n")
}

# ---- Step 5: final GAM ----
# Decision (user): when interactions 1 and 2 both pass but the combined model is worse than either
# single one, the final GAM uses interaction 1 only. It must have passed the keep rule.
int1_term <- sprintf("ns(X15, df = %s):X7", final_x15)
stopifnot(int1_term %in% ic_final$kept_terms)
final_extra <- int1_term
final_cv <- cv_pp(final_df, final_x15, final_extra, chosen_pp)
final_formula <- make_formula(final_df, final_x15, final_extra)(train)
cat("\n== Step 5: final GAM ==\n")
cat("Formula (fit on all 200 rows):\n")
print(final_formula)
cat("Post-processing:", chosen_pp, "\n")
cat(sprintf("CV MSE = %.4f, SE = %.4f\n", final_cv$cv_mse, final_cv$se))
cat("Fold MSE:", paste(sprintf("%.4f", final_cv$fold_mse), collapse = ", "), "\n")

pred_final <- fit_predict_pp(final_df, final_x15, final_extra, chosen_pp, train, test)
sub_path <- file.path(root, "GAM", "submission_gam.csv")
write_submission(pred_final, test, sub_path)
cat(sprintf("Saved %s (rows = %d, min = %.4f, max = %.4f, at floor = %d, X30 == 0 rows = %d)\n",
            sub_path, length(pred_final), min(pred_final), max(pred_final),
            sum(pred_final == min(train$y)), sum(test$X30 == 0)))
