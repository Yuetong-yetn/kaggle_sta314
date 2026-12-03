# Compare variable selection rules using a random forest (ntree = 500, default mtry) as downstream model.
# Rules:
#   (a) all 32 predictors
#   (b) top-m predictors by random forest permutation importance, m in {4,6,8,10,12,14,16,20}.
#       The ranking is computed within the training part of each outer fold exactly as in
#       variable_selection.R (set.seed(314 + k), ntree = 1000, importance(type = 1, scale = FALSE)).
#   (c) fixed sets chosen from the previous step's analysis (c6, c7, c9, c10, c12).
#       Note: these sets were chosen after looking at all 200 observations, so their CV MSE is
#       optimistic. They are reported for reference only and excluded from the automatic choice.
# Downstream RF: set.seed(314 + k) before each fit in fold k.
# The final variable set is chosen automatically among rules (a) and (b) only (lowest CV MSE)
# and applied to the full training data.
# Each (c) set is also compared with the best (b) rule in a paired way (fold-wise MSE differences).

suppressPackageStartupMessages(library(randomForest))

args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("^--file=", "", args[grep("^--file=", args)])
root <- if (length(script_path) == 1) normalizePath(file.path(dirname(script_path), "..")) else getwd()
source(file.path(root, "10_fold", "cv_utils.R"))

train <- load_train(root)
folds <- load_folds(root)
x_names <- setdiff(names(train), "y")
K <- 10
m_grid <- c(4, 6, 8, 10, 12, 14, 16, 20)

fixed_sets <- list(
  c6 = c("X7", "X15", "X17", "X5", "X30", "X9"),
  c7 = c("X7", "X15", "X17", "X5", "X30", "X9", "X3"),
  c9 = c("X7", "X15", "X17", "X5", "X30", "X9", "X3", "X1", "X14")
)
fixed_sets$c10 <- c(fixed_sets$c9, "X12")
fixed_sets$c12 <- c(fixed_sets$c10, "X4", "X10")

rule_names <- c("a_all32", paste0("b_top", m_grid), paste0("c_", names(fixed_sets)))
fold_mse <- matrix(NA_real_, nrow = K, ncol = length(rule_names), dimnames = list(NULL, rule_names))
fold_rank_order <- vector("list", K)

rf_fit_mse <- function(vars, tr, va, seed) {
  set.seed(seed)
  fit <- randomForest(x = tr[, vars, drop = FALSE], y = tr$y, ntree = 500)
  mean((va$y - predict(fit, va[, vars, drop = FALSE]))^2)
}

for (k in seq_len(K)) {
  tr <- train[folds != k, ]
  va <- train[folds == k, ]

  # Importance ranking within the training part (same as variable_selection.R)
  set.seed(314 + k)
  rf_imp <- randomForest(y ~ ., data = tr, ntree = 1000, importance = TRUE)
  imp <- importance(rf_imp, type = 1, scale = FALSE)[x_names, 1]
  ranked <- x_names[order(-imp)]
  fold_rank_order[[k]] <- ranked

  fold_mse[k, "a_all32"] <- rf_fit_mse(x_names, tr, va, 314 + k)
  for (m in m_grid) {
    fold_mse[k, paste0("b_top", m)] <- rf_fit_mse(ranked[1:m], tr, va, 314 + k)
  }
  for (s in names(fixed_sets)) {
    fold_mse[k, paste0("c_", s)] <- rf_fit_mse(fixed_sets[[s]], tr, va, 314 + k)
  }
  cat("Fold", k, "done\n")
}

# Sanity check: top-10 by mean rank should match variable_selection.R
cat("\nFold-wise top 10 by importance:\n")
for (k in seq_len(K)) cat(sprintf("Fold %2d: %s\n", k, paste(fold_rank_order[[k]][1:10], collapse = ", ")))

summary_table <- data.frame(
  rule = rule_names,
  n_vars = c(32, m_grid, sapply(fixed_sets, length)),
  cv_mse = colMeans(fold_mse),
  se = apply(fold_mse, 2, sd) / sqrt(K),
  row.names = NULL
)
cat("\n== CV MSE by rule ==\n")
print(transform(summary_table, cv_mse = round(cv_mse, 4), se = round(se, 4)), row.names = FALSE)

cat("\n== Fold MSE by rule ==\n")
print(round(fold_mse, 4))

# m selection within rule (b)
b_table <- summary_table[grepl("^b_", summary_table$rule), ]
b_table$param <- b_table$n_vars
m_min <- b_table$param[which.min(b_table$cv_mse)]
m_1se <- one_se_select(b_table, complexity = b_table$param)$param
cat(sprintf("\n(b) Min-CV m = %d (CV MSE = %.4f, SE = %.4f)\n", m_min,
            b_table$cv_mse[b_table$param == m_min], b_table$se[b_table$param == m_min]))
cat(sprintf("(b) 1-SE threshold = %.4f\n", min(b_table$cv_mse) + b_table$se[which.min(b_table$cv_mse)]))
cat(sprintf("(b) 1-SE m = %d (CV MSE = %.4f, SE = %.4f)\n", m_1se,
            b_table$cv_mse[b_table$param == m_1se], b_table$se[b_table$param == m_1se]))

# Paired comparison: each (c) set vs. the best (b) rule (fold-wise MSE differences, c - b)
b_best <- paste0("b_top", m_min)
c_rules <- paste0("c_", names(fixed_sets))
paired <- data.frame(
  rule = c_rules,
  vs = b_best,
  mean_diff = sapply(c_rules, function(r) mean(fold_mse[, r] - fold_mse[, b_best])),
  se_diff = sapply(c_rules, function(r) sd(fold_mse[, r] - fold_mse[, b_best]) / sqrt(K)),
  folds_c_better = sapply(c_rules, function(r) sum(fold_mse[, r] < fold_mse[, b_best])),
  row.names = NULL
)
cat("\n== Paired comparison: (c) minus", b_best, "(negative = (c) better) ==\n")
print(transform(paired, mean_diff = round(mean_diff, 4), se_diff = round(se_diff, 4)), row.names = FALSE)

# Best rule among (a) and (b) only, applied to the full training data
ab_table <- summary_table[!grepl("^c_", summary_table$rule), ]
best_rule <- ab_table$rule[which.min(ab_table$cv_mse)]
cat("\nBest rule among (a) and (b) by CV MSE:", best_rule, "\n")
if (best_rule == "a_all32") {
  final_vars <- x_names
} else if (grepl("^b_", best_rule)) {
  m_best <- as.integer(sub("b_top", "", best_rule))
  set.seed(314)
  rf_full <- randomForest(y ~ ., data = train, ntree = 1000, importance = TRUE)
  imp_full <- importance(rf_full, type = 1, scale = FALSE)[x_names, 1]
  ord <- order(-imp_full)
  cat("\nFull-data importance ranking (seed 314, ntree = 1000):\n")
  print(data.frame(rank = seq_along(ord), variable = x_names[ord],
                   importance = round(imp_full[ord], 4)), row.names = FALSE)
  final_vars <- x_names[ord][1:m_best]
}
cat("\nFinal variable set (", length(final_vars), "):", paste(final_vars, collapse = ", "), "\n")
