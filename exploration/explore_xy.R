# Exploration: marginal relationship between each predictor X and response y
# - Pearson correlation of each X with y, sorted by |r| (descending)
# - One combined PNG with a scatter plot of y vs each X
# Data in data/ is read only; all outputs go to exploration/.

# Locate project root (works with Rscript from any working directory)
args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("^--file=", "", args[grep("^--file=", args)])
root <- if (length(script_path) == 1) normalizePath(file.path(dirname(script_path), "..")) else getwd()
out_dir <- file.path(root, "exploration")

train <- read.csv(file.path(root, "data", "trainingdata.csv"))
x_names <- setdiff(names(train), "y")

# ---- Pearson correlation table ----
r <- sapply(x_names, function(v) cor(train[[v]], train$y, method = "pearson"))
n_unique <- sapply(x_names, function(v) length(unique(train[[v]])))
cor_table <- data.frame(
  variable = x_names,
  pearson_r = round(r, 4),
  abs_r = round(abs(r), 4),
  n_unique = n_unique,
  row.names = NULL
)
cor_table <- cor_table[order(-cor_table$abs_r), ]
cor_table$rank <- seq_len(nrow(cor_table))
cor_table <- cor_table[, c("rank", "variable", "pearson_r", "abs_r", "n_unique")]

write.csv(cor_table, file.path(out_dir, "pearson_correlation_ranking.csv"), row.names = FALSE)
cat("Pearson correlation with y (sorted by |r|):\n")
print(cor_table, row.names = FALSE)

# Discrete predictors (<= 12 unique values) get box plots; the rest get scatter plots
discrete_max_unique <- 12
ordered_vars <- cor_table$variable
discrete_vars <- ordered_vars[n_unique[ordered_vars] <= discrete_max_unique]
continuous_vars <- ordered_vars[n_unique[ordered_vars] > discrete_max_unique]
cat("\nDiscrete predictors (box plots):", paste(discrete_vars, collapse = ", "), "\n")
cat("Continuous predictors (scatter plots):", paste(continuous_vars, collapse = ", "), "\n")

# ---- Combined scatter plot for continuous predictors (panels ordered by |r|) ----
png(file.path(out_dir, "scatter_y_vs_X.png"), width = 2000, height = 2500, res = 150)
par(mfrow = c(5, 4), mar = c(3.2, 3.2, 2, 0.5), mgp = c(2, 0.6, 0))
for (v in continuous_vars) {
  plot(train[[v]], train$y, pch = 16, cex = 0.5, col = rgb(0, 0, 0, 0.5),
       xlab = v, ylab = "y",
       main = sprintf("%s  (r = %.3f)", v, r[v]), cex.main = 0.95)
}
dev.off()

# ---- Combined box plot for discrete predictors (panels ordered by |r|) ----
png(file.path(out_dir, "boxplot_y_by_X.png"), width = 2000, height = 2000, res = 150)
par(mfrow = c(4, 4), mar = c(3.2, 3.2, 2, 0.5), mgp = c(2, 0.6, 0))
for (v in discrete_vars) {
  g <- factor(round(train[[v]], 2))
  boxplot(train$y ~ g, xlab = v, ylab = "y", cex.axis = 0.8,
          main = sprintf("%s  (r = %.3f)", v, r[v]), cex.main = 0.95)
}
dev.off()
cat("\nSaved: exploration/pearson_correlation_ranking.csv,",
    "exploration/scatter_y_vs_X.png, exploration/boxplot_y_by_X.png\n")
