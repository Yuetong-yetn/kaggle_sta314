# Create a fixed 10-fold assignment for the 200 training observations.
# Seed 314. Output: 10_fold/folds.csv with columns row (row index in trainingdata.csv) and fold (1-10).
# This file is generated once and reused by every model.

args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("^--file=", "", args[grep("^--file=", args)])
fold_dir <- if (length(script_path) == 1) normalizePath(dirname(script_path)) else file.path(getwd(), "10_fold")
root <- normalizePath(file.path(fold_dir, ".."))

out_file <- file.path(fold_dir, "folds.csv")
if (file.exists(out_file)) stop("folds.csv already exists; delete it manually to regenerate.")

train <- read.csv(file.path(root, "data", "trainingdata.csv"))
n <- nrow(train)
K <- 10

set.seed(314)
fold <- sample(rep(seq_len(K), length.out = n))

write.csv(data.frame(row = seq_len(n), fold = fold), out_file, row.names = FALSE)
cat("Saved:", out_file, "\n")
print(table(fold))
