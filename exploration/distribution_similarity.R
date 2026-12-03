# Find predictors with nearly identical distributions.
# Distributions use the predictors of both training (200) and test (8000) data; correlations with y
# use the training data only.
#   Part 1: quantile distance d(a, b) = max_q |Q_a(q) - Q_b(q)| / mean(sd_a, sd_b), q = 0.05, ..., 0.95.
#           For each variable, report its nearest variable and the distance.
#   Part 2: variables with zero proportion > 30%: zero proportions, and the same quantile distance
#           computed on the non-zero parts only (nearest among these variables).
#   Part 3: discrete variables with fewer than 15 unique values: pairs with identical value sets;
#           explicit check for X3 vs. X28.

args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("^--file=", "", args[grep("^--file=", args)])
root <- if (length(script_path) == 1) normalizePath(file.path(dirname(script_path), "..")) else getwd()

train <- read.csv(file.path(root, "data", "trainingdata.csv"))
test <- read.csv(file.path(root, "data", "test_predictors.csv"))
x_names <- setdiff(names(train), "y")
X <- rbind(train[, x_names], test[, x_names])
r_y <- sapply(x_names, function(v) cor(train[[v]], train$y))
probs <- seq(0.05, 0.95, by = 0.05)

qdist <- function(a, b) {
  max(abs(quantile(a, probs, names = FALSE) - quantile(b, probs, names = FALSE))) /
    mean(c(sd(a), sd(b)))
}

nearest_table <- function(vars, values) {
  D <- matrix(Inf, length(vars), length(vars), dimnames = list(vars, vars))
  for (i in seq_along(vars)) for (j in seq_along(vars)) {
    if (i != j) D[i, j] <- qdist(values[[vars[i]]], values[[vars[j]]])
  }
  nn <- vars[apply(D, 1, which.min)]
  out <- data.frame(variable = vars, nearest = nn, distance = apply(D, 1, min),
                    r_variable = r_y[vars], r_nearest = r_y[nn], row.names = NULL)
  out[order(out$distance), ]
}

fmt <- function(df) {
  num <- sapply(df, is.numeric)
  df[num] <- lapply(df[num], round, 4)
  df
}

# ---- Part 1 ----
cat("== Part 1: nearest variable by quantile distance (all values) ==\n")
p1 <- nearest_table(x_names, as.list(X))
print(fmt(p1), row.names = FALSE)

# ---- Part 2 ----
zero_prop <- sapply(x_names, function(v) mean(X[[v]] == 0))
zi_vars <- x_names[zero_prop > 0.30]
cat("\n== Part 2: variables with zero proportion > 30% ==\n")
print(data.frame(variable = zi_vars, zero_prop = round(zero_prop[zi_vars], 4),
                 n_nonzero = sapply(zi_vars, function(v) sum(X[[v]] != 0)),
                 row.names = NULL), row.names = FALSE)
nonzero <- lapply(setNames(zi_vars, zi_vars), function(v) X[[v]][X[[v]] != 0])
p2 <- nearest_table(zi_vars, nonzero)
p2$zero_prop_variable <- zero_prop[p2$variable]
p2$zero_prop_nearest <- zero_prop[p2$nearest]
names(p2)[names(p2) == "distance"] <- "nonzero_distance"
p2 <- p2[, c("variable", "nearest", "zero_prop_variable", "zero_prop_nearest",
             "nonzero_distance", "r_variable", "r_nearest")]
cat("\nNearest variable by quantile distance of the non-zero parts:\n")
print(fmt(p2), row.names = FALSE)

# ---- Part 3 ----
n_unique <- sapply(x_names, function(v) length(unique(X[[v]])))
disc_vars <- x_names[n_unique < 15]
vsets <- lapply(setNames(disc_vars, disc_vars), function(v) sort(unique(X[[v]])))
cat("\n== Part 3: discrete variables (< 15 unique values) and their value sets ==\n")
for (v in disc_vars) cat(sprintf("%-4s (%2d): %s\n", v, length(vsets[[v]]),
                                 paste(signif(vsets[[v]], 6), collapse = ", ")))
pairs <- combn(disc_vars, 2)
same <- apply(pairs, 2, function(p) identical(vsets[[p[1]]], vsets[[p[2]]]))
p3 <- data.frame(var_1 = pairs[1, same], var_2 = pairs[2, same],
                 r_var_1 = r_y[pairs[1, same]], r_var_2 = r_y[pairs[2, same]], row.names = NULL)
cat("\nPairs with identical value sets:\n")
print(fmt(p3), row.names = FALSE)

cat("\nX3 vs X28 value sets identical:", identical(vsets[["X3"]], vsets[["X28"]]), "\n")
cat("Frequencies (train + test):\n")
print(rbind(X3 = table(factor(X$X3, levels = vsets[["X3"]])),
            X28 = table(factor(X$X28, levels = vsets[["X28"]]))))
