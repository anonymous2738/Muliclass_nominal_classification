if (!requireNamespace("thiessen", quietly = TRUE)) {
  if (!requireNamespace("devtools", quietly = TRUE)) {
    install.packages("devtools")
  }
  Sys.setenv(THIESSEN_EXPERIMENTAL = "1")
  devtools::install_local("r", upgrade = "never")
}

if (!all(c("categorical_outcome", "core_experimental") %in%
         getNamespaceExports("thiessen"))) {
  stop(
    "The installed thiessen package lacks the required categorical features; ",
    "install the current local source with THIESSEN_EXPERIMENTAL=1.",
    call. = FALSE
  )
}
if (!thiessen::core_experimental()) {
  stop(
    "Thiessen was installed without the experimental core feature; ",
    "reinstall the local source with THIESSEN_EXPERIMENTAL=1.",
    call. = FALSE
  )
}

setting <- function(name, default, min = 1L) {
  value <- Sys.getenv(name, unset = as.character(default))
  number <- suppressWarnings(as.integer(value))
  if (!grepl("^[0-9]+$", value) || is.na(number) || number < min) {
    stop(name, " must be an integer of at least ", min, ".", call. = FALSE)
  }
  number
}

n_train <- setting("SIM_N_TRAIN", 500L)
n_test <- setting("SIM_N_TEST", 1000L)
n_predictors <- setting("SIM_N_PREDICTORS", 10L)
thiessen_chains <- setting("SIM_THIESSEN_CHAINS", 1L)
thiessen_tessellations <- setting("SIM_THIESSEN_TESSELLATIONS", 50L)
bart_trees <- setting("SIM_BART_TREES", 50L)
# Burn-in sweeps and retained draws per Thiessen chain and per BART classifier.
thiessen_burn_in <- setting("SIM_THIESSEN_BURN_IN", 10000L, min = 0L)
thiessen_draws <- setting("SIM_THIESSEN_DRAWS", 5000L)
bart_burn_in <- setting("SIM_BART_BURN_IN", 10000L, min = 0L)
bart_draws <- setting("SIM_BART_DRAWS", 5000L)
if (bart_draws > .Machine$integer.max - bart_burn_in) {
  stop("SIM_BART_BURN_IN and SIM_BART_DRAWS require too many sweeps.", call. = FALSE)
}
if (n_predictors < 5L) {
  stop("SIM_N_PREDICTORS must be at least 5 for Friedman-1.", call. = FALSE)
}

class_levels <- paste0("class_", seq_len(8L))
n_classes <- length(class_levels)

# Utility errors correlate within and between two groups of four classes.
class_groups <- rep(seq_len(2L), each = 4L)
error_covariance <- ifelse(outer(class_groups, class_groups, "=="), 0.75, -0.25)
diag(error_covariance) <- 1
dimnames(error_covariance) <- list(class_levels, class_levels)
error_cholesky <- chol(error_covariance)

friedman_signal <- function(x) {
  10 * sin(pi * x[, 1L] * x[, 2L]) +
    20 * (x[, 3L] - 0.5)^2 +
    10 * x[, 4L] +
    5 * x[, 5L]
}

set.seed(20261106)
x_reference <- matrix(runif(50000L * n_predictors), ncol = n_predictors)
signal_reference <- friedman_signal(x_reference)
signal_center <- mean(signal_reference)
signal_scale <- stats::sd(signal_reference)

generate_data <- function(seed) {
  set.seed(seed)
  x <- matrix(
    runif((n_train + n_test) * n_predictors),
    ncol = n_predictors
  )
  colnames(x) <- paste0("x", seq_len(n_predictors))
  signal <- 1.5 * (friedman_signal(x) - signal_center) / signal_scale
  utility_means <- outer(signal, seq(1, -1, length.out = n_classes))
  errors <- matrix(rnorm(length(signal) * n_classes), ncol = n_classes) %*%
    error_cholesky
  utilities <- utility_means + errors
  response <- factor(
    max.col(utilities, ties.method = "first"),
    levels = seq_len(n_classes),
    labels = class_levels
  )

  list(
    x_train = x[seq_len(n_train), , drop = FALSE],
    y_train = response[seq_len(n_train)],
    x_test = x[n_train + seq_len(n_test), , drop = FALSE],
    y_test = response[n_train + seq_len(n_test)]
  )
}

score_probabilities <- function(probabilities, truth, method) {
  probabilities <- as.matrix(probabilities)
  if (nrow(probabilities) != length(truth) ||
      ncol(probabilities) != n_classes ||
      any(!is.finite(probabilities)) ||
      any(probabilities < -1e-8) ||
      any(abs(rowSums(probabilities) - 1) > 1e-4)) {
    stop(method, " returned invalid class probabilities.", call. = FALSE)
  }

  predicted <- max.col(probabilities, ties.method = "first")
  truth_code <- as.integer(truth)
  recalls <- vapply(seq_len(n_classes), function(class_id) {
    in_class <- truth_code == class_id
    if (!any(in_class)) {
      stop("The test data is missing class ", class_levels[class_id], ".", call. = FALSE)
    }
    mean(predicted[in_class] == class_id)
  }, numeric(1))

  c(accuracy = mean(predicted == truth_code), balanced_accuracy = mean(recalls))
}

fit_thiessen <- function(data, seed) {
  set.seed(seed)
  control <- thiessen::thiessen_control(
    outcome = thiessen::categorical_outcome(categories = n_classes),
    tessellations = thiessen_tessellations,
    general_params = thiessen::general_params(
      burn_in = thiessen_burn_in,
      draws = thiessen_draws
    )
  )
  fit <- progressr::with_progress(
    thiessen::thiessen(
      x = data$x_train,
      y = data$y_train,
      control = control,
      seed = seed,
      chains = thiessen_chains
    ),
    handlers = progressr::handler_txtprogressbar(enable = TRUE, clear = FALSE),
    enable = TRUE
  )
  probabilities <- predict(fit, newdata = data$x_test, type = "probs")
  probabilities[, class_levels, drop = FALSE]
}

fit_bart <- function(data, seed) {
  set.seed(seed)
  fit <- BART::mbart(
    x.train = data$x_train,
    y.train = as.integer(data$y_train),
    x.test = data$x_test,
    ntree = bart_trees,
    nskip = bart_burn_in,
    ndpost = bart_draws,
    keepevery = 1L
  )
  matrix(
    fit$prob.test.mean,
    nrow = nrow(data$x_test),
    byrow = TRUE,
    dimnames = list(NULL, class_levels)
  )
}

fit_random_forest <- function(data, seed) {
  set.seed(seed)
  train <- data.frame(y = data$y_train, data$x_train, check.names = FALSE)
  fit <- ranger::ranger(y ~ ., data = train, probability = TRUE, seed = seed)
  probabilities <- predict(fit, data = as.data.frame(data$x_test))$predictions
  probabilities[, class_levels, drop = FALSE]
}

methods <- list(
  AddiVortes = fit_thiessen,
  BART = fit_bart,
  RandomForest = fit_random_forest
)

data <- generate_data(10001L)
train_counts <- table(factor(data$y_train, levels = class_levels))
if (any(train_counts == 0L)) {
  stop("Training data is missing a class; increase SIM_N_TRAIN.", call. = FALSE)
}

prevalence <- as.list(as.numeric(prop.table(table(
  factor(data$y_test, levels = class_levels)
))))
names(prevalence) <- paste0("test_prop_", class_levels)

result_rows <- lapply(names(methods), function(method_name) {
  elapsed <- system.time({
    probabilities <- methods[[method_name]](data, 20001L)
  })[["elapsed"]]
  scores <- score_probabilities(probabilities, data$y_test, method_name)
  as.data.frame(c(
    list(
      scenario = "friedman_correlated_utilities",
      method = method_name,
      fit_predict_seconds = elapsed,
      accuracy = unname(scores["accuracy"]),
      balanced_accuracy = unname(scores["balanced_accuracy"])
    ),
    prevalence
  ))
})

results <- do.call(rbind, result_rows)
print(results)
