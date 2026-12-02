pkgs <- c("remotes", "glmnet", "BART", "AddiVortes", "bartisan",
          "parallel", "pbapply", "progressr")
for (p in pkgs) if (!requireNamespace(p, quietly = TRUE)) install.packages(p)


library(BART)
library(glmnet)
library(thiessen)
source(file.path("Classification_testing", "simulation_plot_helpers.R"))

increasing_class_counts <- c(3L, 5L, 7L,10L,12L)

interaction_signal <- function(x, K) {
  if (!is.matrix(x) || !is.numeric(x) || ncol(x) < 12L ||
      length(K) != 1L || !is.numeric(K) || !is.finite(K) ||
      K != floor(K) || !K %in% increasing_class_counts ||
      any(!is.finite(x[, 1:12, drop = FALSE]))) {
    stop("x must have twelve finite active predictors and K must be one of 3, 5, 7, 10, or 12.")
  }
  k <- seq_len(K)
  a <- (k - 1L) %% 12L + 1L
  b <- (k + 1L) %% 12L + 1L
  c <- (k + 3L) %% 12L + 1L
  d <- (k + 5L) %% 12L + 1L
  e <- (k + 7L) %% 12L + 1L
  h <- (k + 9L) %% 12L + 1L
  cbind(
    3 * sin(pi * x[, a] * x[, b]) +
      2 * cos(pi * (x[, c] + x[, d])) +
      2 * (x[, e] - 0.5) * (x[, h] - 0.5)
  )
}

interaction_probabilities <- function(x, alpha, gamma = 1) {
  if (!is.matrix(x) || !is.numeric(x) || ncol(x) < 12L ||
      any(!is.finite(x[, 1:12, drop = FALSE])) ||
      !is.numeric(alpha) || !(length(alpha) %in% increasing_class_counts) ||
      any(!is.finite(alpha)) ||
      !is.numeric(gamma) || length(gamma) != 1L || !is.finite(gamma) || gamma <= 0) {
    stop("Valid predictors, class intercepts and a positive gamma are required.")
  }
  K <- length(alpha)
  logits <- sweep(gamma * interaction_signal(x, K), 2L, alpha, "+")
  if (any(!is.finite(logits))) stop("Non-finite class logits.")
  weights <- exp(logits - apply(logits, 1L, max))
  result <- weights / rowSums(weights)
  colnames(result) <- paste0("Class_", seq_len(K))
  result
}

interaction_calibration_cache <- new.env(parent = emptyenv())

calibrate_interaction_intercepts <- function(K, gamma) {
  key <- paste(K, format(gamma, digits = 17L, scientific = TRUE), sep = ":")
  if (exists(key, envir = interaction_calibration_cache, inherits = FALSE)) {
    return(get(key, envir = interaction_calibration_cache, inherits = FALSE))
  }

  radical_inverse <- function(index, base) {
    value <- numeric(length(index))
    factor <- 1 / base
    while (any(index > 0L)) {
      value <- value + factor * (index %% base)
      index <- index %/% base
      factor <- factor / base
    }
    value
  }
  primes <- c(2L, 3L, 5L, 7L, 11L, 13L, 17L, 19L, 23L, 29L, 31L, 37L)
  n_reference <- 65536L
  reference_x <- vapply(primes, function(base) {
    radical_inverse(seq_len(n_reference), base)
  }, numeric(n_reference))
  reference <- gamma * interaction_signal(reference_x, K)
  probabilities <- function(logits) {
    weights <- exp(logits - apply(logits, 1L, max))
    weights / rowSums(weights)
  }
  objective <- function(a) {
    logits <- sweep(reference, 2L, c(a, 0), "+")
    maxima <- apply(logits, 1L, max)
    mean(maxima + log(rowSums(exp(logits - maxima)))) - sum(a) / K
  }
  gradient <- function(a) {
    colMeans(probabilities(sweep(reference, 2L, c(a, 0), "+")))[seq_len(K - 1L)] -
      1 / K
  }
  calibration <- optim(rep(0, K - 1L), objective, gradient, method = "BFGS",
                       control = list(reltol = 1e-10, maxit = 1000L))
  if (calibration$convergence != 0L ||
      max(abs(gradient(calibration$par))) > 1e-5) {
    stop("Could not calibrate balanced class intercepts.")
  }
  alpha <- c(calibration$par, 0)
  assign(key, alpha, envir = interaction_calibration_cache)
  alpha
}

sim_interaction <- function(N, P, gamma = 1, alpha = NULL, K = 3L) {
  if (length(N) != 1L || !is.numeric(N) || !is.finite(N) ||
      N < 1 || N != floor(N) ||
      length(P) != 1L || !is.numeric(P) || !is.finite(P) ||
      P < 12 || P != floor(P)) {
    stop("N must be a positive integer and P must be an integer of at least 12.")
  }
  if (length(K) != 1L || !is.numeric(K) || !is.finite(K) ||
      K != floor(K) || !K %in% increasing_class_counts) {
    stop("K must be one of 2, 3, 5, 7, or 10.")
  }
  if (length(gamma) != 1L || !is.numeric(gamma) ||
      !is.finite(gamma) || gamma <= 0) {
    stop("gamma must be a finite positive number.")
  }
  if (!is.null(alpha) &&
      (!is.numeric(alpha) || length(alpha) != K || any(!is.finite(alpha)))) {
    stop("alpha must be NULL or a vector of K finite numbers.")
  }

  if (is.null(alpha)) {
    alpha <- calibrate_interaction_intercepts(K, gamma)
  }

  X <- matrix(runif(N * P), nrow = N, ncol = P)
  prob <- interaction_probabilities(X, alpha, gamma)
  u <- runif(N)
  cumulative <- t(apply(prob, 1L, cumsum))
  class_code <- 1L + rowSums(sweep(
    cumulative[, seq_len(K - 1L), drop = FALSE], 1L, u, "<"
  ))
  Y <- factor(class_code, levels = seq_len(K), labels = colnames(prob))
  list(X = X, Y = Y, probabilities = prob, alpha = alpha, gamma = gamma)
}

bart_settings <- list(
  ntree = 50L, ndpost = 1000L, nskip = 5000L, keepevery = 1L
)
addivortes_settings <- list(
  m = 50L, totalMCMCIter = 6000L, mcmcBurnIn = 5000L, thinning = 1L,
  showProgress = FALSE
)
bartisan_settings <- list(
  num_trees = 50L, num_burn = 5000L, num_draws = 1000L,
  probability_replicates = 100L
)

n_train <- 400L
n_test <- 200L
simulation_results <- vector("list", length(increasing_class_counts))
baseline_results <- vector("list", length(increasing_class_counts))

for (i in seq_along(increasing_class_counts)) {
  K <- increasing_class_counts[i]
  set.seed(10012001L)
  training_data <- sim_interaction(n_train, 12L, K = K)
  test_data <- sim_interaction(n_test, 12L, K = K)
  fit_seed <- 1996L + K

  outcome <- if (K == 2L) {
    thiessen::probit_outcome()
  } else {
    thiessen::categorical_outcome(categories = K)
  }
  control_classification <- thiessen::thiessen_control(
    outcome = outcome,
    mean_params = thiessen::term_params(
      tessellations = 50L,
      lambda_c = 4,
      k = 3,
      structure = thiessen::structure_params(omega = 1.5)
    ),
    general_params = thiessen::general_params(
      burn_in = 5000L,
      draws = 1000L,
      thinning = 1L
    )
  )

  set.seed(fit_seed)
  thiessen_timing <- system.time({
    fit_thiessen <- thiessen::thiessen(
      x = training_data$X,
      y = training_data$Y,
      chains = 1L,
      threads = 1L,
      seed = fit_seed,
      control = control_classification
    )
    if (K == 2L) {
      p_class_2 <- predict(fit_thiessen, newdata = test_data$X, type = "mean")
      thiessen_probabilities <- cbind(1 - p_class_2, p_class_2)
      colnames(thiessen_probabilities) <- levels(test_data$Y)
    } else {
      thiessen_probabilities <- predict(
        fit_thiessen, newdata = test_data$X, type = "probs"
      )
      thiessen_probabilities <- thiessen_probabilities[
        , levels(test_data$Y), drop = FALSE
      ]
    }
  })[["elapsed"]]

  set.seed(fit_seed)
  bart_timing <- system.time({
    fit_bart <- do.call(
      BART::mbart,
      c(list(
        x.train = training_data$X,
        y.train = as.integer(training_data$Y),
        x.test = test_data$X
      ), bart_settings)
    )
    if (length(fit_bart$prob.test.mean) != n_test * K) {
      stop("BART returned an unexpected number of class probabilities.")
    }
    bart_probabilities <- matrix(
      fit_bart$prob.test.mean,
      nrow = n_test,
      byrow = TRUE,
      dimnames = list(NULL, levels(test_data$Y))
    )
  })[["elapsed"]]

  set.seed(fit_seed)
  addivortes_timing <- system.time({
    fit_addivortes <- AddiVortes::AddiVortes(
      y = training_data$Y,
      x = training_data$X,
      m = addivortes_settings$m,
      totalMCMCIter = addivortes_settings$totalMCMCIter,
      mcmcBurnIn = addivortes_settings$mcmcBurnIn,
      thinning = addivortes_settings$thinning,
      showProgress = addivortes_settings$showProgress
    )
    addivortes_probabilities <- predict(
      fit_addivortes, newdata = test_data$X, type = "response",
      showProgress = FALSE
    )
    if (!is.matrix(addivortes_probabilities) ||
        !all(dim(addivortes_probabilities) == c(n_test, K)) ||
        is.null(colnames(addivortes_probabilities)) ||
        !setequal(colnames(addivortes_probabilities), levels(test_data$Y)) ||
        any(!is.finite(addivortes_probabilities)) ||
        any(addivortes_probabilities < 0 | addivortes_probabilities > 1) ||
        any(abs(rowSums(addivortes_probabilities) - 1) > 1e-6)) {
      stop("CRAN AddiVortes returned invalid class probabilities.")
    }
    addivortes_probabilities <- addivortes_probabilities[
      , levels(test_data$Y), drop = FALSE
    ]
  })[["elapsed"]]

  set.seed(fit_seed)
  bartisan_timing <- system.time({
    bartisan_newdata <- as.data.frame(test_data$X)
    names(bartisan_newdata) <- paste0("X", seq_len(ncol(test_data$X)))
    fit_bartisan <- bartisan::bartisan(
      Y ~ .,
      data = data.frame(Y = training_data$Y, training_data$X),
      family = bartisan::multinomial(
        link = "probit",
        reference = levels(training_data$Y)[1L],
        replicates = bartisan_settings$probability_replicates
      ),
      num_trees = bartisan_settings$num_trees,
      num_burn = bartisan_settings$num_burn,
      num_draws = bartisan_settings$num_draws,
      chains = 1L,
      verbose = FALSE
    )
    bartisan_probabilities <- predict(
      fit_bartisan, newdata = bartisan_newdata, type = "prob"
    )
    if (!is.matrix(bartisan_probabilities) ||
        !all(dim(bartisan_probabilities) == c(n_test, K)) ||
        is.null(colnames(bartisan_probabilities)) ||
        !setequal(colnames(bartisan_probabilities), levels(test_data$Y)) ||
        any(!is.finite(bartisan_probabilities)) ||
        any(bartisan_probabilities < 0 | bartisan_probabilities > 1) ||
        any(abs(rowSums(bartisan_probabilities) - 1) > 1e-6)) {
      stop("bartisan returned invalid class probabilities.")
    }
    bartisan_probabilities <- bartisan_probabilities[
      , levels(test_data$Y), drop = FALSE
    ]
  })[["elapsed"]]

  equal_probabilities <- matrix(
    1 / K, nrow = n_test, ncol = K,
    dimnames = list(NULL, levels(test_data$Y))
  )
  simulation_results[[i]] <- data.frame(
    K = K,
    model = c("Thiessen", "BART", "AddiVortes (CRAN)", "bartisan (mpbart)"),
    accuracy = c(
      mean(max.col(thiessen_probabilities, ties.method = "first") ==
             as.integer(test_data$Y)),
      mean(max.col(bart_probabilities, ties.method = "first") ==
             as.integer(test_data$Y)),
      mean(max.col(addivortes_probabilities, ties.method = "first") ==
             as.integer(test_data$Y)),
      mean(max.col(bartisan_probabilities, ties.method = "first") ==
             as.integer(test_data$Y))
    ),
    probability_mse = c(
      mean((thiessen_probabilities - test_data$probabilities)^2),
      mean((bart_probabilities - test_data$probabilities)^2),
      mean((addivortes_probabilities - test_data$probabilities)^2),
      mean((bartisan_probabilities - test_data$probabilities)^2)
    ),
    seconds = c(thiessen_timing, bart_timing, addivortes_timing,
                bartisan_timing)
  )
  baseline_results[[i]] <- data.frame(
    K = K,
    model = "Equal probability",
    probability_mse = mean((equal_probabilities - test_data$probabilities)^2)
  )
}

simulation_results <- do.call(rbind, simulation_results)
probability_mse_results <- rbind(
  simulation_results[, c("K", "model", "probability_mse")],
  do.call(rbind, baseline_results)
)
print(simulation_results, row.names = FALSE)

plot_metric_by_class_count <- function(
    results, metric, ylab, ylim = NULL,
    models = c("Thiessen", "BART", "AddiVortes (CRAN)", "bartisan (mpbart)")) {
  colours <- c(Thiessen = "darkorange", BART = "darkorchid",
               "AddiVortes (CRAN)" = "steelblue",
               "bartisan (mpbart)" = "forestgreen",
               "Equal probability" = "grey40")
  point_types <- c(Thiessen = 16L, BART = 17L,
                   "AddiVortes (CRAN)" = 18L, "bartisan (mpbart)" = 15L,
                   "Equal probability" = 1L)
  if (is.null(ylim)) {
    ylim <- range(c(0, results[[metric]]), finite = TRUE)
  }
  plot(NA, xlim = range(increasing_class_counts), ylim = ylim,
       xaxt = "n", xlab = "Number of classes (K)", ylab = ylab)
  axis(1, at = increasing_class_counts)
  for (model in models) {
    rows <- results[results$model == model, , drop = FALSE]
    rows <- rows[order(rows$K), , drop = FALSE]
    lines(rows$K, rows[[metric]], type = "o",
          col = colours[[model]], pch = point_types[[model]], lwd = 2)
  }
  legend("topright",
         legend = ifelse(models == "Thiessen", "AddiVortes", models),
         col = colours[models],
         pch = point_types[models], lty = 1, lwd = 2, bty = "n")
}

save_simulation_plot("Increasing_K_accuracy",
  plot_metric_by_class_count(
  simulation_results, "accuracy", "Test accuracy", ylim = c(0, 1)
  )
)
save_simulation_plot("Increasing_K_time",
  plot_metric_by_class_count(
  simulation_results, "seconds", "Fit and prediction time (seconds)"
  )
)
save_simulation_plot("Increasing_K_probability_mse",
  plot_metric_by_class_count(
  probability_mse_results, "probability_mse",
  "Probability MSE",
  models = c("Thiessen", "BART", "AddiVortes (CRAN)",
             "bartisan (mpbart)", "Equal probability")
  )
)
save_simulation_plot("Increasing_K_probability_mse_addivortes_bart_equal_probability",
  plot_metric_by_class_count(
  probability_mse_results[
    probability_mse_results$model %in%
      c("Thiessen", "BART", "Equal probability"), ],
  "probability_mse", "Probability MSE",
  models = c("Thiessen", "BART", "Equal probability")
  )
)

save_simulation_plot("Increasing_K_time_without_bartisan",
  plot_metric_by_class_count(
  simulation_results[simulation_results$model != "bartisan (mpbart)", ],
  "seconds", "Fit and prediction time (seconds)",
  models = c("Thiessen", "BART")
  )
)
save_simulation_plot("Increasing_K_accuracy_without_bartisan",
  plot_metric_by_class_count(
  simulation_results[simulation_results$model != "bartisan (mpbart)", ],
  "accuracy", "Test accuracy", ylim = c(0, 1),
  models = c("Thiessen", "BART")
  )
)
