# Multiclass classification study. Run from the repository root with
# Rscript Classification_testing/Simulation_Study.R. This is computationally
# demanding: CV fits every grid point in every fold, repetition and K.
# When sourcing interactively, run study_results <- run_study() afterwards.
# Install the local thiessen package with THIESSEN_EXPERIMENTAL=1.
# Test labels are never used for tuning. Coverage compares Bayesian credible
# intervals for P(Y = k | X) with independently simulated oracle probabilities,
# not with binary outcomes. Oracle and posterior probabilities have Monte Carlo
# error. The intervals condition on the selected hyperparameters and model;
# good predictive performance or nominal coverage is not guaranteed.
# Performance-plot error bars are 95% t intervals across simulated datasets;
# three default repetitions are illustrative and give imprecise intervals.
# diagnostics.csv summarises probability-draw R-hat and bulk ESS for the
# first 20 test observations, not the convergence of every model parameter.
# class_imbalance is a utility shift from the first to last class; zero gives
# the original balanced-prior design.

study_config <- list(
  classes = c(3L, 4L, 5L),
  repetitions = 3L,
  n_train = 200L,
  n_test = 200L,
  p = 10L,
  signal = 1,
  rho = 0.4,
  class_imbalance = 0,
  folds = 3L,
  seed = 20261111L,
  oracle_simulations = 20000L,
  interval_level = 0.95,
  output_dir = "Classification_testing/simulation_results",
  # MCMC iterations are per chain. CV and final budgets can differ.
  # These shared settings apply to Thiessen and mbart.
  cv_burn = 500L, cv_draws = 500L,
  final_burn = 1500L, final_draws = 1500L,
  thiessen_chains = 2L, thiessen_threads = 2L,
  # bartisan has its own CV and final-fit MCMC budgets.
  bartisan_cv_burn = 100L, bartisan_cv_draws = 100L,
  bartisan_final_burn = 200L, bartisan_final_draws = 200L,
  bartisan_chains = 1L, bartisan_threads = 1L,
  bartisan_probability_replicates = 100L,
  rf_trees = 500L,
  threads = 2L
)

# Grids are selected by mean validation log loss. Tree counts and prior scales
# for Bayesian methods are tuned, while CV/final MCMC budgets are fixed above.
study_grids <- list(
  Thiessen = expand.grid(tessellations = c(200L),
                         k = c(1, 2, 3)),
  bartisan = expand.grid(trees = c(50L, 200L), k = c(1, 2, 3)),
  mbart = expand.grid(trees = c(50L, 100L, 200L), k = c(1, 2, 3)),
  RF = expand.grid(mtry_fraction = c(0.3, 0.6, 1),
                   min_node_size = c(1L, 5L, 10L)),
  SVM = expand.grid(cost = c(0.1, 1, 10), gamma_factor = c(0.25, 1, 4)),
  XGBoost = expand.grid(max_depth = c(2L, 4L, 6L),
                        eta = c(0.03, 0.1), nrounds = c(100L, 300L))
)

check_study_dependencies <- function() {
  for (package in c("thiessen", "bartisan", "BART", "ranger", "e1071",
                    "xgboost", "future", "future.apply", "posterior")) {
    if (!requireNamespace(package, quietly = TRUE)) {
      stop("Install package '", package, "' before running the study.")
    }
  }
  if (!thiessen::core_experimental() ||
      !"categorical_outcome" %in% getNamespaceExports("thiessen")) {
    stop("Install local thiessen with THIESSEN_EXPERIMENTAL=1 and restart R.")
  }
  if (!"prob_draws" %in% eval(formals(getS3method(
    "predict", "thiessen", envir = asNamespace("thiessen")
  ))$type)) {
    stop("Reinstall local thiessen with categorical probability draws and restart R.")
  }
}

simulate_study_data <- function(n, K, p, signal, rho, seed,
                                class_imbalance = 0) {
  if (length(class_imbalance) != 1L || !is.finite(class_imbalance) ||
      class_imbalance < 0) {
    stop("class_imbalance must be a finite nonnegative utility shift.")
  }
  set.seed(seed)
  H <- -stats::contr.helmert(K)
  H <- sweep(H, 2L, sqrt(colSums(H^2)), "/")
  class_offsets <- seq(0, -class_imbalance, length.out = K)
  covariance <- outer(seq_len(K - 1L), seq_len(K - 1L),
                      function(i, j) rho^abs(i - j))
  x <- matrix(stats::rnorm(n * p), n, p,
              dimnames = list(NULL, paste0("X", seq_len(p))))
  mu <- sapply(seq_len(K - 1L), function(q) {
    a <- (q - 1L) %% p + 1L
    b <- q %% p + 1L
    c <- (q + 1L) %% p + 1L
    d <- (q + 2L) %% p + 1L
    signal * (1.2 * sin(x[, a]) + 0.7 * x[, b] * x[, c] -
                0.45 * (x[, d]^2 - 1))
  })
  errors <- matrix(stats::rnorm(n * (K - 1L)), n) %*% chol(covariance)
  utilities <- sweep((mu + errors) %*% t(H), 2L, class_offsets, "+")
  y <- factor(max.col(utilities, ties.method = "first"),
              levels = seq_len(K), labels = paste0("Class_", seq_len(K)))
  list(x = x, y = y, mu = mu, H = H, covariance = covariance,
       class_offsets = class_offsets)
}

# Independent Monte Carlo approximation to the actual data-generating P(Y|X).
oracle_probabilities <- function(mu, H, covariance, simulations, seed,
                                 class_offsets = rep(0, nrow(H))) {
  set.seed(seed)
  K <- nrow(H)
  errors <- matrix(stats::rnorm(simulations * (K - 1L)), simulations) %*%
    chol(covariance) %*% t(H)
  means <- sweep(mu %*% t(H), 2L, class_offsets, "+")
  out <- matrix(0, nrow(mu), K)
  for (i in seq_len(nrow(mu))) {
    utilities <- sweep(errors, 2L, means[i, ], "+")
    out[i, ] <- tabulate(max.col(utilities, ties.method = "first"), nbins = K) /
      simulations
  }
  colnames(out) <- paste0("Class_", seq_len(K))
  out
}

stratified_folds <- function(y, folds, seed) {
  if (any(table(y) < folds)) {
    stop("Each training class must have at least ", folds,
         " observations for stratified CV; increase n_train.")
  }
  set.seed(seed)
  assignment <- integer(length(y))
  for (class in levels(y)) {
    indices <- sample(which(y == class))
    assignment[indices] <- sample(rep(seq_len(folds), length.out = length(indices)))
  }
  assignment
}

validate_probability <- function(probability, n, levels) {
  if (!is.matrix(probability) || !all(dim(probability) == c(n, length(levels))) ||
      !setequal(colnames(probability), levels)) {
    stop("Model returned unexpected probability dimensions or class labels.")
  }
  probability <- probability[, levels, drop = FALSE]
  if (any(!is.finite(probability)) || any(probability < 0) ||
      any(probability > 1) || any(abs(rowSums(probability) - 1) > 1e-6)) {
    stop("Model returned invalid probabilities.")
  }
  probability
}

with_bartisan_workers <- function(chains, threads, expr) {
  previous <- future::plan()
  on.exit(future::plan(previous), add = TRUE)
  future::plan(future::multisession, workers = min(chains, threads))
  force(expr)
}

fit_predict_study <- function(method, x, y, newx, params, config, seed,
                              final = FALSE) {
  set.seed(seed)
  K <- nlevels(y)
  burn <- if (final) config$final_burn else config$cv_burn
  draws <- if (final) config$final_draws else config$cv_draws
  posterior <- NULL
  if (method == "Thiessen") {
    control <- thiessen::thiessen_control(
      outcome = thiessen::categorical_outcome(categories = K),
      mean_params = thiessen::term_params(tessellations = params$tessellations,
                                         k = params$k),
      general_params = thiessen::general_params(burn_in = burn, draws = draws)
    )
    fit <- thiessen::thiessen(x, y, control = control, seed = seed,
                              chains = config$thiessen_chains,
                              threads = config$thiessen_threads)
    if (final) {
      posterior <- predict(fit, newdata = newx, type = "prob_draws")
      probability <- apply(posterior, c(2L, 3L), mean)
    } else {
      probability <- predict(fit, newdata = newx, type = "probs")
    }
  } else if (method == "bartisan") {
    burn <- if (final) config$bartisan_final_burn else config$bartisan_cv_burn
    draws <- if (final) config$bartisan_final_draws else config$bartisan_cv_draws
    fit <- with_bartisan_workers(config$bartisan_chains, config$bartisan_threads,
      bartisan::bartisan(
        Y ~ ., data = data.frame(Y = y, x),
        family = bartisan::multinomial(
          link = "probit", reference = levels(y)[1L],
          replicates = config$bartisan_probability_replicates
        ),
        num_trees = params$trees, k = params$k, num_burn = burn,
        num_draws = draws, chains = config$bartisan_chains, verbose = FALSE
      ))
    if (final) {
      posterior <- predict(fit, newdata = as.data.frame(newx),
                           type = "prob", draws = TRUE)
      probability <- apply(posterior, c(2L, 3L), mean)
    } else {
      probability <- predict(fit, newdata = as.data.frame(newx), type = "prob")
    }
  } else if (method == "mbart") {
    fit <- BART::mbart(x.train = x, y.train = as.integer(y), x.test = newx,
                       ntree = params$trees, k = params$k, nskip = burn,
                       ndpost = draws, keepevery = 1L, mc.cores = 1L, seed = seed)
    probability <- matrix(fit$prob.test.mean, nrow(newx), K, byrow = TRUE,
                          dimnames = list(NULL, levels(y)))
  } else if (method == "RF") {
    fit <- ranger::ranger(
      Y ~ ., data = data.frame(Y = y, x), probability = TRUE,
      num.trees = config$rf_trees,
      mtry = max(1L, min(ncol(x), as.integer(round(params$mtry_fraction * ncol(x))))),
      min.node.size = params$min_node_size, num.threads = config$threads, seed = seed
    )
    probability <- predict(fit, data = as.data.frame(newx),
                           num.threads = config$threads)$predictions
  } else if (method == "SVM") {
    fit <- e1071::svm(x, y, kernel = "radial", probability = TRUE,
                      cost = params$cost, gamma = params$gamma_factor / ncol(x),
                      scale = TRUE)
    probability <- attr(predict(fit, newx, probability = TRUE), "probabilities")
  } else if (method == "XGBoost") {
    training <- xgboost::xgb.DMatrix(x, label = as.integer(y) - 1L)
    fit <- xgboost::xgb.train(
      params = list(objective = "multi:softprob", num_class = K,
                    max_depth = params$max_depth, eta = params$eta,
                    nthread = config$threads, seed = seed),
      data = training, nrounds = params$nrounds, verbose = 0
    )
    raw <- predict(fit, xgboost::xgb.DMatrix(newx))
    if (is.matrix(raw) && all(dim(raw) == c(nrow(newx), K))) {
      probability <- raw
      colnames(probability) <- levels(y)
    } else {
      if (length(raw) != nrow(newx) * K) {
        stop("XGBoost returned an unexpected number of probabilities.")
      }
      probability <- matrix(as.numeric(raw), nrow(newx), K, byrow = TRUE,
                            dimnames = list(NULL, levels(y)))
    }
  } else {
    stop("Unknown method: ", method)
  }
  probability <- validate_probability(probability, nrow(newx), levels(y))
  if (!is.null(posterior)) {
    if (length(dim(posterior)) != 3L ||
        !all(dim(posterior)[2:3] == c(nrow(newx), K)) ||
        !setequal(dimnames(posterior)[[3L]], levels(y)) ||
        any(!is.finite(posterior)) || any(posterior < 0) || any(posterior > 1)) {
      stop(method, " returned invalid posterior probability draws.")
    }
    posterior <- posterior[, , levels(y), drop = FALSE]
  }
  list(probability = probability, posterior = posterior)
}

probability_scores <- function(probability, y) {
  truth <- as.integer(y)
  observed <- cbind(seq_along(truth), truth)
  one_hot <- matrix(0, length(truth), ncol(probability))
  one_hot[observed] <- 1
  recalls <- vapply(seq_len(ncol(probability)), function(class_id) {
    in_class <- truth == class_id
    if (!any(in_class)) {
      stop("Evaluation data is missing class ", levels(y)[class_id], ".")
    }
    mean(max.col(probability, ties.method = "first")[in_class] == class_id)
  }, numeric(1))
  c(accuracy = mean(max.col(probability, ties.method = "first") == truth),
    balanced_accuracy = mean(recalls),
    log_loss = -mean(log(pmax(probability[observed], 1e-15))),
    brier = mean(rowSums((probability - one_hot)^2)))
}

prediction_diagnostics <- function(draws, chains) {
  iterations <- dim(draws)[1L] / chains
  if (chains < 2L || iterations < 10L || iterations != floor(iterations)) {
    return(c(max_rhat = NA_real_, min_bulk_ess = NA_real_, valid = 0))
  }
  diagnostics <- lapply(seq_len(min(20L, dim(draws)[2L])), function(row) {
    sapply(seq_len(dim(draws)[3L]), function(class) {
      values <- matrix(draws[, row, class], nrow = iterations, ncol = chains)
      c(rhat = posterior::rhat(values), ess = posterior::ess_bulk(values))
    })
  })
  diagnostic <- do.call(cbind, diagnostics)
  valid <- is.finite(diagnostic[1L, ]) & is.finite(diagnostic[2L, ])
  if (!any(valid)) {
    warning("No finite probability-draw chain diagnostics could be computed.")
    return(c(max_rhat = NA_real_, min_bulk_ess = NA_real_, valid = 0))
  }
  c(max_rhat = max(diagnostic[1L, valid]),
    min_bulk_ess = min(diagnostic[2L, valid]), valid = sum(valid))
}

tune_method <- function(method, grid, x, y, assignment, config, seed) {
  losses <- matrix(NA_real_, nrow(grid), config$folds)
  for (candidate in seq_len(nrow(grid))) {
    for (fold in seq_len(config$folds)) {
      train <- assignment != fold
      params <- as.list(grid[candidate, , drop = FALSE])
      cat(sprintf("  %s: candidate %d/%d, fold %d/%d\n",
                  method, candidate, nrow(grid), fold, config$folds))
      result <- fit_predict_study(method, x[train, , drop = FALSE], y[train],
                                  x[!train, , drop = FALSE], params, config,
                                  seed + fold, final = FALSE)
      losses[candidate, fold] <- probability_scores(result$probability, y[!train])["log_loss"]
    }
  }
  # Weight folds by validation size rather than averaging unequal fold means.
  grid$cv_log_loss <- as.vector(losses %*% (tabulate(assignment, config$folds) /
                                              length(assignment)))
  grid$selected <- seq_len(nrow(grid)) == which.min(grid$cv_log_loss)
  grid
}

run_study <- function(config = study_config, grids = study_grids) {
  check_study_dependencies()
  if (config$p < 4L || config$folds < 2L || config$repetitions < 1L ||
      any(config$classes < 3L) || abs(config$rho) >= 1 ||
      length(config$class_imbalance) != 1L ||
      !is.finite(config$class_imbalance) || config$class_imbalance < 0 ||
      config$oracle_simulations < 1000L || config$interval_level <= 0 ||
      config$interval_level >= 1) {
    stop("Invalid study settings; use K >= 3, p >= 4, folds >= 2, ",
         "abs(rho) < 1, at least 1000 oracle simulations and 0 < interval_level < 1.")
  }
  if (!identical(names(grids), c("Thiessen", "bartisan", "mbart", "RF", "SVM", "XGBoost")) ||
      any(vapply(grids, nrow, integer(1)) < 1L)) {
    stop("Provide a nonempty tuning grid for each of the six methods.")
  }
  scores <- list()
  uncertainty <- list()
  diagnostics <- list()
  tuning <- list()
  predictions <- list()
  for (K in config$classes) for (rep in seq_len(config$repetitions)) {
    seed <- config$seed + K * 10000L + rep * 100L
    cat(sprintf("\nK = %d, repetition %d/%d\n", K, rep, config$repetitions))
    data <- simulate_study_data(config$n_train + config$n_test, K, config$p,
                                config$signal, config$rho, seed,
                                config$class_imbalance)
    train <- seq_len(config$n_train)
    test <- config$n_train + seq_len(config$n_test)
    x <- data$x[train, , drop = FALSE]
    y <- data$y[train]
    newx <- data$x[test, , drop = FALSE]
    test_y <- data$y[test]
    train_prevalence <- prop.table(table(factor(y, levels = levels(data$y))))
    test_prevalence <- prop.table(table(factor(test_y, levels = levels(data$y))))
    assignment <- stratified_folds(y, config$folds, seed + 1L)
    oracle <- oracle_probabilities(data$mu[test, , drop = FALSE], data$H,
                                   data$covariance, config$oracle_simulations, seed + 2L,
                                   data$class_offsets)
    for (method in names(grids)) {
      cat("Method:", method, "\n")
      cv <- tune_method(method, grids[[method]], x, y, assignment, config, seed + 10L)
      chosen <- cv[cv$selected, names(grids[[method]]), drop = FALSE]
      cv$K <- K
      cv$repetition <- rep
      cv$method <- method
      tuning[[length(tuning) + 1L]] <- cv
      elapsed <- system.time(result <- fit_predict_study(
        method, x, y, newx, as.list(chosen), config, seed + 50L, final = TRUE
      ))[["elapsed"]]
      metric <- probability_scores(result$probability, test_y)
      scores[[length(scores) + 1L]] <- data.frame(
        K = K, repetition = rep, method = method, t(metric),
        class_imbalance = config$class_imbalance,
        train_min_class_prevalence = min(train_prevalence),
        train_max_class_prevalence = max(train_prevalence),
        test_min_class_prevalence = min(test_prevalence),
        test_max_class_prevalence = max(test_prevalence),
        fit_predict_seconds = elapsed
      )
      selected <- max.col(result$probability, ties.method = "first")
      predictions[[length(predictions) + 1L]] <- data.frame(
        K = K, repetition = rep, method = method,
        confidence = result$probability[cbind(seq_along(selected), selected)],
        correct = as.integer(selected == as.integer(test_y))
      )
      if (!is.null(result$posterior)) {
        chains <- if (method == "Thiessen") config$thiessen_chains else config$bartisan_chains
        diagnostic <- prediction_diagnostics(result$posterior, chains)
        diagnostics[[length(diagnostics) + 1L]] <- data.frame(
          K = K, repetition = rep, method = method, t(diagnostic)
        )
        alpha <- (1 - config$interval_level) / 2
        lower <- apply(result$posterior, c(2L, 3L), stats::quantile, probs = alpha)
        upper <- apply(result$posterior, c(2L, 3L), stats::quantile, probs = 1 - alpha)
        uncertainty[[length(uncertainty) + 1L]] <- data.frame(
          K = K, repetition = rep, method = method,
          observation = rep(seq_len(config$n_test), K),
          class = rep(levels(y), each = config$n_test),
          truth = as.vector(oracle), mean = as.vector(result$probability),
          lower = as.vector(lower), upper = as.vector(upper)
        )
      }
    }
  }
  out <- list(config = config, grids = grids, scores = do.call(rbind, scores),
              tuning = tuning, uncertainty = do.call(rbind, uncertainty),
              diagnostics = do.call(rbind, diagnostics),
              predictions = do.call(rbind, predictions))
  dir.create(config$output_dir, recursive = TRUE, showWarnings = FALSE)
  if (!dir.exists(config$output_dir)) stop("Cannot create output directory.")
  saveRDS(out, file.path(config$output_dir, "study_results.rds"))
  utils::write.csv(out$scores, file.path(config$output_dir, "scores.csv"), row.names = FALSE)
  utils::write.csv(out$uncertainty, file.path(config$output_dir, "uncertainty.csv"),
                   row.names = FALSE)
  utils::write.csv(out$diagnostics, file.path(config$output_dir, "diagnostics.csv"),
                   row.names = FALSE)
  plot_study(out)
  out
}

plot_study <- function(results) {
  scores <- results$scores
  methods <- unique(scores$method)
  display_methods <- ifelse(methods == "Thiessen", "AddiVortes", methods)
  colours <- setNames(c("#0072B2", "#D55E00", "#009E73", "#CC79A7",
                        "#E69F00", "#555555"), methods)
  classes <- sort(unique(scores$K))
  grDevices::pdf(file.path(results$config$output_dir, "study_plots.pdf"),
                 width = 6, height = 5)
  on.exit(grDevices::dev.off(), add = TRUE)
  old <- graphics::par(no.readonly = TRUE)
  on.exit(graphics::par(old), add = TRUE, after = FALSE)
  graphics::par(mfrow = c(2, 3), mar = c(4, 4, 3, 1))
  for (metric in c("accuracy", "balanced_accuracy", "log_loss", "brier",
                   "fit_predict_seconds")) {
    means <- vapply(methods, function(method) {
      vapply(classes, function(K) mean(scores[scores$method == method & scores$K == K,
                                             metric]), numeric(1))
    }, numeric(length(classes)))
    means <- matrix(means, nrow = length(classes), ncol = length(methods))
    margins <- vapply(methods, function(method) {
      vapply(classes, function(K) {
        values <- scores[scores$method == method & scores$K == K, metric]
        if (length(values) < 2L) return(NA_real_)
        stats::qt(0.975, df = length(values) - 1L) *
          stats::sd(values) / sqrt(length(values))
      }, numeric(1))
    }, numeric(length(classes)))
    margins <- matrix(margins, nrow = length(classes), ncol = length(methods))
    graphics::matplot(classes, means, type = "b", pch = 16, lty = 1,
                      col = colours[methods], xlab = "Number of classes (K)",
                      ylim = range(c(means, means - margins, means + margins),
                                   na.rm = TRUE),
                      ylab = metric, main = paste("Mean", metric), xaxt = "n")
    for (j in seq_along(methods)) {
      keep <- is.finite(margins[, j])
      graphics::segments(classes[keep], means[keep, j] - margins[keep, j],
                         classes[keep], means[keep, j] + margins[keep, j],
                         col = colours[methods[j]])
    }
    graphics::axis(1, at = classes)
    graphics::legend("topright", legend = display_methods, col = colours[methods],
                     lty = 1, pch = 16, cex = 0.65)
  }
  graphics::par(mfrow = c(1, 2))
  for (method in c("Thiessen", "bartisan")) {
    values <- results$uncertainty[results$uncertainty$method == method, ]
    coverage <- vapply(classes, function(K) {
      v <- values[values$K == K, ]
      mean(v$lower <= v$truth & v$truth <= v$upper)
    }, numeric(1))
    widths <- vapply(classes, function(K) {
      v <- values[values$K == K, ]
      mean(v$upper - v$lower)
    }, numeric(1))
    if (method == "Thiessen") {
      all_coverage <- coverage
      all_widths <- widths
    } else {
      all_coverage <- cbind(all_coverage, coverage)
      all_widths <- cbind(all_widths, widths)
    }
  }
  graphics::matplot(classes, all_coverage, type = "b", pch = 16, lty = 1,
                    col = colours[c("Thiessen", "bartisan")], ylim = c(0, 1),
                    xlab = "K", ylab = "Proportion of true probabilities covered",
                    main = "Probability interval coverage", xaxt = "n")
  graphics::axis(1, at = classes)
  graphics::abline(h = results$config$interval_level, lty = 2)
  graphics::legend("bottomleft", c("AddiVortes", "bartisan"), pch = 16, lty = 1,
                   col = colours[c("Thiessen", "bartisan")])
  graphics::matplot(classes, all_widths, type = "b", pch = 16, lty = 1,
                    col = colours[c("Thiessen", "bartisan")], ylim = c(0, 1),
                    xlab = "K", ylab = "Mean interval width",
                    main = "Probability interval width", xaxt = "n")
  graphics::axis(1, at = classes)
  graphics::par(mfrow = c(1, 1))
  graphics::plot(c(0, 1), c(0, 1), type = "n", xlab = "Predicted confidence",
                 ylab = "Observed accuracy", main = "Top-class calibration (all K)")
  graphics::abline(0, 1, lty = 2)
  for (method in methods) {
    p <- results$predictions[results$predictions$method == method, ]
    bins <- cut(p$confidence, breaks = seq(0, 1, 0.1), include.lowest = TRUE)
    groups <- split(seq_len(nrow(p)), bins, drop = TRUE)
    graphics::lines(vapply(groups, function(i) mean(p$confidence[i]), numeric(1)),
                    vapply(groups, function(i) mean(p$correct[i]), numeric(1)),
                    col = colours[method], type = "b", pch = 16)
  }
  graphics::legend("topleft", display_methods, col = colours[methods], lty = 1,
                   pch = 16)
  first_K <- classes[1L]
  graphics::par(mfrow = c(2, 1), mar = c(3, 4, 3, 1))
  for (method in c("Thiessen", "bartisan")) {
    v <- results$uncertainty[
      results$uncertainty$K == first_K & results$uncertainty$repetition == 1L &
        results$uncertainty$method == method &
        results$uncertainty$class == "Class_1", ]
    v <- v[order(v$truth), ]
    v <- v[unique(round(seq(1, nrow(v), length.out = min(25L, nrow(v))))), ]
    graphics::plot(seq_len(nrow(v)), v$mean, ylim = c(0, 1), pch = 16,
                   col = colours[method], xlab = "Held-out observation",
                   ylab = "P(Class_1)",
                   main = paste(if (method == "Thiessen") "AddiVortes" else method,
                                "intervals; K =", first_K))
    graphics::segments(seq_len(nrow(v)), v$lower, seq_len(nrow(v)), v$upper,
                       col = colours[method])
    graphics::points(seq_len(nrow(v)), v$truth, pch = 4)
    graphics::legend("topleft", c("Posterior mean and interval", "Simulated truth"),
                     col = c(colours[method], "black"), pch = c(16, 4), cex = 0.8)
  }
}

if (sys.nframe() == 0L) {
  study_results <- run_study()
  print(aggregate(cbind(accuracy, balanced_accuracy, log_loss, brier,
                        fit_predict_seconds) ~ K + method,
                  study_results$scores, mean))
  plot_study(study_results)
}
