# Compare AddiVortes, BART and BARTisan at latent Gaussian correlation rho = 0.5.
# Run from the repository root with:
# Rscript Classification_testing/Non_linear_interaction_latent_gaussian.R

source(file.path("Classification_testing", "simulation_plot_helpers.R"))
source(file.path("Classification_testing", "class_imbalance_plot_helpers.R"))

latent_gaussian_config <- list(
  repetitions = 20L,
  correlations = 0.5,
  workers = 4L,
  n_train = 800L,
  n_test = 200L,
  predictors = 10L,
  seed = 20261202L,
  tessellations = 50L,
  burn_in = 1000L,
  draws = 500L,
  bart_trees = 50L,
  bart_burn_in = 1000L,
  bart_draws = 500L,
  bartisan_trees = 50L,
  bartisan_burn_in = 100L,
  bartisan_draws = 100L,
  bartisan_probability_replicates = 100L
)

interaction_signal <- function(x1, x2) {
  cbind(
    3 * sin(pi * x1 * x2),
    3 * (x1 - 0.5) * (x2 - 0.5),
    2 * cos(pi * (x1 + x2))
  )
}

interaction_signal_center <- c(
  3 * stats::integrate(
    function(x) ifelse(x == 0, 0, (1 - cos(pi * x)) / (pi * x)),
    lower = 0, upper = 1
  )$value,
  0,
  -8 / pi^2
)

latent_contrast_matrix <- -stats::contr.helmert(3L)
latent_contrast_matrix <- sweep(
  latent_contrast_matrix, 2L,
  sqrt(colSums(latent_contrast_matrix^2)), "/"
)

latent_error_covariance <- function(rho) {
  if (length(rho) != 1L || !is.numeric(rho) || !is.finite(rho) ||
      abs(rho) >= 1) {
    stop("rho must be a finite correlation strictly between -1 and 1.")
  }
  matrix(c(1, rho, rho, 1), nrow = 2L)
}

latent_probabilities_from_signal <- function(utility_mean, rho,
                                             quadrature_points = 256L) {
  if (!is.matrix(utility_mean) || !is.numeric(utility_mean) ||
      ncol(utility_mean) != 3L || any(!is.finite(utility_mean)) ||
      length(quadrature_points) != 1L || !is.numeric(quadrature_points) ||
      !is.finite(quadrature_points) || quadrature_points < 2L ||
      quadrature_points != floor(quadrature_points)) {
    stop("utility_mean must be a finite three-column matrix and quadrature_points must be an integer of at least 2.")
  }
  covariance <- latent_error_covariance(rho)
  rho <- covariance[1L, 2L]
  conditional_sd <- sqrt(covariance[2L, 2L] - rho^2)
  nodes <- stats::qnorm((seq_len(quadrature_points) - 0.5) / quadrature_points)
  eta1 <- matrix(rep(nodes, each = nrow(utility_mean)), nrow = nrow(utility_mean))
  probability <- matrix(0, nrow = nrow(utility_mean), ncol = 3L)

  for (k in seq_len(3L)) {
    lower <- matrix(-Inf, nrow = nrow(utility_mean), ncol = length(nodes))
    upper <- matrix(Inf, nrow = nrow(utility_mean), ncol = length(nodes))
    allowed <- matrix(TRUE, nrow = nrow(utility_mean), ncol = length(nodes))
    for (j in setdiff(seq_len(3L), k)) {
      delta_mean <- utility_mean[, k] - utility_mean[, j]
      delta_h1 <- latent_contrast_matrix[k, 1L] -
        latent_contrast_matrix[j, 1L]
      delta_h2 <- latent_contrast_matrix[k, 2L] -
        latent_contrast_matrix[j, 2L]
      if (abs(delta_h2) < 1e-12) {
        allowed <- allowed & (delta_mean + delta_h1 * eta1 >= 0)
      } else {
        threshold <- -(delta_mean + delta_h1 * eta1) / delta_h2
        if (delta_h2 > 0) {
          lower <- pmax(lower, threshold)
        } else {
          upper <- pmin(upper, threshold)
        }
      }
    }
    conditional_probability <- stats::pnorm(
      (upper - rho * eta1) / conditional_sd
    ) - stats::pnorm((lower - rho * eta1) / conditional_sd)
    probability[, k] <- rowMeans(pmax(conditional_probability, 0) * allowed)
  }
  totals <- rowSums(probability)
  if (any(!is.finite(totals)) || any(totals <= 0)) {
    stop("Could not calculate latent Gaussian class probabilities.")
  }
  probability <- probability / totals
  colnames(probability) <- paste0("Class_", 1:3)
  probability
}

interaction_probabilities <- function(x, alpha, rho,
                                      quadrature_points = 256L) {
  if (!is.matrix(x) || !is.numeric(x) || ncol(x) < 2L ||
      any(!is.finite(x[, 1:2, drop = FALSE])) ||
      !is.numeric(alpha) || length(alpha) != 3L || any(!is.finite(alpha))) {
    stop("Valid predictors and three finite class intercepts are required.")
  }
  utility_mean <- sweep(
    interaction_signal(x[, 1L], x[, 2L]), 2L, interaction_signal_center, "-"
  )
  utility_mean <- sweep(utility_mean, 2L, alpha, "+")
  latent_probabilities_from_signal(
    utility_mean, rho, quadrature_points
  )
}

latent_intercept_cache <- new.env(parent = emptyenv())

calibrate_latent_intercepts <- function(rho, target_proportions = rep(1 / 3, 3L)) {
  latent_error_covariance(rho)
  if (!is.numeric(target_proportions) || length(target_proportions) != 3L ||
      any(!is.finite(target_proportions)) || any(target_proportions <= 0) ||
      abs(sum(target_proportions) - 1) > 1e-8) {
    stop("target_proportions must contain three positive values summing to one.")
  }
  cache_key <- paste(
    format(rho, digits = 17L, scientific = FALSE),
    paste(format(target_proportions, digits = 17L, scientific = FALSE),
          collapse = ","),
    sep = ":"
  )
  if (exists(cache_key, envir = latent_intercept_cache, inherits = FALSE)) {
    return(get(cache_key, envir = latent_intercept_cache, inherits = FALSE))
  }
  grid <- (seq_len(40L) - 0.5) / 40
  points <- expand.grid(x1 = grid, x2 = grid)
  reference <- sweep(
    interaction_signal(points$x1, points$x2), 2L,
    interaction_signal_center, "-"
  )
  alpha <- c(0, 0, 0)
  marginal_probabilities <- function(values) {
    colMeans(latent_probabilities_from_signal(
      sweep(reference, 2L, values, "+"), rho, 256L
    ))
  }
  for (iteration in seq_len(100L)) {
    marginal <- marginal_probabilities(alpha)
    if (max(abs(marginal - target_proportions)) < 1e-5) {
      assign(cache_key, alpha, envir = latent_intercept_cache)
      return(alpha)
    }
    residual <- marginal[1:2] - target_proportions[1:2]
    step_size <- 1e-2
    jacobian <- vapply(seq_len(2L), function(j) {
      shifted <- alpha
      shifted[j] <- shifted[j] + step_size
      (marginal_probabilities(shifted)[1:2] - marginal[1:2]) / step_size
    }, numeric(2L))
    direction <- solve(jacobian, residual)
    old_error <- sum((marginal - target_proportions)^2)
    step <- 1
    accepted <- FALSE
    for (backtrack in seq_len(20L)) {
      candidate <- alpha
      candidate[1:2] <- alpha[1:2] - step * direction
      candidate_marginal <- marginal_probabilities(candidate)
      if (sum((candidate_marginal - target_proportions)^2) < old_error) {
        alpha <- candidate
        accepted <- TRUE
        break
      }
      step <- step / 2
    }
    if (!accepted) {
      stop("Could not calibrate the requested latent Gaussian class proportions.")
    }
  }
  stop("Could not calibrate the requested latent Gaussian class proportions.")
}

simulate_latent_gaussian <- function(n, predictors, rho,
                                    alpha = NULL,
                                    target_proportions = rep(1 / 3, 3L)) {
  if (length(n) != 1L || !is.numeric(n) || !is.finite(n) ||
      n < 1L || n != floor(n) ||
      length(predictors) != 1L || !is.numeric(predictors) ||
      !is.finite(predictors) || predictors < 2L ||
      predictors != floor(predictors)) {
    stop("n must be a positive integer and predictors must be an integer of at least 2.")
  }
  covariance <- latent_error_covariance(rho)
  if (!is.null(alpha) &&
      (!is.numeric(alpha) || length(alpha) != 3L || any(!is.finite(alpha)))) {
    stop("alpha must be NULL or a vector of three finite numbers.")
  }
  if (is.null(alpha)) {
    alpha <- calibrate_latent_intercepts(rho, target_proportions)
  }

  x <- matrix(stats::runif(n * predictors), nrow = n, ncol = predictors,
              dimnames = list(NULL, paste0("X", seq_len(predictors))))
  probability <- interaction_probabilities(x, alpha, rho)
  eta <- matrix(stats::rnorm(n * 2L), nrow = n, ncol = 2L) %*%
    chol(covariance)
  error <- eta %*% t(latent_contrast_matrix)
  centered_signal <- sweep(
    interaction_signal(x[, 1L], x[, 2L]), 2L,
    interaction_signal_center, "-"
  )
  utilities <- sweep(centered_signal, 2L, alpha, "+") + error
  y <- factor(max.col(utilities, ties.method = "first"),
              levels = 1:3, labels = colnames(probability))
  list(X = x, Y = y, probabilities = probability, alpha = alpha,
       rho = rho, covariance = covariance)
}

multiclass_scores <- function(probability, truth, true_probability) {
  probability <- probability[, levels(truth), drop = FALSE]
  predicted <- max.col(probability, ties.method = "first")
  confusion <- table(
    factor(as.integer(truth), levels = seq_len(nlevels(truth))),
    factor(predicted, levels = seq_len(nlevels(truth)))
  )
  true_positive <- diag(confusion)
  f1_denominator <- rowSums(confusion) + colSums(confusion)
  observed <- cbind(seq_along(truth), as.integer(truth))
  one_hot <- matrix(0, nrow = length(truth), ncol = nlevels(truth))
  one_hot[observed] <- 1
  c(
    accuracy = mean(predicted == as.integer(truth)),
    macro_f1 = mean(ifelse(f1_denominator == 0, 0,
                           2 * true_positive / f1_denominator)),
    log_loss = -mean(log(pmax(probability[observed], 1e-15))),
    brier = mean(rowSums((probability - one_hot)^2)),
    mspe = mean((probability - true_probability)^2),
    stats::setNames(
      colMeans((probability - true_probability)^2),
      paste0("mspe_class_", seq_len(ncol(probability)))
    )
  )
}

fit_predict_latent_gaussian <- function(training, test, config, seed,
                                        include_bartisan = TRUE) {
  control <- thiessen::thiessen_control(
    outcome = thiessen::categorical_outcome(categories = 3L),
    mean_params = thiessen::term_params(
      tessellations = config$tessellations, k = 3,
      structure = thiessen::structure_params(omega = 1.5)
    ),
    general_params = thiessen::general_params(
      burn_in = config$burn_in, draws = config$draws
    )
  )

  set.seed(seed)
  addi_time <- system.time({
    addi_fit <- thiessen::thiessen(
      training$X, training$Y, chains = 1L, threads = 1L,
      seed = seed, control = control
    )
    addi_probability <- predict(addi_fit, newdata = test$X, type = "probs")
  })[["elapsed"]]
  addi_probability <- addi_probability[, levels(test$Y), drop = FALSE]

  set.seed(seed)
  bart_time <- system.time({
    bart_fit <- BART::mbart(
      x.train = training$X, y.train = as.integer(training$Y),
      x.test = test$X, ntree = config$bart_trees,
      nskip = config$bart_burn_in, ndpost = config$bart_draws,
      keepevery = 1L, mc.cores = 1L, seed = seed
    )
  })[["elapsed"]]
  if (length(bart_fit$prob.test.mean) != nrow(test$X) * nlevels(test$Y)) {
    stop("BART returned an unexpected number of class probabilities.")
  }
  bart_probability <- matrix(
    bart_fit$prob.test.mean, nrow = nrow(test$X), byrow = TRUE,
    dimnames = list(NULL, levels(training$Y))
  )
  fits <- list(
    AddiVortes = list(probability = addi_probability, seconds = addi_time),
    BART = list(probability = bart_probability, seconds = bart_time)
  )
  if (include_bartisan) {
    bartisan_time <- system.time({
      bartisan_fit <- bartisan::bartisan(
        Y ~ ., data = data.frame(Y = training$Y, training$X),
        family = bartisan::multinomial(
          link = "probit", reference = levels(training$Y)[1L],
          replicates = config$bartisan_probability_replicates
        ),
        num_trees = config$bartisan_trees,
        num_burn = config$bartisan_burn_in,
        num_draws = config$bartisan_draws,
        chains = 1L, verbose = FALSE
      )
      bartisan_probability <- predict(
        bartisan_fit, newdata = as.data.frame(test$X), type = "prob"
      )
    })[["elapsed"]]
    if (!is.matrix(bartisan_probability) ||
        !all(dim(bartisan_probability) ==
             c(nrow(test$X), nlevels(training$Y))) ||
        is.null(colnames(bartisan_probability)) ||
        !setequal(colnames(bartisan_probability), levels(training$Y))) {
      stop("BARTisan returned an unexpected number of class probabilities.")
    }
    bartisan_probability <- bartisan_probability[
      , levels(training$Y), drop = FALSE
    ]
    fits$BARTisan <- list(
      probability = bartisan_probability, seconds = bartisan_time
    )
  }
  fits
}

run_latent_gaussian_replicate <- function(job, config) {
  replicate <- job$replicate
  rho <- job$rho
  data_seed <- as.integer(config$seed + replicate * 10L)
  fit_seed <- data_seed + 2L
  alpha <- job$alpha
  set.seed(data_seed)
  training <- simulate_latent_gaussian(
    config$n_train, config$predictors, rho, alpha = alpha
  )
  set.seed(data_seed + 1L)
  test <- simulate_latent_gaussian(
    config$n_test, config$predictors, rho, alpha = training$alpha
  )
  fits <- fit_predict_latent_gaussian(
    training, test, config, fit_seed,
    include_bartisan = !identical(config$include_bartisan, FALSE)
  )

  score_rows <- prediction_rows <- vector("list", length(fits))
  for (i in seq_along(fits)) {
    model <- names(fits)[i]
    probability <- fits[[model]]$probability[, levels(test$Y), drop = FALSE]
    if (any(!is.finite(probability)) || any(probability < 0 | probability > 1) ||
        any(abs(rowSums(probability) - 1) > 1e-6)) {
      stop(model, " returned invalid class probabilities.")
    }
    metrics <- multiclass_scores(probability, test$Y, test$probabilities)
    score_rows[[i]] <- data.frame(
      rho = rho, replicate = replicate, model = model,
      class_imbalance = if (is.null(job$class_imbalance)) {
        "Balanced"
      } else {
        job$class_imbalance
      }, t(metrics),
      seconds = fits[[model]]$seconds, check.names = FALSE
    )
    confidence <- apply(probability, 1L, max)
    predicted <- max.col(probability, ties.method = "first")
    prediction_rows[[i]] <- data.frame(
      rho = rho, model = model,
      truth_probability = as.vector(test$probabilities),
      predicted_probability = as.vector(probability),
      confidence = rep(confidence, each = ncol(probability)),
      correct = rep(predicted == as.integer(test$Y),
                    each = ncol(probability))
    )
  }
  if (isTRUE(job$include_prevalence_baseline)) {
    classes <- levels(training$Y)
    prevalence <- prop.table(table(factor(training$Y, levels = classes)))
    baseline_probability <- matrix(
      rep(as.numeric(prevalence), each = nrow(test$X)),
      nrow = nrow(test$X),
      dimnames = list(NULL, classes)
    )
    baseline_metrics <- multiclass_scores(
      baseline_probability, test$Y, test$probabilities
    )
    score_rows[[length(score_rows) + 1L]] <- data.frame(
      rho = rho, replicate = replicate, model = "Prevalence",
      class_imbalance = job$class_imbalance, t(baseline_metrics),
      seconds = NA_real_, check.names = FALSE
    )
  }
  list(
    scores = do.call(rbind, score_rows),
    predictions = do.call(rbind, prediction_rows)
  )
}

run_latent_gaussian_jobs <- function(jobs, config) {
  workers <- min(config$workers, length(jobs))
  if (workers == 1L) {
    return(lapply(jobs, run_latent_gaussian_replicate, config = config))
  }
  cluster <- parallel::makeCluster(workers, type = "PSOCK")
  on.exit(parallel::stopCluster(cluster), add = TRUE)
  parallel::clusterExport(
    cluster,
    c(
      "interaction_signal", "interaction_signal_center",
      "latent_contrast_matrix", "latent_error_covariance",
      "latent_probabilities_from_signal", "interaction_probabilities",
      "latent_intercept_cache", "calibrate_latent_intercepts",
      "simulate_latent_gaussian", "multiclass_scores",
      "fit_predict_latent_gaussian", "run_latent_gaussian_replicate"
    ),
    envir = environment()
  )
  parallel::parLapplyLB(
    cluster, jobs, run_latent_gaussian_replicate, config = config
  )
}

run_latent_gaussian_imbalance_study <- function(config) {
  jobs <- expand.grid(
    replicate = seq_len(config$repetitions),
    rho = config$correlations,
    setting = seq_along(class_imbalance_settings),
    KEEP.OUT.ATTRS = FALSE
  )
  imbalance_jobs <- lapply(seq_len(nrow(jobs)), function(i) {
    setting <- names(class_imbalance_settings)[jobs$setting[i]]
    target <- class_imbalance_settings[[setting]]
    rho <- jobs$rho[i]
    list(
      replicate = jobs$replicate[i], rho = rho,
      class_imbalance = setting,
      include_prevalence_baseline = TRUE,
      alpha = calibrate_latent_intercepts(rho, target)
    )
  })
  imbalance_config <- config
  imbalance_config$include_bartisan <- FALSE
  run_results <- run_latent_gaussian_jobs(imbalance_jobs, imbalance_config)
  scores <- do.call(rbind, lapply(run_results, `[[`, "scores"))
  scores <- scores[
    scores$model %in% c("AddiVortes", "BART", "Prevalence"), , drop = FALSE
  ]
  save_simulation_plot(
    "Latent_Gaussian_class_imbalance_accuracy",
    plot_class_imbalance_scores(scores, "accuracy")
  )
  save_simulation_plot(
    "Latent_Gaussian_class_imbalance_mspe",
    plot_class_imbalance_scores(scores, "mspe")
  )
  save_simulation_plot(
    "Latent_Gaussian_class_imbalance_mspe_by_class",
    plot_class_imbalance_mspe_by_class(scores)
  )
  invisible(scores)
}

run_latent_gaussian_study <- function(config = latent_gaussian_config) {
  required_packages <- c("thiessen", "BART", "bartisan")
  for (package in required_packages) {
    if (!requireNamespace(package, quietly = TRUE)) {
      stop("Install package '", package, "' before running the study.")
    }
  }
  for (name in c("repetitions", "workers", "n_train", "n_test", "predictors",
                 "tessellations", "burn_in", "draws", "bart_trees",
                 "bart_burn_in", "bart_draws", "bartisan_trees",
                 "bartisan_burn_in", "bartisan_draws",
                 "bartisan_probability_replicates")) {
    value <- config[[name]]
    minimum <- if (name %in% c("burn_in", "bart_burn_in")) 0 else 1
    if (length(value) != 1L || !is.numeric(value) || !is.finite(value) ||
        value < minimum || value != floor(value)) {
      stop("config$", name, " must be a valid whole number.")
    }
  }
  if (config$predictors < 2L) stop("config$predictors must be at least 2.")
  if (!is.numeric(config$correlations) || length(config$correlations) < 1L ||
      any(!is.finite(config$correlations)) ||
      any(abs(config$correlations) >= 1) || anyDuplicated(config$correlations)) {
    stop("config$correlations must contain unique values strictly between -1 and 1.")
  }
  if (length(config$seed) != 1L || !is.numeric(config$seed) ||
      !is.finite(config$seed) || config$seed != floor(config$seed)) {
    stop("config$seed must be a finite integer.")
  }

  jobs <- expand.grid(
    replicate = seq_len(config$repetitions),
    rho = config$correlations,
    KEEP.OUT.ATTRS = FALSE
  )
  jobs <- lapply(seq_len(nrow(jobs)), function(i) {
    list(
      replicate = jobs$replicate[i], rho = jobs$rho[i],
      class_imbalance = "Balanced", alpha = NULL
    )
  })
  run_results <- run_latent_gaussian_jobs(jobs, config)
  results <- list(
    scores = do.call(rbind, lapply(run_results, `[[`, "scores")),
    predictions = do.call(rbind, lapply(run_results, `[[`, "predictions")),
    config = config
  )
  save_simulation_plot(
    "Latent_Gaussian_accuracy_macro_f1",
    plot_latent_gaussian_accuracy_scores(results$scores)
  )
  save_simulation_plot(
    "Latent_Gaussian_log_loss_brier_mspe",
    plot_latent_gaussian_probability_scores(results$scores)
  )
  save_simulation_plot(
    "Latent_Gaussian_probability_comparison",
    plot_latent_gaussian_probabilities(results$predictions)
  )
  save_simulation_plot(
    "Latent_Gaussian_calibration",
    plot_latent_gaussian_calibration(results$predictions)
  )
  cat("\nMean predictive metrics by correlation and model:\n")
  print(aggregate(cbind(accuracy, macro_f1, log_loss, brier, mspe, seconds) ~
                    rho + model, results$scores, mean), row.names = FALSE)
  imbalance_scores <- run_latent_gaussian_imbalance_study(config)
  cat("\nMean scores by class-imbalance setting and model:\n")
  print(aggregate(cbind(accuracy, macro_f1, log_loss, brier, mspe) ~
                    class_imbalance + model,
                  imbalance_scores, mean), row.names = FALSE)
  invisible(results)
}

plot_latent_gaussian_metric_group <- function(scores, metrics) {
  models <- c("AddiVortes", "BART", "BARTisan")
  colours <- c("darkorange", "darkorchid", "forestgreen")
  old_par <- graphics::par(no.readonly = TRUE)
  on.exit(graphics::par(old_par), add = TRUE)
  layout <- c(1L, length(metrics))
  graphics::par(mfrow = layout, mar = c(5, 4, 3, 1))
  for (metric in names(metrics)) {
    values <- lapply(models, function(model) {
      scores[[metric]][scores$model == model]
    })
    graphics::boxplot(
      values, names = models, col = colours,
      ylim = if (metric %in% c("accuracy", "macro_f1")) c(0, 1) else NULL,
      ylab = metrics[[metric]], xlab = "Algorithm", cex.axis = 0.8
    )
  }
}

plot_latent_gaussian_accuracy_scores <- function(scores) {
  plot_latent_gaussian_metric_group(
    scores, c(accuracy = "Accuracy", macro_f1 = "Macro-F1")
  )
}

plot_latent_gaussian_probability_scores <- function(scores) {
  plot_latent_gaussian_metric_group(
    scores,
    c(log_loss = "Log loss", brier = "Brier score", mspe = "MSPE")
  )
}

plot_latent_gaussian_probabilities <- function(predictions) {
  correlations <- sort(unique(predictions$rho))
  models <- c("AddiVortes", "BART", "BARTisan")
  colours <- c(AddiVortes = "darkorange", BART = "darkorchid",
               BARTisan = "forestgreen")
  old_par <- graphics::par(no.readonly = TRUE)
  on.exit(graphics::par(old_par), add = TRUE)
  graphics::par(mfrow = c(length(correlations), length(models)),
                mar = c(4, 4, 2, 1))
  for (rho in correlations) {
    for (model in models) {
      rows <- predictions[
        predictions$rho == rho &
          predictions$model == model, ]
      graphics::plot(
        rows$truth_probability, rows$predicted_probability,
        pch = 16, cex = 0.45,
        col = grDevices::adjustcolor(colours[model], alpha.f = 0.2),
        xlim = c(0, 1), ylim = c(0, 1), xaxs = "i", yaxs = "i",
        xlab = "True class probability", ylab = "Predicted class probability"
      )
      graphics::abline(0, 1, lty = 2, col = "grey40")
    }
  }
}

plot_latent_gaussian_calibration <- function(predictions, bins = 10L) {
  correlations <- sort(unique(predictions$rho))
  models <- c("AddiVortes", "BART", "BARTisan")
  colours <- c(AddiVortes = "darkorange", BART = "darkorchid",
               BARTisan = "forestgreen")
  old_par <- graphics::par(no.readonly = TRUE)
  on.exit(graphics::par(old_par), add = TRUE)
  graphics::par(mfrow = c(1, length(correlations)), mar = c(4, 4, 3, 1))
  for (rho in correlations) {
    graphics::plot(c(0, 1), c(0, 1), type = "n", xlim = c(0, 1),
                   ylim = c(0, 1), xlab = "Mean predicted confidence",
                   ylab = "Observed accuracy")
    graphics::abline(0, 1, lty = 2, col = "grey50")
    for (model in models) {
      rows <- predictions[
        predictions$rho == rho &
          predictions$model == model, ]
      bin <- pmin(floor(rows$confidence * bins) + 1L, bins)
      nonempty_bins <- sort(unique(bin))
      groups <- lapply(nonempty_bins, function(value) which(bin == value))
      graphics::lines(
        vapply(groups, function(i) mean(rows$confidence[i]), numeric(1)),
        vapply(groups, function(i) mean(rows$correct[i]), numeric(1)),
        type = "b", pch = 19, col = colours[model]
      )
    }
    graphics::legend("topleft", legend = models, col = colours[models],
                     lty = 1, pch = 19, bty = "n")
  }
}

if (sys.nframe() == 0L) {
  latent_gaussian_results <- run_latent_gaussian_study()
}
