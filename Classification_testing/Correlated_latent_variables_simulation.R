pkgs <- c("remotes", "glmnet", "BART", "parallel", "pbapply","progressr")
for (p in pkgs) if (!requireNamespace(p, quietly = TRUE)) install.packages(p)


library(BART)
library(glmnet)
library(thiessen)
source(file.path("Classification_testing", "simulation_plot_helpers.R"))
source(file.path("Classification_testing", "class_imbalance_plot_helpers.R"))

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

# Match the normalized Helmert contrast basis used by the other simulation code.
latent_contrast_matrix <- -stats::contr.helmert(3L)
latent_contrast_matrix <- sweep(
  latent_contrast_matrix, 2L, sqrt(colSums(latent_contrast_matrix^2)), "/"
)

latent_error_covariance <- function(error_structure) {
  error_structure <- match.arg(error_structure, c("independent", "correlated"))
  if (error_structure == "independent") {
    # I2 in contrast space gives the same argmax as three independent errors.
    diag(2L)
  } else {
    matrix(c(1, 0.5, 0.5, 1), nrow = 2L)
  }
}

latent_probabilities_from_signal <- function(utility_mean, error_structure,
                                             quadrature_points = 256L) {
  if (!is.matrix(utility_mean) || !is.numeric(utility_mean) ||
      ncol(utility_mean) != 3L || any(!is.finite(utility_mean)) ||
      length(quadrature_points) != 1L || !is.numeric(quadrature_points) ||
      !is.finite(quadrature_points) || quadrature_points < 2L ||
      quadrature_points != floor(quadrature_points)) {
    stop("utility_mean must be a finite three-column matrix and quadrature_points must be an integer of at least 2.")
  }
  error_structure <- match.arg(error_structure, c("independent", "correlated"))
  covariance <- latent_error_covariance(error_structure)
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
      delta_h1 <- latent_contrast_matrix[k, 1L] - latent_contrast_matrix[j, 1L]
      delta_h2 <- latent_contrast_matrix[k, 2L] - latent_contrast_matrix[j, 2L]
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
  row_totals <- rowSums(probability)
  if (any(!is.finite(row_totals)) || any(row_totals <= 0)) {
    stop("Could not calculate latent Gaussian class probabilities.")
  }
  probability <- probability / row_totals
  colnames(probability) <- paste0("Class_", 1:3)
  probability
}

interaction_probabilities <- function(x, alpha, error_structure = "independent",
                                      quadrature_points = 256L) {
  if (!is.matrix(x) || !is.numeric(x) || ncol(x) < 2L ||
      any(!is.finite(x[, 1:2, drop = FALSE])) ||
      !is.numeric(alpha) || length(alpha) != 3L || any(!is.finite(alpha))) {
    stop("Valid predictors and three finite class intercepts are required.")
  }
  error_structure <- match.arg(error_structure, c("independent", "correlated"))
  utility_mean <- sweep(
    interaction_signal(x[, 1L], x[, 2L]), 2L, interaction_signal_center, "-"
  )
  utility_mean <- sweep(utility_mean, 2L, alpha, "+")
  latent_probabilities_from_signal(
    utility_mean, error_structure, quadrature_points
  )
}

interaction_calibration_cache <- new.env(parent = emptyenv())

calibrate_interaction_intercepts <- function(
    error_structure, target_proportions = rep(1 / 3, 3L)) {
  error_structure <- match.arg(error_structure, c("independent", "correlated"))
  if (!is.numeric(target_proportions) || length(target_proportions) != 3L ||
      any(!is.finite(target_proportions)) || any(target_proportions <= 0) ||
      abs(sum(target_proportions) - 1) > 1e-8) {
    stop("target_proportions must contain three positive values summing to one.")
  }
  cache_key <- paste(
    error_structure,
    paste(format(target_proportions, digits = 17L, scientific = FALSE),
          collapse = ","),
    sep = ":"
  )
  if (exists(cache_key, envir = interaction_calibration_cache,
             inherits = FALSE)) {
    return(get(cache_key, envir = interaction_calibration_cache,
               inherits = FALSE))
  }
  grid <- (seq_len(40L) - 0.5) / 40
  points <- expand.grid(x1 = grid, x2 = grid)
  reference <- sweep(
    interaction_signal(points$x1, points$x2),
    2L, interaction_signal_center, "-"
  )
  alpha <- c(0, 0, 0)
  marginal_probabilities <- function(values) {
    colMeans(latent_probabilities_from_signal(
      sweep(reference, 2L, values, "+"), error_structure, 256L
    ))
  }
  for (iteration in seq_len(100L)) {
    marginal <- marginal_probabilities(alpha)
    if (max(abs(marginal - target_proportions)) < 1e-5) {
      assign(cache_key, alpha, envir = interaction_calibration_cache)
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

sim_interaction <- function(N, P, error_structure = c("independent", "correlated"),
                            alpha = NULL) {
  if (length(N) != 1L || !is.numeric(N) || !is.finite(N) ||
      N < 1 || N != floor(N) ||
      length(P) != 1L || !is.numeric(P) || !is.finite(P) ||
      P < 2 || P != floor(P)) {
    stop("N must be a positive integer and P must be an integer of at least 2.")
  }
  error_structure <- match.arg(error_structure)
  if (!is.null(alpha) &&
      (!is.numeric(alpha) || length(alpha) != 3L || any(!is.finite(alpha)))) {
    stop("alpha must be NULL or a vector of three finite numbers.")
  }

  if (is.null(alpha)) {
    alpha <- calibrate_interaction_intercepts(error_structure)
  }

  X <- matrix(runif(N * P), nrow = N, ncol = P)
  prob <- interaction_probabilities(X, alpha, error_structure)
  covariance <- latent_error_covariance(error_structure)
  if (error_structure == "independent") {
    error <- matrix(stats::rnorm(N * 3L), nrow = N, ncol = 3L)
  } else {
    eta <- matrix(stats::rnorm(N * 2L), nrow = N, ncol = 2L) %*%
      chol(covariance)
    error <- eta %*% t(latent_contrast_matrix)
  }
  centered_signal <- sweep(
    interaction_signal(X[, 1L], X[, 2L]), 2L, interaction_signal_center, "-"
  )
  utilities <- sweep(centered_signal, 2L, alpha, "+") + error
  Y <- factor(max.col(utilities, ties.method = "first"),
              levels = 1:3, labels = colnames(prob))
  list(X = X, Y = Y, probabilities = prob, alpha = alpha,
       error_structure = error_structure, covariance = covariance)
}

{
  set.seed(10012001)
  training_data <- sim_interaction(800, 10)
  test_data <- sim_interaction(200, 10)
  X_train <- training_data$X
  X_test <-test_data$X
}

set.seed(1996)

control_classification <- thiessen_control(
  mean_params = term_params(
    tessellations = 50,  
    lambda_c = 4,
    k = 3,
    structure = structure_params(                          # Maps to Omega = 1.5
      omega = 1.5,
    )
  ),
  general_params = general_params(
    burn_in = 5000,
    draws = 1000,
    thinning = 1                          # Maps to thinning = 1
  )
)
time_rust<- system.time({
  Model_AddiVortes_rust_adaptive <- thiessen(
    X_train, training_data$Y, chains = 4, threads = 4, seed = 1996, 
    control = control_classification
  )
})

print(time_rust)

bart_settings <- list(
  ntree = 50L, ndpost = 1000L, nskip = 5000L, keepevery = 1L
)
bart_settings_200 <- bart_settings
bart_settings_200$ntree <- 200L
Model_BART <- do.call(
  BART::mbart,
  c(list(x.train = X_train, y.train = as.integer(training_data$Y),
         x.test = X_test), bart_settings)
)

col_adaptive <- "darkorange"
col_original <- "firebrick"
col_bart <- "darkorchid"

## Reliability Analysis Functions for Model Predictions
{
reliability_data <- function(probability, truth, bins = 10L) {
  if (!is.factor(truth) || anyNA(truth) ||
      !is.matrix(probability) || !is.numeric(probability) ||
      nrow(probability) != length(truth) ||
      ncol(probability) != nlevels(truth) ||
      is.null(colnames(probability)) ||
      anyDuplicated(colnames(probability)) ||
      !setequal(colnames(probability), levels(truth)) ||
      any(!is.finite(probability)) ||
      any(probability < 0 | probability > 1) ||
      any(abs(rowSums(probability) - 1) > 1e-6)) {
    stop("Probabilities must match the test outcomes and their class levels.")
  }
  if (length(bins) != 1L || !is.numeric(bins) || !is.finite(bins) ||
      bins < 1 || bins != floor(bins)) {
    stop("bins must be a positive integer.")
  }
  probability <- probability[, levels(truth), drop = FALSE]
  rows <- lapply(levels(truth), function(class) {
    p <- probability[, class]
    bin <- pmin(floor(p * bins) + 1L, bins)
    groups <- split(seq_along(p), bin)
    do.call(rbind, lapply(groups, function(i) {
      data.frame(class = class, bin = bin[i[1L]], predicted = mean(p[i]),
                 observed = mean(truth[i] == class), n = length(i))
    }))
  })
  do.call(rbind, rows)
}

plot_reliability <- function(probabilities, truth, bins = 10L) {
  if (!is.list(probabilities) || length(probabilities) != 2L ||
      is.null(names(probabilities)) || any(!nzchar(names(probabilities)))) {
    stop("Supply two named probability matrices.")
  }
  curves <- lapply(probabilities, reliability_data, truth = truth, bins = bins)
  colours <- grDevices::hcl.colors(nlevels(truth), "Dark 3")
  old_par <- par(no.readonly = TRUE)
  on.exit(par(old_par), add = TRUE)
  par(mfrow = c(1, 2))
  for (model in names(curves)) {
    plot(NA, xlim = c(0, 1), ylim = c(0, 1), asp = 1,
         xlab = "Mean predicted probability",
         ylab = "Observed class frequency",
         main = if (model == "Thiessen") "AddiVortes" else model)
    abline(0, 1, lty = 2, col = "grey50")
    for (i in seq_along(levels(truth))) {
      class_data <- curves[[model]][curves[[model]]$class == levels(truth)[i], ]
      lines(class_data$predicted, class_data$observed, type = "b",
            pch = 19, col = colours[i])
    }
    legend("topleft", legend = levels(truth), col = colours, lty = 1,
           pch = 19, bty = "n")
  }
  invisible(curves)
}

probabilities_thiessen <- predict(
  Model_AddiVortes_rust_adaptive, newdata = X_test, type = "probs"
)
if (length(Model_BART$prob.test.mean) != nrow(X_test) * nlevels(training_data$Y)) {
  stop("BART returned an unexpected number of class probabilities.")
}
probabilities_bart <- matrix(
  Model_BART$prob.test.mean, nrow = nrow(X_test), byrow = TRUE,
  dimnames = list(NULL, levels(training_data$Y))
)
reliability_curves <- plot_reliability(
  list(Thiessen = probabilities_thiessen, BART = probabilities_bart), test_data$Y
)
}

thiessen_probability_surface <- function(fit, x_test, y_test, grid_size = 40L) {
  if (!is.matrix(x_test) || !is.numeric(x_test) || ncol(x_test) < 2L ||
      any(!is.finite(x_test)) || any(x_test[, 1:2] < 0 | x_test[, 1:2] > 1) ||
      !is.factor(y_test) || anyNA(y_test) || length(y_test) != nrow(x_test)) {
    stop("Test predictors and class labels must be valid and aligned.")
  }
  if (length(grid_size) != 1L || !is.numeric(grid_size) ||
      !is.finite(grid_size) || grid_size < 2L || grid_size != floor(grid_size)) {
    stop("grid_size must be an integer of at least 2.")
  }
  axis_values <- seq(0, 1, length.out = grid_size)
  coordinates <- expand.grid(x1 = axis_values, x2 = axis_values)
  grid <- matrix(0.5, nrow = nrow(coordinates), ncol = ncol(x_test),
                 dimnames = list(NULL, colnames(x_test)))
  grid[, 1:2] <- as.matrix(coordinates)
  probability <- predict(fit, newdata = grid, type = "probs")
  if (!is.matrix(probability) || !is.numeric(probability) ||
      nrow(probability) != nrow(grid) || ncol(probability) != nlevels(y_test) ||
      is.null(colnames(probability)) || anyDuplicated(colnames(probability)) ||
      !setequal(colnames(probability), levels(y_test)) ||
      any(!is.finite(probability)) || any(probability < 0 | probability > 1) ||
      any(abs(rowSums(probability) - 1) > 1e-6)) {
    stop("Thiessen returned invalid grid probabilities.")
  }
  list(axis = axis_values, probability = probability[, levels(y_test), drop = FALSE],
       x = x_test[, 1:2, drop = FALSE], y = y_test)
}

true_probability_surface <- function(data, grid_size = 40L) {
  if (!is.numeric(grid_size) || length(grid_size) != 1L ||
      !is.finite(grid_size) || grid_size < 2L || grid_size != floor(grid_size)) {
    stop("grid_size must be an integer of at least 2.")
  }
  if (!is.matrix(data$X) || ncol(data$X) < 2L || !is.factor(data$Y) ||
      length(data$Y) != nrow(data$X) ||
      !identical(levels(data$Y), paste0("Class_", 1:3))) {
    stop("Simulation predictors and class labels must be valid and aligned.")
  }
  axis_values <- seq(0, 1, length.out = grid_size)
  grid <- as.matrix(expand.grid(x1 = axis_values, x2 = axis_values))
  list(axis = axis_values,
       probability = interaction_probabilities(
         grid, data$alpha, data$error_structure
       ),
       x = data$X[, 1:2, drop = FALSE], y = data$Y)
}

bart_grid_probabilities <- function(fit, grid, class_levels) {
  if (!inherits(fit, "mbart") || !fit$type %in% c("pbart", "lbart") ||
      !identical(fit$cats, seq_along(class_levels)) ||
      length(fit$treedraws$trees) != length(class_levels) - 1L ||
      length(fit$offset) != length(class_levels) - 1L ||
      !is.matrix(grid) || !is.numeric(grid) || any(!is.finite(grid)) ||
      !length(fit$rm.const) || any(fit$rm.const > ncol(grid))) {
    stop("BART fit and grid must match the training classes and predictors.")
  }
  grid <- grid[, fit$rm.const, drop = FALSE]
  conditional <- lapply(seq_len(length(class_levels) - 1L), function(i) {
    binary_fit <- structure(
      list(treedraws = list(trees = fit$treedraws$trees[[i]],
                            cutpoints = fit$treedraws$cutpoints),
           offset = fit$offset[i]),
      class = fit$type
    )
    predict(binary_fit, newdata = grid, mc.cores = 1L)$prob.test
  })
  if (any(vapply(conditional, function(p) {
    !is.matrix(p) || ncol(p) != nrow(grid) || any(!is.finite(p)) ||
      any(p < 0 | p > 1)
  }, logical(1))) || any(vapply(conditional, nrow, integer(1)) != nrow(conditional[[1L]]))) {
    stop("BART returned invalid posterior grid probabilities.")
  }
  remaining <- matrix(1, nrow = nrow(conditional[[1L]]), ncol = nrow(grid))
  probability <- matrix(NA_real_, nrow = nrow(grid), ncol = length(class_levels),
                        dimnames = list(NULL, class_levels))
  for (i in seq_along(conditional)) {
    probability[, i] <- colMeans(remaining * conditional[[i]])
    remaining <- remaining * (1 - conditional[[i]])
  }
  probability[, length(class_levels)] <- colMeans(remaining)
  probability
}

bart_probability_surface <- function(fit, x_test, y_test, axis_values) {
  coordinates <- expand.grid(x1 = axis_values, x2 = axis_values)
  grid <- matrix(0.5, nrow = nrow(coordinates), ncol = ncol(x_test),
                 dimnames = list(NULL, colnames(x_test)))
  grid[, 1:2] <- as.matrix(coordinates)
  list(axis = axis_values, probability = bart_grid_probabilities(fit, grid, levels(y_test)),
       x = x_test[, 1:2, drop = FALSE], y = y_test)
}

plot_probability_heatmaps <- function(surfaces) {
  if (!identical(names(surfaces), c("True", "Thiessen", "BART"))) {
    stop("Supply True, Thiessen and BART surfaces in that order.")
  }
  classes <- levels(surfaces[[1L]]$y)
  axis_values <- surfaces[[1L]]$axis
  if (length(classes) != 3L || any(vapply(surfaces, function(surface) {
    !identical(surface$axis, axis_values) ||
      !identical(colnames(surface$probability), classes) ||
      !is.matrix(surface$probability) ||
      !all(dim(surface$probability) == c(length(axis_values)^2L, 3L))
  }, logical(1)))) {
    stop("Surfaces must use the same grid and three class levels.")
  }
  colours <- grDevices::hcl.colors(100L, "YlOrRd")
  old_par <- par(no.readonly = TRUE)
  on.exit(par(old_par), add = TRUE)
  layout(matrix(c(1, 2, 3, 10, 4, 5, 6, 10, 7, 8, 9, 10),
                nrow = 3L, byrow = TRUE), widths = c(1, 1, 1, 0.22))
  par(mar = c(3, 3, 2, 0.5), oma = c(0, 0, 2, 1))
  for (model in names(surfaces)) {
    surface <- surfaces[[model]]
    for (class in classes) {
      values <- matrix(surface$probability[, class],
                       nrow = length(axis_values), ncol = length(axis_values))
      image(axis_values, axis_values, values, col = colours, zlim = c(0, 1),
            xlab = expression(x[1]), ylab = expression(x[2]),
            main = paste(if (model == "Thiessen") "AddiVortes" else model,
                         ":", class), asp = 1)
    }
  }
  par(mar = c(3, 0.5, 2, 3))
  plot.new()
  plot.window(xlim = c(0, 1), ylim = c(0, 1))
  breaks <- seq(0, 1, length.out = length(colours) + 1L)
  rect(0.1, breaks[-length(breaks)], 0.7, breaks[-1L], col = colours, border = NA)
  axis(4, at = seq(0, 1, 0.25), las = 1, hadj = -0.2)
  mtext("Fitted surfaces: other predictors fixed at 0.5",
        side = 3, outer = TRUE, line = 0.5)
}

thiessen_surface <- thiessen_probability_surface(
  Model_AddiVortes_rust_adaptive, X_test, test_data$Y
)
true_surface <- true_probability_surface(test_data)
bart_surface <- bart_probability_surface(Model_BART, X_test, test_data$Y,
                                         true_surface$axis)
save_simulation_plot("Correlated_latent_variables_probability_heatmaps",
  plot_probability_heatmaps(
  list(True = true_surface, Thiessen = thiessen_surface, BART = bart_surface)
  )
)

## Credible intervals for the true class probabilities
{bart_probability_draws <- function(fit, n_test, class_levels) {
  draws <- fit$prob.test
  if (!is.matrix(draws) || !is.numeric(draws) ||
      nrow(draws) < 2L || ncol(draws) != n_test * length(class_levels)) {
    stop("BART returned unexpected posterior probability draws.")
  }
  result <- aperm(array(draws, dim = c(nrow(draws), length(class_levels), n_test)),
                  c(1L, 3L, 2L))
  dimnames(result)[[3L]] <- class_levels
  result
}

coverage_data <- function(draws, truth, nominal = c(0.5, 0.8, 0.9, 0.95)) {
  if (!is.matrix(truth) || !is.numeric(truth) || nrow(truth) < 1L ||
      ncol(truth) < 2L || is.null(colnames(truth)) ||
      anyDuplicated(colnames(truth)) || any(!is.finite(truth)) ||
      any(truth < 0 | truth > 1) || any(abs(rowSums(truth) - 1) > 1e-6)) {
    stop("truth must be a named matrix of class probabilities.")
  }
  dims <- dim(draws)
  draw_classes <- if (length(dims) == 3L) dimnames(draws)[[3L]] else NULL
  if (!is.array(draws) || !is.numeric(draws) || length(dims) != 3L ||
      dims[1L] < 2L || !all(dims[2:3] == dim(truth)) ||
      is.null(draw_classes) || anyDuplicated(draw_classes) ||
      !setequal(draw_classes, colnames(truth)) || any(!is.finite(draws)) ||
      any(draws < 0 | draws > 1) ||
      any(abs(apply(draws, c(1L, 2L), sum) - 1) > 1e-6)) {
    stop("Posterior draws must match the true class probabilities.")
  }
  if (!is.numeric(nominal) || !length(nominal) ||
      any(!is.finite(nominal)) || any(nominal <= 0 | nominal >= 1)) {
    stop("nominal levels must be between 0 and 1.")
  }
  draws <- draws[, , colnames(truth), drop = FALSE]
  do.call(rbind, lapply(nominal, function(level) {
    bounds <- apply(draws, c(2L, 3L), stats::quantile,
                    probs = c((1 - level) / 2, (1 + level) / 2))
    lower <- bounds[1L, , ]
    upper <- bounds[2L, , ]
    data.frame(nominal = level, coverage = mean(truth >= lower & truth <= upper),
               width = mean(upper - lower))
  }))
}

plot_coverage <- function(posterior, truth) {
  if (!is.list(posterior) || length(posterior) != 2L ||
      is.null(names(posterior)) || any(!nzchar(names(posterior))) ||
      anyDuplicated(names(posterior))) {
    stop("Supply posterior draws for two named models.")
  }
  curves <- lapply(posterior, coverage_data, truth = truth)
  colours <- c("darkorange", "darkorchid")
  old_par <- par(no.readonly = TRUE)
  on.exit(par(old_par), add = TRUE)
  par(mfrow = c(1, 2))
  nominal <- curves[[1L]]$nominal
  plot(NA, xlim = c(0.5, 1), ylim = c(0, 1), xaxt = "n",
       xlab = "Nominal credible level", ylab = "Empirical coverage",
       main = "Class probability coverage")
  axis(1, at = nominal, labels = paste0(100 * nominal, "%"))
  abline(0, 1, lty = 2, col = "grey50")
  for (i in seq_along(curves)) {
    lines(curves[[i]]$nominal, curves[[i]]$coverage, type = "b",
          pch = 19, col = colours[i])
  }
  legend("topleft",
         legend = ifelse(names(curves) == "Thiessen", "AddiVortes",
                         names(curves)),
         col = colours, lty = 1, pch = 19, bty = "n")

  plot(NA, xlim = c(0.5, 1), ylim = c(0, 1), xaxt = "n",
       xlab = "Nominal credible level", ylab = "Average interval width",
       main = "Class probability interval width")
  axis(1, at = nominal, labels = paste0(100 * nominal, "%"))
  for (i in seq_along(curves)) {
    lines(curves[[i]]$nominal, curves[[i]]$width, type = "b",
          pch = 19, col = colours[i])
  }
  legend("topleft",
         legend = ifelse(names(curves) == "Thiessen", "AddiVortes",
                         names(curves)),
         col = colours, lty = 1, pch = 19, bty = "n")
  invisible(curves)
}

credible_interval_data <- function(posterior, truth, indices) {
  if (!is.matrix(truth) || !is.numeric(truth) || ncol(truth) < 2L ||
      is.null(colnames(truth)) || anyDuplicated(colnames(truth)) ||
      any(!is.finite(truth)) || any(truth < 0 | truth > 1) ||
      any(abs(rowSums(truth) - 1) > 1e-6)) {
    stop("truth must be a named matrix of class probabilities.")
  }
  if (!is.numeric(indices) || !length(indices) || any(!is.finite(indices)) ||
      any(indices != floor(indices)) || any(indices < 1L | indices > nrow(truth)) ||
      anyDuplicated(indices)) {
    stop("indices must identify distinct test observations.")
  }
  if (!is.list(posterior) || length(posterior) != 2L ||
      is.null(names(posterior)) || any(!nzchar(names(posterior))) ||
      anyDuplicated(names(posterior))) {
    stop("Supply posterior draws for two named models.")
  }
  do.call(rbind, lapply(names(posterior), function(model) {
    draws <- posterior[[model]]
    dims <- dim(draws)
    classes <- if (length(dims) == 3L) dimnames(draws)[[3L]] else NULL
    if (!is.array(draws) || !is.numeric(draws) || length(dims) != 3L ||
        dims[1L] < 2L || !all(dims[2:3] == dim(truth)) ||
        is.null(classes) || anyDuplicated(classes) ||
        !setequal(classes, colnames(truth)) ||
        any(!is.finite(draws)) || any(draws < 0 | draws > 1) ||
        any(abs(apply(draws, c(1L, 2L), sum) - 1) > 1e-6)) {
      stop(model, " posterior draws must match the true class probabilities.")
    }
    do.call(rbind, lapply(colnames(truth), function(class) {
      class_draws <- draws[, indices, class, drop = FALSE]
      estimates <- apply(class_draws, 2L, mean)
      bounds <- apply(class_draws, 2L, stats::quantile, probs = c(0.025, 0.975))
      data.frame(model = model, class = class, observation = indices,
                 estimate = estimates, lower = bounds[1L, ], upper = bounds[2L, ],
                 truth = truth[indices, class])
    }))
  }))
}

plot_credible_intervals <- function(intervals) {
  classes <- unique(intervals$class)
  models <- unique(intervals$model)
  indices <- unique(intervals$observation)
  colours <- c("darkorange", "darkorchid")
  old_par <- par(no.readonly = TRUE)
  on.exit(par(old_par), add = TRUE)
  par(mfrow = c(length(classes), 1L), mar = c(1, 2.5, 1, 0.5),
      oma = c(2.5, 2.5, 0.5, 0.5))
  for (class in classes) {
    plot(NA, xlim = c(0.5, length(indices) + 0.5), ylim = c(0, 1),
         xaxt = "n", xlab = "", ylab = "",
         main = class)
    for (i in seq_along(models)) {
      rows <- intervals[intervals$class == class & intervals$model == models[i], ]
      rows <- rows[match(indices, rows$observation), ]
      x <- seq_along(indices) + c(-0.15, 0.15)[i]
      segments(x, rows$lower, x, rows$upper, col = colours[i], lwd = 2)
      points(x, rows$estimate, col = colours[i],
             pch = if (models[i] == "BART") 18 else 19,
             cex = if (models[i] == "BART") 1.4 else 1)
    }
    rows <- intervals[intervals$class == class & intervals$model == models[1L], ]
    points(seq_along(indices), rows$truth[match(indices, rows$observation)], pch = 4)
    if (identical(class, classes[1L])) {
      legend("topleft",
             legend = c(ifelse(models == "Thiessen", "AddiVortes", models),
                        "True probability"),
             col = c(colours, "black"),
             pch = c(ifelse(models == "BART", 18, 19), 4),
             pt.cex = c(ifelse(models == "BART", 1.4, 1), 1),
             bty = "n", cex = 0.8)
    }
  }
  mtext("Test observation", side = 1, outer = TRUE, line = 1)
  mtext("Class probability", side = 2, outer = TRUE, line = 1)
}

# Thiessen's categorical probability draws include Monte Carlo integration noise.
posterior_thiessen <- predict(
  Model_AddiVortes_rust_adaptive, newdata = X_test, type = "prob_draws"
)
posterior_bart <- bart_probability_draws(
  Model_BART, nrow(X_test), levels(training_data$Y)
)
interval_data <- credible_interval_data(
  list(Thiessen = posterior_thiessen, BART = posterior_bart),
  test_data$probabilities, sample.int(nrow(test_data$probabilities), 20L)
)
save_simulation_plot("Correlated_latent_variables_credible_intervals",
                     plot_credible_intervals(interval_data))
}

## Risk Coverage
{

risk_coverage <- function(prob, truth) {
  prob <- prob[, levels(truth), drop = FALSE]

  confidence <- apply(prob, 1, max)
  predicted <- max.col(prob)

  order_idx <- order(confidence, decreasing = TRUE)
  errors <- predicted != as.integer(truth)

  data.frame(
    coverage = seq_along(order_idx) / length(order_idx),
    risk = cumsum(errors[order_idx]) / seq_along(order_idx)
  )
}

risk_av <- risk_coverage(
  probabilities_thiessen, test_data$Y
)

risk_bart <- risk_coverage(
  probabilities_bart, test_data$Y
)

save_simulation_plot("Correlated_latent_variables_risk_coverage", {
plot(
  risk_av$coverage, risk_av$risk,
  type = "l", lwd = 2,
  col = "darkorange",
  xlim = c(0.1, 1),
  ylim = range(c(risk_av$risk, risk_bart$risk)),
  xlab = "Proportion of predictions retained",
  ylab = "Classification error",
  main = "Risk-Coverage Comparison"
)

lines(
  risk_bart$coverage, risk_bart$risk,
  lwd = 2, col = "darkorchid"
)

legend(
  "topright",
  legend = c("AddiVortes", "BART"),
  col = c("darkorange", "darkorchid"),
  lwd = 2, bty = "n"
)
})
}

## Predicted vs true probabilities
{
plot_true_vs_estimated <- function(
    estimated, truth, model_name, colour) {

  estimated <- estimated[, colnames(truth), drop = FALSE]

  old_par <- par(no.readonly = TRUE)
  on.exit(par(old_par))

  par(mfrow = c(1, ncol(truth)))

  for (k in seq_len(ncol(truth))) {

    plot(
      truth[, k], estimated[, k],
      pch = 16,
      col = adjustcolor(colour, alpha.f = 0.35),
      xlim = c(0, 1), ylim = c(0, 1),
      xlab = "True probability",
      ylab = "Predicted probability",
      main = paste(model_name, "- Class", k)
    )

    abline(0, 1, lty = 2, col = "black")
  }
}

save_simulation_plot("Correlated_latent_variables_true_vs_estimated_additive",
  plot_true_vs_estimated(
  probabilities_thiessen,
  test_data$probabilities,
  "AddiVortes",
  "darkorange"
  )
)

save_simulation_plot("Correlated_latent_variables_true_vs_estimated_bart",
  plot_true_vs_estimated(
  probabilities_bart,
  test_data$probabilities,
  "BART",
  "darkorchid"
  )
)
}

## Independent simulation replicates, with each model fit once to each dataset
{run_parallel_simulations <- function(n_runs, n_workers, n_train, n_test, n_predictors,
                                     control, bart_settings, bart_settings_200,
                                     alpha = NULL) {
  if (length(n_runs) != 1L || !is.numeric(n_runs) || !is.finite(n_runs) ||
      n_runs < 1L || n_runs != floor(n_runs) ||
      length(n_workers) != 1L || !is.numeric(n_workers) ||
      !is.finite(n_workers) || n_workers < 1L || n_workers != floor(n_workers)) {
    stop("n_runs and n_workers must be positive integers.")
  }
  cluster <- parallel::makeCluster(min(n_workers, n_runs), type = "PSOCK")
  on.exit(parallel::stopCluster(cluster), add = TRUE)
  simulator <- sim_interaction
  parallel::clusterExport(cluster, "simulator", envir = environment())
  parallel::clusterExport(cluster, c(
    "interaction_signal", "interaction_signal_center", "latent_contrast_matrix",
    "latent_error_covariance", "latent_probabilities_from_signal",
    "interaction_probabilities", "interaction_calibration_cache",
    "calibrate_interaction_intercepts"
  ),
                          envir = environment(sim_interaction))
  parallel::parLapply(
    cluster, seq_len(n_runs),
    function(i, n_train, n_test, n_predictors, control, bart_settings,
             bart_settings_200, alpha) {
      data_seed <- 10012001L + i - 1L
      fit_seed <- 1996L + i - 1L
      set.seed(data_seed)
      training <- simulator(n_train, n_predictors, alpha = alpha)
      test <- simulator(n_test, n_predictors, alpha = alpha)

      set.seed(fit_seed)
      thiessen_time <- system.time({
        fit_thiessen <- thiessen::thiessen(
          training$X, training$Y, chains = 1L, threads = 1L,
          seed = fit_seed, control = control
        )
        thiessen_draws <- predict(fit_thiessen, newdata = test$X, type = "prob_draws")
      })[["elapsed"]]
      set.seed(fit_seed)
      bart_time <- system.time({
        fit_bart <- do.call(
          BART::mbart,
          c(list(x.train = training$X, y.train = as.integer(training$Y),
                 x.test = test$X), bart_settings)
        )
      })[["elapsed"]]
      set.seed(fit_seed)
      bart_200_time <- system.time({
        fit_bart_200 <- do.call(
          BART::mbart,
          c(list(x.train = training$X, y.train = as.integer(training$Y),
                 x.test = test$X), bart_settings_200)
        )
      })[["elapsed"]]
      list(replicate = i, data_seed = data_seed, fit_seed = fit_seed,
           training = training, test = test, thiessen = fit_thiessen,
           bart = fit_bart, bart_200 = fit_bart_200,
           thiessen_draws = thiessen_draws,
           runtime = c(Thiessen = thiessen_time,
                       "BART 50 trees" = bart_time,
                       "BART 200 trees" = bart_200_time))
    },
    n_train = n_train, n_test = n_test, n_predictors = n_predictors,
    control = control, bart_settings = bart_settings,
    bart_settings_200 = bart_settings_200, alpha = alpha
  )
}

simulation_results <- run_parallel_simulations(
  n_runs = 20L, n_workers = 20L,
  n_train = nrow(X_train), n_test = nrow(X_test), n_predictors = ncol(X_train),
  control = control_classification, bart_settings = bart_settings,
  bart_settings_200 = bart_settings_200
)

{classification_metrics <- function(probability, truth, true_probability = NULL) {
  if (!is.factor(truth) || anyNA(truth) || !is.matrix(probability) ||
      !is.numeric(probability) || nrow(probability) != length(truth) ||
      ncol(probability) != nlevels(truth) || is.null(colnames(probability)) ||
      anyDuplicated(colnames(probability)) ||
      !setequal(colnames(probability), levels(truth)) ||
      any(!is.finite(probability)) || any(probability < 0 | probability > 1) ||
      any(abs(rowSums(probability) - 1) > 1e-6)) {
    stop("Probabilities must match the test outcomes and their class levels.")
  }
  probability <- probability[, levels(truth), drop = FALSE]
  predicted <- max.col(probability, ties.method = "first")
  confusion <- table(factor(as.integer(truth), levels = seq_len(nlevels(truth))),
                     factor(predicted, levels = seq_len(nlevels(truth))))
  actual <- rowSums(confusion)
  true_positive <- diag(confusion)
  predicted_total <- colSums(confusion)
  recall <- ifelse(actual == 0L, 0, true_positive / actual)
  f1_denominator <- actual + predicted_total
  f1 <- ifelse(f1_denominator == 0L, 0,
               2 * true_positive / f1_denominator)
  scores <- c(accuracy = mean(predicted == as.integer(truth)),
              balanced_accuracy = mean(recall), macro_f1 = mean(f1))
  if (!is.null(true_probability)) {
    if (!is.matrix(true_probability) || !is.numeric(true_probability) ||
        !identical(dim(true_probability), dim(probability)) ||
        is.null(colnames(true_probability)) ||
        anyDuplicated(colnames(true_probability)) ||
        !setequal(colnames(true_probability), levels(truth)) ||
        any(!is.finite(true_probability)) ||
        any(true_probability < 0 | true_probability > 1) ||
        any(abs(rowSums(true_probability) - 1) > 1e-6)) {
      stop("True probabilities must match the test outcomes and class levels.")
    }
    true_probability <- true_probability[, levels(truth), drop = FALSE]
    observed <- cbind(seq_along(truth), as.integer(truth))
    one_hot <- matrix(0, nrow = length(truth), ncol = nlevels(truth))
    one_hot[observed] <- 1
    scores <- c(scores,
      log_loss = -mean(log(pmax(probability[observed], 1e-15))),
      brier = mean(rowSums((probability - one_hot)^2)),
      mspe = mean((probability - true_probability)^2))
    scores <- c(
      scores,
      stats::setNames(
        colMeans((probability - true_probability)^2),
        paste0("mspe_class_", seq_len(ncol(probability)))
      )
    )
  }
  scores
}

score_simulation_results <- function(results) {
  do.call(rbind, lapply(results, function(result) {
    truth <- result$test$Y
    classes <- levels(truth)
    thiessen_prob <- predict(result$thiessen, newdata = result$test$X, type = "probs")
    if (length(result$bart$prob.test.mean) != length(truth) * length(classes) ||
        length(result$bart_200$prob.test.mean) != length(truth) * length(classes)) {
      stop("BART returned an unexpected number of class probabilities.")
    }
    bart_50_prob <- matrix(
      result$bart$prob.test.mean, nrow = length(truth), byrow = TRUE,
      dimnames = list(NULL, levels(result$training$Y))
    )
    bart_200_prob <- matrix(
      result$bart_200$prob.test.mean, nrow = length(truth), byrow = TRUE,
      dimnames = list(NULL, levels(result$training$Y))
    )
    prevalence <- prop.table(table(result$training$Y))
    if (!setequal(names(prevalence), classes) || any(!is.finite(prevalence))) {
      stop("Training class frequencies must match the test class levels.")
    }
    prevalence_prob <- matrix(
      rep(as.numeric(prevalence[classes]), each = length(truth)),
      nrow = length(truth), dimnames = list(NULL, classes)
    )
    scores <- lapply(list(
      Thiessen = thiessen_prob,
      "BART 50 trees" = bart_50_prob,
      "BART 200 trees" = bart_200_prob,
      Prevalence = prevalence_prob
    ),
                     classification_metrics, truth = truth,
                     true_probability = result$test$probabilities)
    do.call(rbind, lapply(names(scores), function(model) {
      data.frame(replicate = result$replicate, model = model,
                 accuracy = unname(scores[[model]]["accuracy"]),
                 balanced_accuracy = unname(scores[[model]]["balanced_accuracy"]),
                 macro_f1 = unname(scores[[model]]["macro_f1"]),
                 log_loss = unname(scores[[model]]["log_loss"]),
                 brier = unname(scores[[model]]["brier"]),
                 mspe = unname(scores[[model]]["mspe"]),
                 mspe_class_1 = unname(scores[[model]]["mspe_class_1"]),
                 mspe_class_2 = unname(scores[[model]]["mspe_class_2"]),
                 mspe_class_3 = unname(scores[[model]]["mspe_class_3"]))
    }))
  }))
}

plot_classification_scores <- function(scores) {
  old_par <- par(no.readonly = TRUE)
  on.exit(par(old_par), add = TRUE)
  par(mfrow = c(1, 2))
  models <- c("Thiessen", "BART 50 trees", "BART 200 trees")
  display_models <- c("AddiVortes", "BART 50 trees", "BART 200 trees")
  colours <- c("darkorange", "darkorchid", "steelblue")
  for (metric in c("balanced_accuracy", "macro_f1")) {
    values <- lapply(models, function(model) scores[[metric]][scores$model == model])
    names(values) <- display_models
    boxplot(values, ylim = c(0, 1), col = colours,
            ylab = if (metric == "balanced_accuracy") "Balanced accuracy" else "Macro-F1")
  }
}
}
}
simulation_scores <- score_simulation_results(simulation_results)
save_simulation_plot("Correlated_latent_variables_classification_scores",
                     plot_classification_scores(simulation_scores))

equal_probability_scores <- function(results) {
  do.call(rbind, lapply(results, function(result) {
    truth <- result$test$Y
    classes <- levels(truth)
    probability <- matrix(
      1 / length(classes), nrow = length(truth), ncol = length(classes),
      dimnames = list(NULL, classes)
    )
    scores <- classification_metrics(
      probability, truth, true_probability = result$test$probabilities
    )
    data.frame(replicate = result$replicate, model = "Equal probability",
               log_loss = unname(scores["log_loss"]),
               brier = unname(scores["brier"]),
               mspe = unname(scores["mspe"]))
  }))
}

plot_probability_scores <- function(scores) {
  old_par <- par(no.readonly = TRUE)
  on.exit(par(old_par), add = TRUE)
  par(mfrow = c(1, 3))
  models <- c("Thiessen", "BART 50 trees", "BART 200 trees", "Equal probability")
  display_models <- c("AddiVortes", "BART 50 trees", "BART 200 trees",
                      "Equal probability")
  labels <- c(log_loss = "Log loss", brier = "Brier score", mspe = "MSPE")
  colours <- c("darkorange", "darkorchid", "steelblue", "grey55")
  for (metric in names(labels)) {
    values <- lapply(models, function(model) scores[[metric]][scores$model == model])
    names(values) <- display_models
    boxplot(values, col = colours,
            ylab = labels[[metric]])
  }
}

probability_scores <- rbind(
  simulation_scores[
    simulation_scores$model != "Prevalence",
    c("replicate", "model", "log_loss", "brier", "mspe")
  ],
  equal_probability_scores(simulation_results)
)
save_simulation_plot("Correlated_latent_variables_probability_scores",
                     plot_probability_scores(probability_scores))

imbalance_score_rows <- lapply(names(class_imbalance_settings), function(setting) {
  target <- class_imbalance_settings[[setting]]
  alpha <- calibrate_interaction_intercepts("independent", target)
  runs <- run_parallel_simulations(
    n_runs = 20L, n_workers = 20L,
    n_train = nrow(X_train), n_test = nrow(X_test),
    n_predictors = ncol(X_train), control = control_classification,
    bart_settings = bart_settings, bart_settings_200 = bart_settings_200,
    alpha = alpha
  )
  scores <- score_simulation_results(runs)
  scores <- scores[
    scores$model %in% c("Thiessen", "BART 50 trees", "Prevalence"),
    , drop = FALSE
  ]
  scores$model[scores$model == "BART 50 trees"] <- "BART"
  scores$class_imbalance <- setting
  scores
})
imbalance_scores <- do.call(rbind, imbalance_score_rows)
save_simulation_plot(
  "Correlated_latent_variables_class_imbalance_accuracy",
  plot_class_imbalance_scores(imbalance_scores, "accuracy")
)
save_simulation_plot(
  "Correlated_latent_variables_class_imbalance_mspe",
  plot_class_imbalance_scores(imbalance_scores, "mspe")
)
save_simulation_plot(
  "Correlated_latent_variables_class_imbalance_mspe_by_class",
  plot_class_imbalance_mspe_by_class(imbalance_scores)
)

## Fit-and-test-prediction time and mean bulk ESS of test class probabilities.
efficiency_data <- function(results) {
  if (!requireNamespace("posterior", quietly = TRUE)) {
    stop("The posterior package is required to calculate effective sample size.")
  }
  do.call(rbind, lapply(results, function(result) {
    runtime <- result$runtime
    runtime_models <- c("Thiessen", "BART 50 trees", "BART 200 trees")
    if (!is.numeric(runtime) || !all(runtime_models %in% names(runtime)) ||
        any(!is.finite(runtime[runtime_models])) ||
        any(runtime[runtime_models] <= 0)) {
      stop("Positive runtimes are required; rerun the simulations with timing enabled.")
    }
    truth <- result$test$Y
    draws <- list(
      Thiessen = result$thiessen_draws,
      "BART 50 trees" = bart_probability_draws(
        result$bart, length(truth), levels(result$training$Y)
      ),
      "BART 200 trees" = bart_probability_draws(
        result$bart_200, length(truth), levels(result$training$Y)
      )
    )
    do.call(rbind, lapply(names(draws), function(model) {
      values <- draws[[model]]
      dims <- dim(values)
      if (!is.array(values) || !is.numeric(values) || length(dims) != 3L ||
          dims[1L] < 4L || !all(dims[2:3] == c(length(truth), nlevels(truth))) ||
          any(!is.finite(values)) || any(values < 0 | values > 1)) {
        stop(model, " returned invalid posterior probability draws.")
      }
      ess <- apply(values, c(2L, 3L), posterior::ess_bulk)
      valid <- is.finite(ess) & ess > 0
      if (!any(valid)) stop(model, " has no valid probability ESS estimates.")
      if (any(!valid)) {
        warning(model, " replicate ", result$replicate, ": ",
                sum(!valid), " of ", length(ess),
                " probability ESS estimates are undefined and excluded.")
      }
      data.frame(replicate = result$replicate, model = model,
                 seconds = unname(runtime[model]),
                 mean_ess = mean(ess[valid]),
                 ess_per_second = mean(ess[valid]) / unname(runtime[model]),
                 valid_ess = sum(valid), total_ess = length(ess))
    }))
  }))
}

plot_efficiency <- function(results) {
  old_par <- par(no.readonly = TRUE)
  on.exit(par(old_par), add = TRUE)
  par(mfrow = c(1, 2))
  models <- c("Thiessen", "BART 50 trees", "BART 200 trees")
  display_models <- c("AddiVortes", "BART 50 trees", "BART 200 trees")
  colours <- c("darkorange", "darkorchid", "steelblue")
  labels <- c(seconds = "Fit and prediction time (seconds)",
              ess_per_second = "Mean bulk probability ESS / second")
  for (metric in names(labels)) {
    values <- lapply(models, function(model) results[[metric]][results$model == model])
    names(values) <- display_models
    boxplot(values, col = colours, ylab = labels[[metric]])
  }
}

efficiency_results <- efficiency_data(simulation_results)
save_simulation_plot("Correlated_latent_variables_efficiency",
                     plot_efficiency(efficiency_results))

average_scores <- aggregate(
  cbind(balanced_accuracy, macro_f1, log_loss, brier, mspe) ~ model,
  data = simulation_scores, FUN = mean
)
average_efficiency <- aggregate(
  cbind(seconds, mean_ess, ess_per_second) ~ model,
  data = efficiency_results, FUN = mean
)
cat("\nAverage predictive metrics across replications:\n")
print(average_scores, row.names = FALSE)
cat("\nAverage computational metrics across replications:\n")
print(average_efficiency, row.names = FALSE)
