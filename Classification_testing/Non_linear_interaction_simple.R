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

interaction_probabilities <- function(x, alpha, gamma = 1) {
  if (!is.matrix(x) || !is.numeric(x) || ncol(x) < 2L ||
      any(!is.finite(x[, 1:2, drop = FALSE])) ||
      !is.numeric(alpha) || length(alpha) != 3L || any(!is.finite(alpha)) ||
      !is.numeric(gamma) || length(gamma) != 1L || !is.finite(gamma) || gamma <= 0) {
    stop("Valid predictors, three intercepts and a positive gamma are required.")
  }
  logits <- sweep(gamma * interaction_signal(x[, 1L], x[, 2L]), 2L, alpha, "+")
  if (any(!is.finite(logits))) stop("Non-finite class logits.")
  weights <- exp(logits - apply(logits, 1L, max))
  result <- weights / rowSums(weights)
  colnames(result) <- paste0("Class_", 1:3)
  result
}

sim_interaction <- function(N, P, gamma = 1, alpha = NULL,
                            target_proportions = rep(1 / 3, 3L)) {
  if (length(N) != 1L || !is.numeric(N) || !is.finite(N) ||
      N < 1 || N != floor(N) ||
      length(P) != 1L || !is.numeric(P) || !is.finite(P) ||
      P < 2 || P != floor(P)) {
    stop("N must be a positive integer and P must be an integer of at least 2.")
  }
  if (length(gamma) != 1L || !is.numeric(gamma) ||
      !is.finite(gamma) || gamma <= 0) {
    stop("gamma must be a finite positive number.")
  }
  if (!is.null(alpha) &&
      (!is.numeric(alpha) || length(alpha) != 3L || any(!is.finite(alpha)))) {
    stop("alpha must be NULL or a vector of three finite numbers.")
  }
  if (!is.numeric(target_proportions) || length(target_proportions) != 3L ||
      any(!is.finite(target_proportions)) || any(target_proportions <= 0) ||
      abs(sum(target_proportions) - 1) > 1e-8) {
    stop("target_proportions must contain three positive values summing to one.")
  }

  probabilities <- function(logits) {
    if (any(!is.finite(logits))) stop("Non-finite class logits.")
    weights <- exp(logits - apply(logits, 1L, max))
    weights / rowSums(weights)
  }

  if (is.null(alpha)) {
    # Calibrate against the predictor distribution, not the sampled dataset.
    grid <- (seq_len(100L) - 0.5) / 100
    points <- expand.grid(x1 = grid, x2 = grid)
    reference <- gamma * interaction_signal(points$x1, points$x2)
    objective <- function(a) {
      logits <- sweep(reference, 2L, c(a, 0), "+")
      if (any(!is.finite(logits))) stop("Non-finite calibration logits.")
      maxima <- apply(logits, 1L, max)
      mean(maxima + log(rowSums(exp(logits - maxima)))) -
        sum(a * target_proportions[1:2])
    }
    gradient <- function(a) {
      colMeans(probabilities(sweep(reference, 2L, c(a, 0), "+")))[1:2] -
        target_proportions[1:2]
    }
    calibration <- optim(c(0, 0), objective, gradient, method = "BFGS",
                         control = list(reltol = 1e-12, maxit = 1000L))
    if (calibration$convergence != 0L ||
        max(abs(gradient(calibration$par))) > 1e-6) {
      stop("Could not calibrate the requested class proportions.")
    }
    alpha <- c(calibration$par, 0)
  }

  X <- matrix(runif(N * P), nrow = N, ncol = P)
  prob <- interaction_probabilities(X, alpha, gamma)
  u <- runif(N)
  Y <- factor(1L + (u > prob[, 1L]) + (u > prob[, 1L] + prob[, 2L]),
              levels = 1:3, labels = colnames(prob))
  list(X = X, Y = Y, probabilities = prob, alpha = alpha, gamma = gamma)
}

{
  set.seed(10012001)
  training_data <- sim_interaction(800, 10)
  test_data <- sim_interaction(5000, 10)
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
  ntree = 50, ndpost = 1000, nskip = 5000, keepevery = 1L
)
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
         ylab = "Observed class frequency")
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
       probability = interaction_probabilities(grid, data$alpha, data$gamma),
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
                nrow = 3L, byrow = TRUE), widths = c(1, 1, 1, 0.27))
  par(oma = c(1.8, 2, 0.4, 0), mgp = c(1.15, 0.3, 0), cex.axis = 0.75,
      mar = c(0.9, 0.9, 0.3, 0.3))
  models <- names(surfaces)
  for (i in seq_along(models)) {
    model <- models[i]
    surface <- surfaces[[model]]
    for (j in seq_along(classes)) {
      class <- classes[j]
      values <- matrix(surface$probability[, class],
                       nrow = length(axis_values), ncol = length(axis_values))
      image(axis_values, axis_values, values, col = colours, zlim = c(0, 1),
            xlab = "", ylab = "",
            xaxt = if (i == length(models)) "s" else "n",
            yaxt = if (j == 1L) "s" else "n",
            cex.lab = 0.9)
    }
  }
  mtext(expression(x[1]), side = 1, outer = TRUE, line = 0.55)
  mtext(expression(x[2]), side = 2, outer = TRUE, line = 0.55)
  par(mar = c(2.2, 0.1, 1, 2.2))
  plot.new()
  plot.window(xlim = c(0, 1), ylim = c(0, 1))
  breaks <- seq(0, 1, length.out = length(colours) + 1L)
  rect(0.3, breaks[-length(breaks)], 0.65, breaks[-1L],
       col = colours, border = NA)
  axis(4, at = seq(0, 1, 0.25), las = 1, hadj = -0.2)
}

thiessen_surface <- thiessen_probability_surface(
  Model_AddiVortes_rust_adaptive, X_test, test_data$Y
)
true_surface <- true_probability_surface(test_data)
bart_surface <- bart_probability_surface(Model_BART, X_test, test_data$Y,
                                         true_surface$axis)
save_simulation_plot("Non_linear_interaction_simple_probability_heatmaps",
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
       xlab = "Nominal credible level", ylab = "Empirical coverage")
  axis(1, at = nominal, labels = paste0(100 * nominal, "%"))
  abline(0, 1, lty = 2, col = "grey50")
  for (i in seq_along(curves)) {
    lines(curves[[i]]$nominal, curves[[i]]$coverage, type = "b",
          pch = 19, col = colours[i])
  }
  plot(NA, xlim = c(0.5, 1), ylim = c(0, 1), xaxt = "n",
       xlab = "Nominal credible level", ylab = "Average interval width")
  axis(1, at = nominal, labels = paste0(100 * nominal, "%"))
  for (i in seq_along(curves)) {
    lines(curves[[i]]$nominal, curves[[i]]$width, type = "b",
          pch = 19, col = colours[i])
  }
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
  colours <- c("darkorange", "darkorchid")
  old_par <- par(no.readonly = TRUE)
  on.exit(par(old_par), add = TRUE)
  par(mfrow = c(length(classes), 1L), mar = c(1, 2.5, 1, 0.5),
      oma = c(2.5, 2.5, 0.5, 0.5))
  for (class in classes) {
    class_rows <- intervals[intervals$class == class & intervals$model == models[1L], ]
    indices <- class_rows$observation[order(class_rows$truth, class_rows$observation)]
    plot(NA, xlim = c(0.5, length(indices) + 0.5), ylim = c(0, 1),
         xaxt = "n", xlab = "", ylab = "", main = class)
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
save_simulation_plot("Non_linear_interaction_simple_credible_intervals",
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

save_simulation_plot("Non_linear_interaction_simple_risk_coverage", {
plot(
  risk_av$coverage, risk_av$risk,
  type = "l", lwd = 2,
  col = "darkorange",
  xlim = c(0.1, 1),
  ylim = range(c(risk_av$risk, risk_bart$risk)),
  xlab = "Proportion of predictions retained",
  ylab = "Classification error",
  xaxt = "n"
)
axis(1, at = seq(0.1, 1, by = 0.1),
     labels = sprintf("%.1f", seq(0.1, 1, by = 0.1)))

lines(
  risk_bart$coverage, risk_bart$risk,
  lwd = 2, col = "darkorchid"
)
})
}

## Predicted vs true probabilities
{
plot_true_vs_estimated <- function(estimates, truth) {
  models <- c("Thiessen", "BART")
  colours <- c(Thiessen = "darkorange", BART = "darkorchid")
  old_par <- par(no.readonly = TRUE)
  on.exit(par(old_par), add = TRUE)
  par(mfrow = c(length(models), ncol(truth)))
  par(oma = c(1.8, 2.2, 0.3, 0.4), mar = c(1.2, 1.7, 0.25, 0.25),
      mgp = c(0.95, 0.18, 0), cex.axis = 0.8)
  for (i in seq_along(models)) {
    model <- models[i]
    estimated <- estimates[[model]][, colnames(truth), drop = FALSE]
    for (k in seq_len(ncol(truth))) {
      plot(
        truth[, k], estimated[, k],
        type = "n",
        pch = 16,
        col = adjustcolor(colours[[model]], alpha.f = 0.35),
        xlim = c(0, 1), ylim = c(0, 1),
        xaxs = "i", yaxs = "i",
        xlab = "",
        xaxt = if (i == 1L) "n" else "s",
        ylab = "",
        yaxt = if (k == 1L) "s" else "n"
      )
      abline(0, 1, lty = 2, col = "black")
      points(
        truth[, k], estimated[, k],
        pch = 16, col = adjustcolor(colours[[model]], alpha.f = 0.35)
      )
    }
  }
  mtext("True probability", side = 1, outer = TRUE, line = 0.6)
  mtext("Predicted probability", side = 2, outer = TRUE, line = 0.6)
}

save_simulation_plot("Non_linear_interaction_simple_true_vs_estimated",
  plot_true_vs_estimated(
  list(Thiessen = probabilities_thiessen, BART = probabilities_bart),
  test_data$probabilities
  )
)
}

## Independent simulation replicates, with both models fit to each dataset
{run_parallel_simulations <- function(n_runs, n_workers, n_train, n_test, n_predictors,
                                     control, bart_settings, alpha = NULL) {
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
  parallel::clusterExport(cluster, c("interaction_signal", "interaction_probabilities"),
                          envir = environment(sim_interaction))
  parallel::parLapply(
    cluster, seq_len(n_runs),
    function(i, n_train, n_test, n_predictors, control, bart_settings, alpha) {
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
      list(replicate = i, data_seed = data_seed, fit_seed = fit_seed,
           training = training, test = test, thiessen = fit_thiessen, bart = fit_bart,
           thiessen_draws = thiessen_draws,
           runtime = c(Thiessen = thiessen_time, BART = bart_time))
    },
    n_train = n_train, n_test = n_test, n_predictors = n_predictors,
    control = control, bart_settings = bart_settings, alpha = alpha
  )
}

simulation_results <- run_parallel_simulations(
  n_runs = 20L, n_workers = 20L,
  n_train = nrow(X_train), n_test = nrow(X_test), n_predictors = ncol(X_train),
  control = control_classification, bart_settings = bart_settings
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
    if (length(result$bart$prob.test.mean) != length(truth) * length(classes)) {
      stop("BART returned an unexpected number of class probabilities.")
    }
    bart_prob <- matrix(result$bart$prob.test.mean, nrow = length(truth),
                        byrow = TRUE, dimnames = list(NULL, levels(result$training$Y)))
    prevalence <- prop.table(table(result$training$Y))
    if (!setequal(names(prevalence), classes) || any(!is.finite(prevalence))) {
      stop("Training class frequencies must match the test class levels.")
    }
    prevalence_prob <- matrix(
      rep(as.numeric(prevalence[classes]), each = length(truth)),
      nrow = length(truth), dimnames = list(NULL, classes)
    )
    scores <- lapply(list(Thiessen = thiessen_prob, BART = bart_prob,
                          Prevalence = prevalence_prob),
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
  models <- c("Thiessen", "BART")
  display_models <- c("AddiVortes", "BART")
  for (metric in c("balanced_accuracy", "macro_f1")) {
    values <- lapply(models, function(model) scores[[metric]][scores$model == model])
    names(values) <- display_models
    upper <- min(1, max(0.05, max(unlist(values), na.rm = TRUE) * 1.15))
    boxplot(values, ylim = c(0, upper), col = c("darkorange", "darkorchid"),
            xlab = "",
            ylab = if (metric == "balanced_accuracy") "Balanced accuracy" else "Macro-F1")
  }
}
}
}
simulation_scores <- score_simulation_results(simulation_results)
save_simulation_plot("Non_linear_interaction_simple_classification_scores",
                     plot_classification_scores(simulation_scores))

plot_probability_scores <- function(scores) {
  old_par <- par(no.readonly = TRUE)
  on.exit(par(old_par), add = TRUE)
  par(mfrow = c(1, 3))
  models <- c("Thiessen", "BART")
  display_models <- c("AddiVortes", "BART")
  labels <- c(log_loss = "Log loss", brier = "Brier score", mspe = "MSPE")
  for (metric in names(labels)) {
    values <- lapply(models, function(model) scores[[metric]][scores$model == model])
    names(values) <- display_models
    boxplot(values, col = c("darkorange", "darkorchid"), xlab = "",
            ylab = labels[[metric]])
  }
}

save_simulation_plot("Non_linear_interaction_simple_probability_scores",
                     plot_probability_scores(simulation_scores))

imbalance_score_rows <- lapply(names(class_imbalance_settings), function(setting) {
  target <- class_imbalance_settings[[setting]]
  alpha <- sim_interaction(
    1L, ncol(X_train), target_proportions = target
  )$alpha
  runs <- run_parallel_simulations(
    n_runs = 20L, n_workers = 20L,
    n_train = nrow(X_train), n_test = nrow(X_test),
    n_predictors = ncol(X_train), control = control_classification,
    bart_settings = bart_settings, alpha = alpha
  )
  scores <- score_simulation_results(runs)
  scores <- scores[
    scores$model %in% c("Thiessen", "BART", "Prevalence"), , drop = FALSE
  ]
  scores$class_imbalance <- setting
  scores
})
imbalance_scores <- do.call(rbind, imbalance_score_rows)
save_simulation_plot(
  "Non_linear_interaction_simple_class_imbalance_accuracy",
  plot_class_imbalance_scores(imbalance_scores, "accuracy")
)
save_simulation_plot(
  "Non_linear_interaction_simple_class_imbalance_mspe",
  plot_class_imbalance_scores(imbalance_scores, "mspe")
)
save_simulation_plot(
  "Non_linear_interaction_simple_class_imbalance_mspe_by_class",
  plot_class_imbalance_mspe_by_class(imbalance_scores)
)

## Fit-and-test-prediction time and mean bulk ESS of test class probabilities.
efficiency_data <- function(results) {
  if (!requireNamespace("posterior", quietly = TRUE)) {
    stop("The posterior package is required to calculate effective sample size.")
  }
  do.call(rbind, lapply(results, function(result) {
    runtime <- result$runtime
    if (!is.numeric(runtime) || !all(c("Thiessen", "BART") %in% names(runtime)) ||
        any(!is.finite(runtime[c("Thiessen", "BART")])) ||
        any(runtime[c("Thiessen", "BART")] <= 0)) {
      stop("Positive runtimes are required; rerun the simulations with timing enabled.")
    }
    truth <- result$test$Y
    draws <- list(
      Thiessen = result$thiessen_draws,
      BART = bart_probability_draws(result$bart, length(truth),
                                    levels(result$training$Y))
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
  models <- c("Thiessen", "BART")
  display_models <- c("AddiVortes", "BART")
  labels <- c(seconds = "Fit and prediction time (seconds)",
              ess_per_second = "Mean bulk probability ESS / second")
  for (metric in names(labels)) {
    values <- lapply(models, function(model) results[[metric]][results$model == model])
    names(values) <- display_models
    boxplot(values, col = c("darkorange", "darkorchid"), xlab = "",
            ylab = labels[[metric]])
  }
}

efficiency_results <- efficiency_data(simulation_results)
save_simulation_plot("Non_linear_interaction_simple_efficiency",
                     plot_efficiency(efficiency_results))

average_scores <- aggregate(
  cbind(balanced_accuracy, macro_f1, log_loss, brier, mspe) ~ model,
  data = simulation_scores, FUN = mean
)
average_efficiency <- aggregate(
  cbind(seconds, mean_ess, ess_per_second) ~ model,
  data = efficiency_results, FUN = mean
)
runtime_extremes <- do.call(rbind, lapply(c("Thiessen", "BART"), function(model) {
  runtimes <- efficiency_results$seconds[efficiency_results$model == model]
  data.frame(
    model = if (model == "Thiessen") "AddiVortes" else model,
    shortest_seconds = min(runtimes),
    longest_seconds = max(runtimes)
  )
}))
cat("\nAverage predictive metrics across replications:\n")
print(average_scores, row.names = FALSE)
cat("\nAverage computational metrics across replications:\n")
print(average_efficiency, row.names = FALSE)
cat("\nShortest and longest per-run fit and prediction times (seconds):\n")
print(runtime_extremes, row.names = FALSE)
