script <- parse(file.path("..", "Non_linear_interaction_latent_gaussian.R"))
simulation <- new.env(parent = globalenv())
for (name in c(
  "latent_gaussian_config", "interaction_signal", "interaction_signal_center",
  "latent_contrast_matrix", "latent_error_covariance",
  "latent_probabilities_from_signal", "interaction_probabilities",
  "latent_intercept_cache", "calibrate_latent_intercepts",
  "simulate_latent_gaussian", "multiclass_scores",
  "plot_latent_gaussian_metric_group",
  "plot_latent_gaussian_accuracy_scores",
  "plot_latent_gaussian_probability_scores",
  "plot_latent_gaussian_probabilities",
  "plot_latent_gaussian_calibration"
)) {
  expression <- Filter(function(expr) {
    is.call(expr) && identical(expr[[1L]], as.name("<-")) &&
      identical(expr[[2L]], as.name(name))
  }, as.list(script))
  stopifnot(length(expression) >= 1L)
  for (assignment in expression) eval(assignment, simulation)
}

test_that("latent Gaussian simulation uses the requested correlations", {
  expect_equal(simulation$latent_gaussian_config$correlations, 0.5)
  for (rho in simulation$latent_gaussian_config$correlations) {
    alpha <- c(0.2, -0.3, 0)
    set.seed(91)
    actual <- simulation$simulate_latent_gaussian(
      40L, 4L, rho, alpha = alpha
    )

    set.seed(91)
    x <- matrix(runif(40L * 4L), nrow = 40L, ncol = 4L)
    probability <- simulation$interaction_probabilities(x, alpha, rho)
    eta <- matrix(rnorm(40L * 2L), nrow = 40L, ncol = 2L) %*%
      chol(simulation$latent_error_covariance(rho))
    error <- eta %*% t(simulation$latent_contrast_matrix)
    centered <- sweep(
      simulation$interaction_signal(x[, 1L], x[, 2L]), 2L,
      simulation$interaction_signal_center, "-"
    )
    utilities <- sweep(centered, 2L, alpha, "+") + error

    expect_equal(unname(actual$X), x)
    expect_equal(actual$probabilities, probability)
    expect_identical(as.integer(actual$Y),
                     max.col(utilities, ties.method = "first"))
    expect_identical(actual$rho, rho)
    expect_equal(actual$covariance,
                 simulation$latent_error_covariance(rho))
    expect_equal(rowSums(actual$probabilities), rep(1, 40L))
  }
  expect_error(simulation$latent_error_covariance(1.5), "correlation")
})

test_that("class scores include macro-F1 and probability MSPE", {
  truth <- factor(c("Class_1", "Class_2", "Class_3"),
                  levels = paste0("Class_", 1:3))
  probability <- diag(3L)
  dimnames(probability) <- list(NULL, levels(truth))
  scores <- simulation$multiclass_scores(probability, truth, probability)
  expect_equal(unname(scores["accuracy"]), 1)
  expect_equal(unname(scores["macro_f1"]), 1)
  expect_equal(unname(scores["log_loss"]), -log(1))
  expect_equal(unname(scores["brier"]), 0)
  expect_equal(unname(scores["mspe"]), 0)
  expect_equal(unname(scores[paste0("mspe_class_", 1:3)]), c(0, 0, 0))

  imbalanced_truth <- factor(
    c("Class_1", "Class_1", "Class_1", "Class_2", "Class_2", "Class_3"),
    levels = paste0("Class_", 1:3)
  )
  predicted <- c("Class_1", "Class_1", "Class_2", "Class_2", "Class_2", "Class_2")
  imbalanced_probability <- matrix(
    0.01, nrow = length(predicted), ncol = 3L,
    dimnames = list(NULL, levels(imbalanced_truth))
  )
  imbalanced_probability[
    cbind(seq_along(predicted), match(predicted, levels(imbalanced_truth)))
  ] <- 0.98
  oracle <- matrix(1 / 3, nrow = length(predicted), ncol = 3L,
                   dimnames = dimnames(imbalanced_probability))
  imbalanced_scores <- simulation$multiclass_scores(
    imbalanced_probability, imbalanced_truth, oracle
  )
  expect_equal(
    unname(imbalanced_scores["macro_f1"]),
    (4 / 5 + 4 / 6) / 3
  )
})

test_that("latent Gaussian intercepts target the requested marginal prevalence", {
  target <- c(0.90, 0.08, 0.02)
  alpha <- simulation$calibrate_latent_intercepts(0.5, target)
  grid <- (seq_len(40L) - 0.5) / 40
  points <- expand.grid(x1 = grid, x2 = grid)
  reference <- sweep(
    simulation$interaction_signal(points$x1, points$x2), 2L,
    simulation$interaction_signal_center, "-"
  )
  probabilities <- simulation$latent_probabilities_from_signal(
    sweep(reference, 2L, alpha, "+"), 0.5, 256L
  )
  expect_lt(max(abs(colMeans(probabilities) - target)), 1e-5)
})

test_that("correlation comparison plots render in their metric groups", {
  scores <- expand.grid(
    replicate = 1:3,
    rho = 0.5,
    model = c("AddiVortes", "BART", "BARTisan"),
    KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE
  )
  scores$accuracy <- runif(nrow(scores), 0.4, 0.9)
  scores$macro_f1 <- runif(nrow(scores), 0.4, 0.9)
  scores$log_loss <- runif(nrow(scores), 0.5, 1.5)
  scores$brier <- runif(nrow(scores), 0.2, 0.8)
  scores$mspe <- runif(nrow(scores), 0.01, 0.1)
  predictions <- expand.grid(
    observation = 1:20,
    rho = 0.5,
    model = c("AddiVortes", "BART", "BARTisan"),
    KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE
  )
  predictions$truth_probability <- runif(nrow(predictions))
  predictions$predicted_probability <- runif(nrow(predictions))
  predictions$confidence <- runif(nrow(predictions))
  predictions$correct <- predictions$confidence > 0.5

  path <- tempfile(fileext = ".pdf")
  grDevices::pdf(path, width = 12, height = 8)
  on.exit({ grDevices::dev.off(); unlink(path) }, add = TRUE)
  expect_silent(simulation$plot_latent_gaussian_accuracy_scores(scores))
  expect_silent(simulation$plot_latent_gaussian_probability_scores(scores))
  expect_silent(simulation$plot_latent_gaussian_probabilities(predictions))
  expect_silent(simulation$plot_latent_gaussian_calibration(predictions))
})
