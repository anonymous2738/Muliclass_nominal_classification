script <- parse(file.path("..", "Correlated_latent_variables_simulation.R"))
simulation <- new.env(parent = globalenv())
for (name in c(
  "interaction_signal", "interaction_signal_center",
  "latent_contrast_matrix", "latent_error_covariance",
  "latent_probabilities_from_signal", "interaction_calibration_cache",
  "calibrate_interaction_intercepts"
)) {
  assignments <- Filter(function(expr) {
    is.call(expr) && identical(expr[[1L]], as.name("<-")) &&
      identical(expr[[2L]], as.name(name))
  }, as.list(script))
  stopifnot(length(assignments) >= 1L)
  for (assignment in assignments) eval(assignment, simulation)
}

test_that("correlated-latent intercepts calibrate requested prevalence", {
  target <- c(0.90, 0.08, 0.02)
  alpha <- simulation$calibrate_interaction_intercepts("correlated", target)
  grid <- (seq_len(40L) - 0.5) / 40
  points <- expand.grid(x1 = grid, x2 = grid)
  reference <- sweep(
    simulation$interaction_signal(points$x1, points$x2), 2L,
    simulation$interaction_signal_center, "-"
  )
  probabilities <- simulation$latent_probabilities_from_signal(
    sweep(reference, 2L, alpha, "+"), "correlated", 256L
  )
  expect_lt(max(abs(colMeans(probabilities) - target)), 1e-5)
})
