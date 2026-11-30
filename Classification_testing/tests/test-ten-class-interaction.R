script <- parse(file.path("..", "Non_linear_interation_10_classes.R"))
simulation <- new.env(parent = globalenv())
for (name in c("interaction_signal", "interaction_probabilities",
               "interaction_calibration_cache",
               "calibrate_interaction_intercepts", "sim_interaction")) {
  expression <- Filter(function(expr) {
    is.call(expr) && identical(expr[[1L]], as.name("<-")) &&
      identical(expr[[2L]], as.name(name))
  }, as.list(script))
  stopifnot(length(expression) == 1L)
  eval(expression[[1L]], simulation)
}

test_that("the ten class functions and categorical draws match the specification", {
  set.seed(42)
  alpha <- seq(-0.4, 0.5, length.out = 10L)
  result <- simulation$sim_interaction(200L, 13L, gamma = 1.7, alpha = alpha)
  set.seed(42)
  x <- matrix(runif(200L * 13L), nrow = 200L)
  u <- runif(200L)
  f <- cbind(
    3 * sin(pi * x[, 1L] * x[, 2L]) +
      2 * (x[, 3L] - 0.5) * (x[, 4L] - 0.5) +
      2 * sin(pi * x[, 5L] * x[, 6L]),
    3 * (x[, 1L] - 0.5) * (x[, 3L] - 0.5) +
      2 * cos(pi * (x[, 2L] + x[, 5L])) +
      2 * (x[, 4L] - 0.5) * (x[, 6L] - 0.5),
    2 * cos(pi * (x[, 1L] + x[, 4L])) +
      3 * sin(pi * x[, 2L] * x[, 6L]) +
      2 * (x[, 3L] - 0.5) * (x[, 5L] - 0.5),
    3 * sin(pi * x[, 3L] * x[, 7L]) +
      2 * cos(pi * (x[, 4L] + x[, 8L])) +
      2 * (x[, 1L] - 0.5) * (x[, 6L] - 0.5),
    3 * cos(pi * (x[, 5L] + x[, 7L])) +
      2 * sin(pi * x[, 2L] * x[, 8L]) +
      2 * (x[, 3L] - 0.5) * (x[, 6L] - 0.5),
    3 * sin(pi * x[, 7L] * x[, 9L]) +
      2 * (x[, 2L] - 0.5) * (x[, 10L] - 0.5) +
      2 * cos(pi * (x[, 4L] + x[, 6L])),
    3 * cos(pi * (x[, 8L] + x[, 11L])) +
      2 * sin(pi * x[, 1L] * x[, 9L]) +
      2 * (x[, 5L] - 0.5) * (x[, 10L] - 0.5),
    3 * sin(pi * x[, 6L] * x[, 12L]) +
      2 * (x[, 3L] - 0.5) * (x[, 9L] - 0.5) +
      2 * cos(pi * (x[, 7L] + x[, 10L])),
    3 * cos(pi * (x[, 2L] + x[, 12L])) +
      2 * sin(pi * x[, 4L] * x[, 11L]) +
      2 * (x[, 1L] - 0.5) * (x[, 8L] - 0.5),
    3 * sin(pi * x[, 10L] * x[, 11L]) +
      2 * cos(pi * (x[, 5L] + x[, 12L])) +
      2 * (x[, 7L] - 0.5) * (x[, 9L] - 0.5)
  )
  weights <- exp(sweep(1.7 * f, 2L, alpha, "+"))
  expected <- weights / rowSums(weights)
  expect_identical(result$X, x)
  expect_equal(unname(result$probabilities), expected)
  expect_equal(rowSums(result$probabilities), rep(1, nrow(x)))
  expect_identical(colnames(result$probabilities), paste0("Class_", 1:10))
  expected_class <- rowSums(outer(u, rep(1, 10L)) >
                              t(apply(expected, 1L, cumsum))) + 1L
  expect_equal(as.integer(result$Y), as.integer(expected_class))
  x[, 13L] <- 1 - x[, 13L]
  expect_equal(unname(simulation$interaction_probabilities(x, alpha, 1.7)),
               expected)
})

test_that("default calibration balances marginal ten-class proportions", {
  set.seed(91)
  data <- simulation$sim_interaction(100000L, 12L)
  expect_lt(max(abs(colMeans(data$probabilities) - 0.1)), 0.002)
  expect_lt(max(abs(as.numeric(prop.table(table(data$Y))) - 0.1)), 0.006)
  set.seed(92)
  another <- simulation$sim_interaction(2L, 12L)
  expect_identical(data$alpha, another$alpha)
  expect_error(simulation$sim_interaction(1L, 11L), "at least 12")
  expect_error(simulation$interaction_probabilities(matrix(0, 1, 11), rep(0, 10)),
               "Valid predictors")
  expect_error(simulation$sim_interaction(1L, 12L, alpha = rep(0, 5)),
               "ten finite numbers")
})
