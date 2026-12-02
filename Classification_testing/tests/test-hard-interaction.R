script <- parse(file.path("..", "Non_linear_interation_hard.R"))
simulation <- new.env(parent = globalenv())
for (name in c("interaction_signal", "interaction_probabilities", "sim_interaction")) {
  expression <- Filter(function(expr) {
    is.call(expr) && identical(expr[[1L]], as.name("<-")) &&
      identical(expr[[2L]], as.name(name))
  }, as.list(script))
  stopifnot(length(expression) == 1L)
  eval(expression[[1L]], simulation)
}

test_that("the six-variable functions generate the specified probabilities", {
  set.seed(42)
  result <- simulation$sim_interaction(200L, 7L, gamma = 1.7,
                                       alpha = c(0.5, -0.3, 0.2))
  set.seed(42)
  x <- matrix(runif(200L * 7L), nrow = 200L)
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
      2 * (x[, 3L] - 0.5) * (x[, 5L] - 0.5)
  )
  weights <- exp(sweep(1.7 * f, 2L, c(0.5, -0.3, 0.2), "+"))
  expected <- weights / rowSums(weights)
  expect_identical(result$X, x)
  expect_equal(unname(result$probabilities), expected)
  expect_equal(rowSums(result$probabilities), rep(1, 200L))
  expect_identical(as.integer(result$Y),
                   1L + (u > expected[, 1L]) +
                     (u > expected[, 1L] + expected[, 2L]))
  x[, 7L] <- 1 - x[, 7L]
  expect_equal(unname(simulation$interaction_probabilities(
    x, c(0.5, -0.3, 0.2), 1.7
  )), expected)
  expect_error(simulation$sim_interaction(1L, 5L), "at least 6")
  expect_error(simulation$interaction_probabilities(matrix(0, 1, 5), c(0, 0, 0)),
               "Valid predictors")
})

test_that("default intercepts balance the six-dimensional predictor distribution", {
  set.seed(91)
  data <- simulation$sim_interaction(100000L, 6L)
  expect_lt(max(abs(colMeans(data$probabilities) - 1 / 3)), 0.004)
  expect_lt(max(abs(as.numeric(prop.table(table(data$Y))) - 1 / 3)), 0.006)
  set.seed(92)
  another <- simulation$sim_interaction(2L, 6L)
  expect_identical(data$alpha, another$alpha)
})

test_that("requested imbalance is calibrated across the predictor distribution", {
  target <- c(0.90, 0.08, 0.02)
  calibrated <- simulation$sim_interaction(
    1L, 6L, target_proportions = target
  )
  set.seed(93)
  data <- simulation$sim_interaction(
    30000L, 6L, alpha = calibrated$alpha
  )
  expect_lt(max(abs(colMeans(data$probabilities) - target)), 0.004)
})
