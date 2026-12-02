script <- parse(file.path("..", "Non_linear_interaction_simple.R"))
simulation <- new.env(parent = globalenv())
for (name in c("interaction_signal", "interaction_probabilities", "sim_interaction")) {
  generator <- Filter(function(expr) {
    is.call(expr) && identical(expr[[1L]], as.name("<-")) &&
      identical(expr[[2L]], as.name(name))
  }, as.list(script))
  stopifnot(length(generator) == 1L)
  eval(generator[[1L]], simulation)
}

test_that("interaction probabilities and categorical draws match the model", {
  set.seed(42)
  result <- simulation$sim_interaction(200L, 4L, gamma = 1.7,
                                       alpha = c(0.5, -0.3, 0.2))
  set.seed(42)
  x <- matrix(runif(200L * 4L), nrow = 200L)
  u <- runif(200L)
  f <- cbind(3 * sin(pi * x[, 1L] * x[, 2L]),
             3 * (x[, 1L] - 0.5) * (x[, 2L] - 0.5),
             2 * cos(pi * (x[, 1L] + x[, 2L])))
  weights <- exp(sweep(1.7 * f, 2L, c(0.5, -0.3, 0.2), "+"))
  expected <- weights / rowSums(weights)
  expect_identical(result$X, x)
  expect_equal(unname(result$probabilities), expected)
  expect_equal(rowSums(result$probabilities), rep(1, 200L))
  expect_identical(as.integer(result$Y),
                   1L + (u > expected[, 1L]) +
                     (u > expected[, 1L] + expected[, 2L]))
  expect_identical(levels(result$Y), paste0("Class_", 1:3))
})

test_that("default calibration balances marginal, not sample-specific, proportions", {
  set.seed(91)
  result <- simulation$sim_interaction(100000L, 2L)
  expect_lt(max(abs(colMeans(result$probabilities) - 1 / 3)), 0.004)
  expect_lt(max(abs(as.numeric(prop.table(table(result$Y))) - 1 / 3)), 0.006)
  set.seed(92)
  another <- simulation$sim_interaction(3L, 2L)
  expect_identical(result$alpha, another$alpha)
})

test_that("requested class proportions calibrate marginal probabilities", {
  target <- c(0.90, 0.08, 0.02)
  calibrated <- simulation$sim_interaction(
    1L, 2L, target_proportions = target
  )
  expect_lt(max(abs(colMeans(simulation$sim_interaction(
    30000L, 2L, alpha = calibrated$alpha
  )$probabilities) - target)), 0.004)
  expect_error(
    simulation$sim_interaction(1L, 2L, target_proportions = c(0.5, 0.3, 0.3)),
    "summing to one"
  )
})

test_that("invalid simulation parameters are rejected", {
  expect_error(simulation$sim_interaction(0, 2), "N must")
  expect_error(simulation$sim_interaction(1, 1), "P must")
  expect_error(simulation$sim_interaction(1, 2, gamma = 0), "gamma")
  expect_error(simulation$sim_interaction(1, 2, alpha = c(0, NA, 0)), "alpha")
})
