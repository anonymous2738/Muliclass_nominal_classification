script <- parse(file.path("..", "Non_linear_interaction_5_classes.R"))
simulation <- new.env(parent = globalenv())
for (name in c("interaction_signal", "interaction_probabilities", "sim_interaction")) {
  expression <- Filter(function(expr) {
    is.call(expr) && identical(expr[[1L]], as.name("<-")) &&
      identical(expr[[2L]], as.name(name))
  }, as.list(script))
  stopifnot(length(expression) == 1L)
  eval(expression[[1L]], simulation)
}

test_that("five-class interactions use the specified eight predictors", {
  set.seed(42)
  result <- simulation$sim_interaction(200L, 9L, gamma = 1.7,
                                       alpha = c(0.5, -0.3, 0.2, 0.1, -0.2))
  set.seed(42)
  x <- matrix(runif(200L * 9L), nrow = 200L)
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
      2 * (x[, 3L] - 0.5) * (x[, 6L] - 0.5)
  )
  alpha <- c(0.5, -0.3, 0.2, 0.1, -0.2)
  weights <- exp(sweep(1.7 * f, 2L, alpha, "+"))
  expected <- weights / rowSums(weights)
  expect_identical(result$X, x)
  expect_equal(unname(result$probabilities), expected)
  expect_equal(rowSums(result$probabilities), rep(1, nrow(x)))
  expect_identical(colnames(result$probabilities), paste0("Class_", 1:5))
  expect_equal(as.integer(result$Y),
               as.integer(rowSums(outer(u, rep(1, 5L)) >
                                    t(apply(expected, 1L, cumsum))) + 1L))
  x[, 9L] <- 1 - x[, 9L]
  expect_equal(unname(simulation$interaction_probabilities(x, alpha, 1.7)),
               expected)
})

test_that("default calibration balances marginal five-class proportions", {
  set.seed(91)
  data <- simulation$sim_interaction(100000L, 8L)
  expect_lt(max(abs(colMeans(data$probabilities) - 0.2)), 0.006)
  expect_lt(max(abs(as.numeric(prop.table(table(data$Y))) - 0.2)), 0.01)
  set.seed(92)
  another <- simulation$sim_interaction(2L, 8L)
  expect_identical(data$alpha, another$alpha)
  expect_error(simulation$sim_interaction(1L, 7L), "at least 8")
  expect_error(simulation$interaction_probabilities(matrix(0, 1, 7), rep(0, 5)),
               "Valid predictors")
  expect_error(simulation$sim_interaction(1L, 8L, alpha = rep(0, 3)),
               "five finite numbers")
})
