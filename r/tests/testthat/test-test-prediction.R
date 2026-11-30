test_that("streamed probit predictions agree with saved posterior draws", {
  x <- as.matrix(iris[1:100, 1:4])
  y <- droplevels(iris$Species[1:100])
  test <- x[c(1, 25, 55, 80), , drop = FALSE]
  control <- thiessen_control(
    outcome = probit_outcome(), tessellations = 4,
    general_params = general_params(burn_in = 3, draws = 8, thinning = 2)
  )
  full <- thiessen(x, y, control, seed = 12, chains = 1)
  compact <- thiessen(x, y, control, seed = 12, chains = 1, x_test = test)
  expect_s3_class(compact, "thiessen_test_fit")
  expect_equal(predict(compact), predict(full, newdata = test), tolerance = 1e-14)
  expect_identical(compact$n_draws, 8L)
  expect_null(compact$state)
  expect_equal(predict(unserialize(serialize(compact, NULL))), predict(compact))
  expect_lt(length(serialize(compact, NULL)), length(serialize(full, NULL)))
  expect_error(predict(compact, newdata = test), "only for")
  expect_error(predict(compact, type = "draws"), "only supports")
})

test_that("categorical streaming agrees with saved draws and preserves labels", {
  skip_if_not(core_experimental())
  x <- as.matrix(iris[, 1:4])
  y <- iris$Species
  test <- x[c(1, 51, 101), , drop = FALSE]
  control <- thiessen_control(
    outcome = categorical_outcome(categories = 3), tessellations = 4,
    general_params = general_params(
      burn_in = 3, draws = 8, categorical_prediction_sims = 48
    )
  )
  full <- thiessen(x, y, control, seed = 17, chains = 1)
  compact <- thiessen(x, y, control, seed = 17, chains = 1, x_test = test)
  expect_equal(predict(compact), predict(full, test, type = "probs"), tolerance = 1e-14)
  expect_identical(colnames(predict(compact)), levels(y))
  expect_equal(rowSums(predict(compact)), rep(1, nrow(test)))
  expect_error(predict(compact, type = "mean"), "only supports")
  first <- thiessen(x, y, control, seed = 17, chains = 2, threads = 1, x_test = test)
  second <- thiessen(x, y, control, seed = 17, chains = 2, threads = 2, x_test = test)
  expect_identical(predict(first), predict(second))
  expect_identical(first$n_draws, 16L)
})

test_that("categorical prediction simulation count controls Monte Carlo resolution", {
  skip_if_not(core_experimental())
  x <- as.matrix(iris[, 1:4])
  y <- iris$Species
  test <- x[c(1, 51, 101), , drop = FALSE]
  fit <- thiessen(
    x, y,
    thiessen_control(
      outcome = categorical_outcome(categories = 3), tessellations = 4,
      general_params = general_params(
        burn_in = 2, draws = 5, categorical_prediction_sims = 1
      )
    ),
    seed = 28, chains = 1, x_test = test
  )

  probabilities <- predict(fit)
  expect_equal(
    probabilities * fit$n_draws,
    round(probabilities * fit$n_draws),
    tolerance = 1e-14
  )
})

test_that("categorical streaming agrees with saved predictions for many classes", {
  skip_if_not(core_experimental())
  set.seed(482)
  x <- matrix(runif(1200), ncol = 5)
  test <- x[c(1, 21, 41, 61), , drop = FALSE]
  for (classes in c(3L, 8L, 15L, 30L)) {
    y <- factor(rep(seq_len(classes), length.out = nrow(x)))
    control <- thiessen_control(
      outcome = categorical_outcome(categories = classes), tessellations = 6,
      general_params = general_params(burn_in = 3, draws = 8)
    )
    full <- thiessen(x, y, control, seed = 41, chains = 1)
    compact <- thiessen(x, y, control, seed = 41, chains = 1, x_test = test)
    expect_equal(predict(compact), predict(full, test, type = "probs"),
                 tolerance = 1e-14, info = paste(classes, "classes"))
  }
})

test_that("categorical prediction supports mixed distance metrics", {
  skip_if_not(core_experimental())
  x <- cbind(category = rep(0:2, 20), numeric = seq(0, 1, length.out = 60))
  y <- factor(rep(1:3, length.out = nrow(x)))
  test <- x[c(1, 21, 41), , drop = FALSE]
  control <- thiessen_control(
    outcome = categorical_outcome(categories = 3),
    mean_params = term_params(
      tessellations = 6,
      geometry = geometry_params(metric = c("categorical", "euclidean"))
    ),
    general_params = general_params(burn_in = 3, draws = 8)
  )
  full <- thiessen(x, y, control, seed = 41, chains = 1)
  compact <- thiessen(x, y, control, seed = 41, chains = 1, x_test = test)
  expect_equal(predict(compact), predict(full, test, type = "probs"),
               tolerance = 1e-14)
})

test_that("compact output does not grow with retained draw count", {
  x <- as.matrix(iris[1:100, 1:4])
  y <- droplevels(iris$Species[1:100])
  fit <- function(draws) thiessen(
    x, y, thiessen_control(
      outcome = probit_outcome(), tessellations = 10,
      general_params = general_params(burn_in = 1, draws = draws)
    ),
    seed = 1, chains = 1, x_test = x[1:3, , drop = FALSE]
  )
  expect_identical(length(serialize(fit(2), NULL)), length(serialize(fit(40), NULL)))
})

test_that("streaming supports multiple chains and molded test data", {
  frame <- data.frame(y = droplevels(iris$Species[1:100]), iris[1:100, 1:4])
  test <- frame[c(1, 51), -1, drop = FALSE]
  control <- thiessen_control(
    outcome = probit_outcome(), tessellations = 4,
    general_params = general_params(burn_in = 2, draws = 8)
  )
  full <- suppressWarnings(thiessen(y ~ ., frame, control, seed = 3, chains = 2))
  compact <- thiessen(y ~ ., frame, control, seed = 3, chains = 2, x_test = test)
  expect_equal(predict(compact), predict(full, test), tolerance = 1e-14)
  expect_identical(compact$n_draws, 16L)
  expect_null(compact$convergence)
  by_frame <- thiessen(frame[-1], frame$y, control, seed = 3, chains = 1,
                       x_test = test)
  by_formula <- thiessen(y ~ ., frame, control, seed = 3, chains = 1,
                         x_test = test)
  expect_equal(predict(by_frame), predict(by_formula))
})

test_that("streaming rejects unsupported outcomes and invalid test data", {
  x <- as.matrix(iris[1:100, 1:4])
  y <- droplevels(iris$Species[1:100])
  control <- thiessen_control(
    outcome = probit_outcome(), tessellations = 3,
    general_params = general_params(burn_in = 1, draws = 2)
  )
  expect_error(thiessen(x, iris$Sepal.Length[1:100], x_test = x, chains = 1),
               "only for probit and categorical")
  expect_error(thiessen(x, y, control, x_test = x[, 1:2], chains = 1),
               class = "thiessen_error")
  bad <- x[1:2, , drop = FALSE]
  bad[1, 1] <- Inf
  expect_error(thiessen(x, y, control, x_test = bad, chains = 1),
               class = "thiessen_error")
  expect_error(thiessen(x, y, control, x_test = x[FALSE, , drop = FALSE], chains = 1),
               "at least one row")
})
