test_that("categorical probability draws reproduce posterior mean probabilities", {
  skip_if_not(core_experimental())
  set.seed(19)
  x <- matrix(rnorm(120), 30, 4)
  y <- factor(rep(c("a", "b", "c"), 10))
  control <- thiessen_control(
    outcome = categorical_outcome(categories = 3L),
    mean_params = term_params(tessellations = 2L),
    general_params = general_params(burn_in = 1L, draws = 3L)
  )
  fit <- suppressWarnings(thiessen(x, y, control, chains = 2L, threads = 2L,
                                   seed = 42L))
  draws <- predict(fit, x[1:5, , drop = FALSE], type = "prob_draws")
  mean <- predict(fit, x[1:5, , drop = FALSE], type = "probs")
  expect_identical(dim(draws), c(6L, 5L, 3L))
  expect_identical(dimnames(draws)[[3L]], levels(y))
  expect_equal(apply(draws, c(2L, 3L), mean), mean, tolerance = 1e-12)
  expect_equal(unname(apply(draws, c(1L, 2L), sum)), matrix(1, 6, 5))
  expect_true(all(draws >= 0 & draws <= 1))
  expect_equal(draws, predict(fit, x[1:5, , drop = FALSE],
                              type = "prob_draws", threads = 1L))
})
