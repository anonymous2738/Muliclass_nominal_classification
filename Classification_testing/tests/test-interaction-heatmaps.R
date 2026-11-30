script <- parse(file.path("..", "Non_linear_interaction_simple.R"))
simulation <- new.env(parent = globalenv())
for (name in c("interaction_signal", "interaction_probabilities", "sim_interaction",
               "thiessen_probability_surface", "true_probability_surface",
               "bart_grid_probabilities", "bart_probability_surface",
               "plot_probability_heatmaps")) {
  expression <- Filter(function(expr) {
    is.call(expr) && identical(expr[[1L]], as.name("<-")) &&
      identical(expr[[2L]], as.name(name))
  }, as.list(script))
  stopifnot(length(expression) == 1L)
  eval(expression[[1L]], simulation)
}

test_that("surface fixes nuisance predictors and aligns classes and test labels", {
  simulation$predict <- function(object, newdata, type) {
    object$grid <- newdata
    cbind(C = 0.2, A = 0.5 * (1 - newdata[, 1L]),
          B = 0.3 + 0.5 * newdata[, 1L])
  }
  on.exit(rm("predict", envir = simulation), add = TRUE)
  fit <- new.env()
  x <- rbind(c(0.1, 0.3, 0.8), c(0.9, 0.7, 0.2))
  y <- factor(c("A", "C"), levels = c("A", "B", "C"))
  surface <- simulation$thiessen_probability_surface(fit, x, y, grid_size = 3L)
  expect_equal(fit$grid[, 1L], rep(c(0, 0.5, 1), 3L))
  expect_equal(fit$grid[, 2L], rep(c(0, 0.5, 1), each = 3L))
  expect_equal(fit$grid[, 3L], rep(0.5, 9L))
  expect_identical(colnames(surface$probability), levels(y))
  expect_equal(surface$x, x[, 1:2])
  expect_identical(surface$y, y)
  expect_error(simulation$thiessen_probability_surface(fit, x, y, 1L), "grid_size")

})

test_that("true surfaces use the simulated intercepts and signal strength", {
  set.seed(45)
  data <- simulation$sim_interaction(20L, 3L, gamma = 1.8,
                                     alpha = c(0.2, -0.5, 0.1))
  surface <- simulation$true_probability_surface(data, grid_size = 3L)
  grid <- as.matrix(expand.grid(x1 = c(0, 0.5, 1), x2 = c(0, 0.5, 1)))
  f <- cbind(3 * sin(pi * grid[, 1L] * grid[, 2L]),
             3 * (grid[, 1L] - 0.5) * (grid[, 2L] - 0.5),
             2 * cos(pi * (grid[, 1L] + grid[, 2L])))
  weights <- exp(sweep(1.8 * f, 2L, data$alpha, "+"))
  expect_equal(unname(surface$probability), unname(weights / rowSums(weights)))
  expect_equal(simulation$interaction_probabilities(data$X, data$alpha, data$gamma),
               data$probabilities)
  expect_identical(surface$y, data$Y)
  path <- tempfile(fileext = ".pdf")
  grDevices::pdf(path, width = 10, height = 9)
  on.exit({ grDevices::dev.off(); unlink(path) }, add = TRUE)
  expect_silent(simulation$plot_probability_heatmaps(
    list(True = surface, Thiessen = surface, BART = surface)
  ))
  expect_error(simulation$plot_probability_heatmaps(list(True = surface)),
               "True, Thiessen and BART")
})

test_that("BART tree predictions reproduce held-out probabilities", {
  skip_if_not_installed("BART")
  set.seed(122)
  x <- cbind(matrix(runif(100L * 3L), ncol = 3L), 1)
  y <- factor(rep(1:3, length.out = 100L), levels = 1:3,
              labels = paste0("Class_", 1:3))
  grid <- matrix(runif(12L * 4L), ncol = 4L)
  invisible(capture.output(fit <- BART::mbart(
    x, as.integer(y), grid, ntree = 3L, nskip = 2L, ndpost = 10L, keepevery = 1L
  )))
  invisible(capture.output(actual <- simulation$bart_grid_probabilities(
    fit, grid, levels(y)
  )))
  expected <- matrix(fit$prob.test.mean, nrow = nrow(grid), byrow = TRUE,
                     dimnames = list(NULL, levels(y)))
  expect_equal(actual, expected, tolerance = 1e-8)
  invisible(capture.output(surface <- simulation$bart_probability_surface(
    fit, grid, y[seq_len(nrow(grid))], seq(0, 1, length.out = 3L)
  )))
  expect_equal(dim(surface$probability), c(9L, 3L))
  expect_equal(rowSums(surface$probability), rep(1, 9L))
})
