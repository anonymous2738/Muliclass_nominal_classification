script <- parse(file.path("..", "Non_linear_interation_hard.R"))
simulation <- new.env(parent = globalenv())
find_assignment <- function(expressions, name) {
  matches <- list()
  for (expr in as.list(expressions)) {
    if (is.call(expr) && identical(expr[[1L]], as.name("<-")) &&
        identical(expr[[2L]], as.name(name))) {
      matches <- c(matches, list(expr))
    } else if (is.call(expr) && identical(expr[[1L]], as.name("{"))) {
      matches <- c(matches, find_assignment(as.list(expr)[-1L], name))
    }
  }
  matches
}
for (name in c(
  "interaction_signal", "interaction_probabilities", "sim_interaction",
  "true_probability_surface", "thiessen_probability_surface",
  "bart_grid_probabilities", "bart_probability_surface",
  "plot_probability_heatmaps"
)) {
  expression <- find_assignment(script, name)
  stopifnot(length(expression) == 1L)
  eval(expression[[1L]], simulation)
}

test_that("hard-interaction heatmap surfaces vary two predictors and fix the rest", {
  data <- simulation$sim_interaction(
    20L, 8L, gamma = 1.4, alpha = c(0.2, -0.3, 0)
  )
  true <- simulation$true_probability_surface(data, grid_size = 3L)
  coordinates <- as.matrix(expand.grid(x1 = c(0, 0.5, 1),
                                       x2 = c(0, 0.5, 1)))
  grid <- matrix(0.5, nrow = 9L, ncol = 8L)
  grid[, 1:2] <- coordinates
  expect_equal(true$probability,
               simulation$interaction_probabilities(grid, data$alpha, data$gamma))
  expect_identical(true$y, data$Y)
  expect_error(simulation$true_probability_surface(data, grid_size = 1L),
               "grid_size")

  captured_grid <- NULL
  on.exit(rm("predict", envir = simulation), add = TRUE)
  simulation$predict <- function(object, newdata, type) {
    captured_grid <<- newdata
    cbind(Class_3 = rep(0.2, nrow(newdata)),
          Class_1 = rep(0.3, nrow(newdata)),
          Class_2 = rep(0.5, nrow(newdata)))
  }
  fitted_surface <- simulation$thiessen_probability_surface(
    list(), data$X, data$Y, true$axis
  )
  expect_equal(unname(captured_grid), unname(grid))
  expect_identical(colnames(fitted_surface$probability), levels(data$Y))
  expect_equal(unname(fitted_surface$probability[1L, ]), c(0.3, 0.5, 0.2))
})

test_that("hard-interaction heatmap plot renders and validates its surfaces", {
  data <- simulation$sim_interaction(
    20L, 8L, gamma = 1.4, alpha = c(0.2, -0.3, 0)
  )
  surface <- simulation$true_probability_surface(data, grid_size = 3L)
  surfaces <- list(True = surface, Thiessen = surface, BART = surface)
  path <- tempfile(fileext = ".pdf")
  grDevices::pdf(path, width = 10, height = 9)
  on.exit({ grDevices::dev.off(); unlink(path) }, add = TRUE)
  expect_silent(simulation$plot_probability_heatmaps(surfaces))
  expect_error(
    simulation$plot_probability_heatmaps(list(True = surface)),
    "True, Thiessen and BART"
  )
})

test_that("BART grid predictions match its stored class probabilities", {
  skip_if_not_installed("BART")
  set.seed(122)
  x <- cbind(matrix(runif(100L * 3L), ncol = 3L), 1)
  y <- factor(rep(1:3, length.out = 100L), levels = 1:3,
              labels = paste0("Class_", 1:3))
  grid <- matrix(runif(12L * 4L), ncol = 4L)
  invisible(capture.output(fit <- BART::mbart(
    x, as.integer(y), grid, ntree = 3L, nskip = 2L,
    ndpost = 10L, keepevery = 1L
  )))
  actual <- simulation$bart_grid_probabilities(fit, grid, levels(y))
  expected <- matrix(fit$prob.test.mean, nrow = nrow(grid), byrow = TRUE,
                     dimnames = list(NULL, levels(y)))
  expect_equal(actual, expected, tolerance = 1e-8)
})
