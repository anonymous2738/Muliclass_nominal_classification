script <- parse(file.path("..", "Non_linear_interaction_simple.R"))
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
simulation <- new.env(parent = globalenv())
for (name in c("credible_interval_data", "plot_credible_intervals")) {
  expression <- find_assignment(script, name)
  stopifnot(length(expression) == 1L)
  eval(expression[[1L]], simulation)
}

test_that("intervals use 95 percent quantiles, means and the selected true values", {
  p <- array(rep(seq(0.1, 0.5, by = 0.1), 25L), dim = c(5L, 25L))
  draws <- array(0, dim = c(5L, 25L, 2L),
                 dimnames = list(NULL, NULL, c("A", "B")))
  draws[, , 1L] <- p
  draws[, , 2L] <- 1 - p
  truth <- cbind(B = seq(0.75, 0.51, length.out = 25L),
                 A = seq(0.25, 0.49, length.out = 25L))
  set.seed(42)
  indices <- sample.int(25L, 20L)
  result <- simulation$credible_interval_data(
    list(Thiessen = draws, BART = draws), truth, indices
  )
  expect_equal(nrow(result), 80L)
  expect_equal(length(unique(result$observation)), 20L)
  a <- result[result$model == "Thiessen" & result$class == "A", ]
  expect_equal(a$observation, indices)
  expect_equal(a$estimate, rep(0.3, 20L))
  expect_equal(a$lower, rep(0.11, 20L))
  expect_equal(a$upper, rep(0.49, 20L))
  expect_equal(a$truth, unname(truth[indices, "A"]))
  expect_error(simulation$credible_interval_data(
    list(Thiessen = draws, BART = draws), truth, c(1L, 1L)
  ), "distinct")
  path <- tempfile(fileext = ".pdf")
  grDevices::pdf(path, width = 10, height = 10)
  on.exit({ grDevices::dev.off(); unlink(path) }, add = TRUE)
  expect_silent(simulation$plot_credible_intervals(result))
})
