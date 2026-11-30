script <- parse(file.path("..", "Non_linear_interaction_simple.R"))
simulation <- new.env(parent = globalenv())
for (name in c("bart_probability_draws", "coverage_data", "plot_coverage")) {
  expression <- Filter(function(expr) {
    is.call(expr) && identical(expr[[1L]], as.name("<-")) &&
      identical(expr[[2L]], as.name(name))
  }, as.list(script))
  stopifnot(length(expression) == 1L)
  eval(expression[[1L]], simulation)
}

test_that("BART interleaved probability draws map to observations and classes", {
  raw <- rbind(c(0.1, 0.9, 0.7, 0.3),
               c(0.2, 0.8, 0.6, 0.4))
  actual <- simulation$bart_probability_draws(list(prob.test = raw), 2L, c("A", "B"))
  expect_equal(dim(actual), c(2L, 2L, 2L))
  expect_equal(unname(actual[, 1L, "A"]), c(0.1, 0.2))
  expect_equal(unname(actual[, 2L, "B"]), c(0.3, 0.4))
  expect_error(simulation$bart_probability_draws(list(prob.test = raw), 3L, c("A", "B")),
               "unexpected")
})

test_that("coverage and width use central intervals against oracle probabilities", {
  raw <- rbind(c(0.1, 0.9, 0.7, 0.3),
               c(0.2, 0.8, 0.6, 0.4),
               c(0.3, 0.7, 0.5, 0.5),
               c(0.4, 0.6, 0.4, 0.6),
               c(0.5, 0.5, 0.3, 0.7))
  draws <- simulation$bart_probability_draws(list(prob.test = raw), 2L, c("A", "B"))
  truth <- rbind(c(B = 0.7, A = 0.3), c(B = 0.8, A = 0.2))
  actual <- simulation$coverage_data(draws, truth, nominal = c(0.5, 0.8))
  expect_equal(actual$coverage, c(0.5, 0.5))
  expect_equal(actual$width, c(0.2, 0.32))
  expect_error(simulation$coverage_data(draws, truth, nominal = 1), "nominal")
  expect_error(simulation$coverage_data(draws[, , 1L, drop = FALSE], truth),
               "Posterior draws")
  expect_error(simulation$coverage_data(matrix(0, 2, 2), truth),
               "Posterior draws")

  path <- tempfile(fileext = ".pdf")
  grDevices::pdf(path)
  on.exit({ grDevices::dev.off(); unlink(path) }, add = TRUE)
  curves <- simulation$plot_coverage(list(Thiessen = draws, BART = draws), truth)
  expect_named(curves, c("Thiessen", "BART"))
  expect_equal(curves$Thiessen$nominal, c(0.5, 0.8, 0.9, 0.95))
  expect_equal(curves$Thiessen, curves$BART)
})
