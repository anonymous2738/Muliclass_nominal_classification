script <- parse(file.path("..", "Non_linear_interaction_simple.R"))
simulation <- new.env(parent = globalenv())
for (name in c("reliability_data", "plot_reliability")) {
  expression <- Filter(function(expr) {
    is.call(expr) && identical(expr[[1L]], as.name("<-")) &&
      identical(expr[[2L]], as.name(name))
  }, as.list(script))
  stopifnot(length(expression) == 1L)
  eval(expression[[1L]], simulation)
}

test_that("reliability bins compare class probabilities with observed frequencies", {
  truth <- factor(c("A", "B", "A", "B"), levels = c("A", "B"))
  probabilities <- cbind(B = c(1, 0.8, 0.5, 0),
                         A = c(0, 0.2, 0.5, 1))
  actual <- simulation$reliability_data(probabilities, truth, bins = 2L)
  expect_equal(actual$class, c("A", "A", "B", "B"))
  expect_equal(actual$bin, c(1, 2, 1, 2))
  expect_equal(actual$predicted, c(0.1, 0.75, 0, 0.7666667), tolerance = 1e-6)
  expect_equal(actual$observed, c(0.5, 0.5, 1, 1 / 3))
  expect_equal(actual$n, c(2L, 2L, 1L, 3L))
  expect_error(simulation$reliability_data(probabilities[, 1, drop = FALSE], truth),
               "Probabilities must match")
  expect_error(simulation$reliability_data(probabilities, truth, bins = 0),
               "bins must")
})

test_that("plotting returns both sets of binned curves", {
  truth <- factor(c("A", "B"), levels = c("A", "B"))
  probabilities <- rbind(c(A = 0.8, B = 0.2), c(A = 0.3, B = 0.7))
  path <- tempfile(fileext = ".pdf")
  grDevices::pdf(path)
  on.exit({ grDevices::dev.off(); unlink(path) }, add = TRUE)
  curves <- simulation$plot_reliability(
    list(Thiessen = probabilities, BART = probabilities), truth
  )
  expect_named(curves, c("Thiessen", "BART"))
  expect_equal(curves$Thiessen, curves$BART)
})
