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
for (name in c("bart_probability_draws", "efficiency_data", "plot_efficiency")) {
  expression <- find_assignment(script, name)
  stopifnot(length(expression) == 1L)
  eval(expression[[1L]], simulation)
}

test_that("ESS per second uses per-class probability draws and model runtime", {
  skip_if_not_installed("posterior")
  set.seed(6)
  a <- matrix(runif(100L * 3L, 0.1, 0.9), nrow = 100L)
  draws <- array(0, dim = c(100L, 3L, 2L))
  draws[, , 1L] <- a
  draws[, , 2L] <- 1 - a
  raw <- matrix(aperm(draws, c(1L, 3L, 2L)), nrow = 100L)
  result <- list(replicate = 1L, runtime = c(Thiessen = 2, BART = 4),
                 test = list(Y = factor(c("A", "B", "A"))),
                 training = list(Y = factor(c("A", "B"))),
                 thiessen_draws = draws, bart = list(prob.test = raw))
  data <- simulation$efficiency_data(list(result))
  expected <- mean(apply(draws, c(2L, 3L), posterior::ess_bulk))
  expect_equal(data$mean_ess, rep(expected, 2L))
  expect_equal(data$ess_per_second, expected / c(2, 4))
  expect_equal(data$valid_ess, c(6L, 6L))
  result$runtime <- NULL
  expect_error(simulation$efficiency_data(list(result)), "rerun")
  result$runtime <- c(Thiessen = 2, BART = 4)
  result$thiessen_draws[, 1L, ] <- 0.5
  expect_warning(simulation$efficiency_data(list(result)), "undefined and excluded")
})

test_that("runtime and ESS boxplots render", {
  results <- data.frame(model = rep(c("Thiessen", "BART"), 2),
                        seconds = c(1, 2, 3, 4),
                        ess_per_second = c(4, 3, 2, 1))
  path <- tempfile(fileext = ".pdf")
  grDevices::pdf(path)
  on.exit({ grDevices::dev.off(); unlink(path) }, add = TRUE)
  expect_silent(simulation$plot_efficiency(results))
})
