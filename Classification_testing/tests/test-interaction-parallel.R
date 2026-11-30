script <- parse(file.path("..", "Non_linear_interaction_simple.R"))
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
for (name in c("interaction_signal", "interaction_probabilities",
               "sim_interaction", "run_parallel_simulations")) {
  expression <- find_assignment(script, name)
  stopifnot(length(expression) == 1L)
  eval(expression[[1L]], simulation)
}

test_that("parallel repetitions fit both models reproducibly on shared data", {
  skip_if_not_installed("thiessen")
  skip_if_not_installed("BART")
  skip_if_not(thiessen::core_experimental())
  control <- thiessen::thiessen_control(
    tessellations = 2L,
    general_params = thiessen::general_params(burn_in = 1L, draws = 2L)
  )
  bart <- list(ntree = 2L, ndpost = 2L, nskip = 1L, keepevery = 1L, sparse = TRUE)
  run <- function(workers) simulation$run_parallel_simulations(
    2L, workers, 60L, 10L, 4L, control, bart
  )
  parallel <- run(2L)
  sequential <- run(1L)
  expect_length(parallel, 2L)
  for (i in seq_along(parallel)) {
    result <- parallel[[i]]
    expect_identical(result$replicate, i)
    expect_identical(result$training, sequential[[i]]$training)
    expect_identical(result$test, sequential[[i]]$test)
    expect_identical(result$bart$prob.test, sequential[[i]]$bart$prob.test)
    expect_equal(
      predict(result$thiessen, newdata = result$test$X, type = "probs"),
      predict(sequential[[i]]$thiessen, newdata = result$test$X, type = "probs")
    )
    expect_equal(dim(result$bart$prob.test), c(2L, 30L))
    expect_identical(result$thiessen$response$levels, levels(result$training$Y))
  }
  expect_false(identical(parallel[[1L]]$training$X, parallel[[2L]]$training$X))
  expect_error(simulation$run_parallel_simulations(2L, 0L, 60L, 10L, 4L,
                                                   control, bart), "positive integers")
})
