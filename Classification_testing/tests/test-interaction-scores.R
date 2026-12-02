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
for (name in c("classification_metrics", "score_simulation_results",
               "plot_classification_scores", "plot_probability_scores")) {
  expression <- find_assignment(script, name)
  stopifnot(length(expression) == 1L)
  eval(expression[[1L]], simulation)
}

test_that("balanced accuracy and macro-F1 use all classes", {
  truth <- factor(c("A", "A", "A", "B", "B", "C"), levels = c("A", "B", "C"))
  predicted <- c("A", "A", "B", "B", "B", "B")
  probabilities <- 0.1 + 0.7 * outer(predicted, levels(truth), "==")
  colnames(probabilities) <- levels(truth)
  actual <- simulation$classification_metrics(probabilities, truth)
  expect_equal(unname(actual["accuracy"]), 4 / 6)
  expect_equal(unname(actual["balanced_accuracy"]), (2 / 3 + 1 + 0) / 3)
  expect_equal(unname(actual["macro_f1"]), (4 / 5 + 4 / 6 + 0) / 3)
  expect_equal(simulation$classification_metrics(probabilities[, 3:1], truth), actual)
  absent_class <- simulation$classification_metrics(
    probabilities[-6, ], truth[-6]
  )
  expect_equal(unname(absent_class["balanced_accuracy"]),
               (2 / 3 + 1 + 0) / 3)
  expect_equal(unname(absent_class["macro_f1"]), (4 / 5 + 4 / 5 + 0) / 3)
  expect_equal(unname(absent_class["accuracy"]), 4 / 5)
})

test_that("probability scores use outcomes and true class probabilities", {
  truth <- factor(c("A", "B"), levels = c("A", "B"))
  probabilities <- rbind(c(A = 0.8, B = 0.2), c(A = 0.4, B = 0.6))
  oracle <- rbind(c(B = 0.3, A = 0.7), c(B = 0.8, A = 0.2))
  scores <- simulation$classification_metrics(probabilities, truth, oracle)
  expect_equal(unname(scores["log_loss"]), -(log(0.8) + log(0.6)) / 2)
  expect_equal(unname(scores["brier"]), (0.08 + 0.32) / 2)
  expect_equal(unname(scores["mspe"]), (0.01 + 0.01 + 0.04 + 0.04) / 4)
  expect_equal(unname(scores["mspe_class_1"]), 0.025)
  expect_equal(unname(scores["mspe_class_2"]), 0.025)
  expect_error(simulation$classification_metrics(probabilities, truth, oracle[, 1, drop = FALSE]),
               "True probabilities")
})

test_that("score boxplots render both metrics for both models", {
  scores <- data.frame(replicate = rep(1:2, each = 3),
                       model = rep(c("Thiessen", "BART", "Prevalence"), 2),
                       balanced_accuracy = c(0.5, 0.6, 0.4, 0.7, 0.8, 0.3),
                       macro_f1 = c(0.4, 0.5, 0.3, 0.6, 0.7, 0.2))
  path <- tempfile(fileext = ".pdf")
  grDevices::pdf(path)
  on.exit({ grDevices::dev.off(); unlink(path) }, add = TRUE)
  expect_silent(simulation$plot_classification_scores(scores))
  scores$log_loss <- c(0.5, 0.6, 0.7, 0.8, 0.9, 1)
  scores$brier <- c(0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
  scores$mspe <- c(0.01, 0.02, 0.03, 0.04, 0.05, 0.06)
  expect_silent(simulation$plot_probability_scores(scores))
})

test_that("prevalence baseline uses training frequencies, not test frequencies", {
  simulation$predict <- function(object, newdata, type) object$probability
  classes <- c("A", "B", "C")
  train <- factor(c("A", "A", "A", "A", "B", "B", "C", "C"),
                  levels = classes)
  truth <- factor(c("A", "B", "C", "B", "C", "C"), levels = classes)
  probabilities <- matrix(rep(c(0.2, 0.3, 0.5), each = 6L), nrow = 6L,
                          dimnames = list(NULL, classes))
  result <- list(replicate = 1L, training = list(Y = train),
                 test = list(Y = truth, X = matrix(0, 6L, 2L),
                             probabilities = probabilities),
                 thiessen = list(probability = probabilities),
                 bart = list(prob.test.mean = as.vector(t(probabilities))))
  scores <- simulation$score_simulation_results(list(result))
  expected <- matrix(rep(c(0.5, 0.25, 0.25), each = 6L), nrow = 6L,
                     dimnames = list(NULL, classes))
  expected <- simulation$classification_metrics(expected, truth, probabilities)
  baseline <- scores[scores$model == "Prevalence", ]
  expect_equal(nrow(baseline), 1L)
  expect_equal(unname(unlist(baseline[names(expected)])), unname(expected))
})

test_that("average results are calculated separately for each model", {
  simulation$simulation_scores <- data.frame(
    model = c("Thiessen", "BART", "Thiessen", "BART"),
    balanced_accuracy = c(0.2, 0.3, 0.6, 0.9),
    macro_f1 = c(0.1, 0.2, 0.5, 0.8),
    log_loss = c(1, 2, 3, 4), brier = c(0.2, 0.4, 0.6, 0.8),
    mspe = c(0.1, 0.2, 0.3, 0.4)
  )
  simulation$efficiency_results <- data.frame(
    model = c("Thiessen", "BART", "Thiessen", "BART"),
    seconds = c(1, 2, 3, 4), mean_ess = c(10, 20, 30, 40),
    ess_per_second = c(10, 10, 10, 10)
  )
  for (name in c("average_scores", "average_efficiency")) {
    eval(find_assignment(script, name)[[1L]], simulation)
  }
  scores <- simulation$average_scores
  efficiency <- simulation$average_efficiency
  expect_equal(scores$balanced_accuracy[scores$model == "Thiessen"], 0.4)
  expect_equal(scores$log_loss[scores$model == "BART"], 3)
  expect_equal(efficiency$seconds[efficiency$model == "Thiessen"], 2)
  expect_equal(efficiency$mean_ess[efficiency$model == "BART"], 30)
})
