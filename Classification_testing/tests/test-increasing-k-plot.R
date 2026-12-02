script <- parse(file.path("..", "Increasing_K_Simulation_study.R"))
plot_function <- Filter(function(expr) {
  is.call(expr) && identical(expr[[1L]], as.name("<-")) &&
    identical(expr[[2L]], as.name("plot_metric_by_class_count"))
}, as.list(script))
stopifnot(length(plot_function) == 1L)

test_that("increasing-K legend labels match plotted models and sit top right", {
  simulation <- new.env(parent = globalenv())
  simulation$increasing_class_counts <- c(3L, 5L)
  eval(plot_function[[1L]], simulation)

  captured <- new.env(parent = emptyenv())
  simulation$plot <- function(...) invisible(NULL)
  simulation$axis <- function(...) invisible(NULL)
  simulation$lines <- function(...) invisible(NULL)
  simulation$legend <- function(x, legend, col, pch, lty, lwd, bty) {
    captured$position <- x
    captured$labels <- legend
    captured$colours <- col
    captured$point_types <- pch
  }
  results <- data.frame(
    K = rep(c(3L, 5L), each = 5L),
    model = rep(c("Thiessen", "BART", "AddiVortes (CRAN)",
                  "bartisan (mpbart)", "Equal probability"), 2L),
    probability_mse = seq_len(10L),
    seconds = seq_len(10L),
    accuracy = seq_len(10L) / 10
  )

  simulation$plot_metric_by_class_count(
    results, "probability_mse", "Probability MSE",
    models = c("Thiessen", "BART", "AddiVortes (CRAN)",
               "bartisan (mpbart)", "Equal probability")
  )

  expect_identical(captured$position, "topright")
  expect_identical(captured$labels, c("AddiVortes", "BART",
                                      "AddiVortes (CRAN)",
                                      "bartisan (mpbart)",
                                      "Equal probability"))
  expect_identical(
    unname(captured$colours),
    c("darkorange", "darkorchid", "steelblue", "forestgreen", "grey40")
  )
  expect_identical(unname(captured$point_types), c(16L, 17L, 18L, 15L, 1L))

  captured$labels <- NULL
  simulation$plot_metric_by_class_count(
    results[results$model != "bartisan (mpbart)", ],
    "seconds", "Fit and prediction time (seconds)",
    models = c("Thiessen", "BART")
  )
  expect_identical(captured$position, "topright")
  expect_identical(captured$labels, c("AddiVortes", "BART"))

  captured$labels <- NULL
  simulation$plot_metric_by_class_count(
    results[results$model %in% c("Thiessen", "BART", "Equal probability"), ],
    "probability_mse", "Probability MSE",
    models = c("Thiessen", "BART", "Equal probability")
  )
  expect_identical(captured$position, "topright")
  expect_identical(captured$labels,
                   c("AddiVortes", "BART", "Equal probability"))
})
