script <- parse(file.path("..", "Non_linear_interation_10_classes.R"))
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
for (name in c("reliability_data", "plot_reliability",
               "plot_credible_intervals", "plot_true_vs_estimated")) {
  expression <- find_assignment(script, name)
  stopifnot(length(expression) == 1L)
  eval(expression[[1L]], simulation)
}

test_that("multi-class graphs show only the first five classes", {
  classes <- paste0("Class_", 1:10)
  truth <- factor(rep(classes, each = 2L), levels = classes)
  probability <- matrix(runif(length(truth) * length(classes)),
                        nrow = length(truth))
  probability <- probability / rowSums(probability)
  colnames(probability) <- classes
  set.seed(4)
  draws <- array(runif(20L * length(truth) * length(classes)),
                 dim = c(20L, length(truth), length(classes)),
                 dimnames = list(NULL, NULL, classes))
  draws <- sweep(draws, c(1L, 2L), apply(draws, c(1L, 2L), sum), "/")
  intervals <- do.call(rbind, lapply(c("Thiessen", "BART"), function(model) {
    do.call(rbind, lapply(classes, function(class) {
      data.frame(model = model, class = class, observation = 1:2,
                 estimate = probability[1:2, class],
                 lower = probability[1:2, class] / 2,
                 upper = (probability[1:2, class] + 1) / 2,
                 truth = probability[1:2, class])
    }))
  }))

  plot_mains <- character()
  legend_labels <- list()
  line_colours <- character()
  simulation$plot <- function(x, ..., main = NULL) {
    plot_mains <<- c(plot_mains, main)
    graphics::plot(x, ..., main = main)
  }
  simulation$legend <- function(x, legend, ...) {
    legend_labels[[length(legend_labels) + 1L]] <<- legend
    graphics::legend(x, legend = legend, ...)
  }
  simulation$lines <- function(x, y, ..., col = par("fg")) {
    line_colours <<- c(line_colours, col)
    graphics::lines(x, y, ..., col = col)
  }
  path <- tempfile(fileext = ".pdf")
  grDevices::pdf(path, width = 8, height = 10)
  on.exit({ grDevices::dev.off(); unlink(path) }, add = TRUE)

  simulation$plot_credible_intervals(intervals)
  expect_identical(plot_mains, classes[1:5])
  plot_mains <- character()
  simulation$plot_true_vs_estimated(probability, probability, "Model", "black")
  expect_identical(plot_mains, paste("Model - Class", 1:5))
  legend_labels <- list()
  simulation$plot_reliability(
    list(Thiessen = probability, BART = probability), truth, bins = 2L
  )
  expect_length(line_colours, 10L)
  expect_length(legend_labels, 2L)
  expect_identical(legend_labels[[1L]], classes[1:5])
  expect_identical(legend_labels[[2L]], classes[1:5])
})
