script <- parse(file.path("..", "Non_linear_interation_hard.R"))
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
expression <- find_assignment(script, "plot_credible_intervals")
stopifnot(length(expression) == 1L)
eval(expression[[1L]], simulation)

test_that("each class panel orders the same observations by its true probability", {
  truth <- rbind(c(A = 0.7, B = 0.2, C = 0.1),
                 c(A = 0.1, B = 0.5, C = 0.4),
                 c(A = 0.2, B = 0.2, C = 0.6),
                 c(A = 0.4, B = 0.1, C = 0.5))
  indices <- c(3L, 1L, 4L, 2L)
  intervals <- do.call(rbind, lapply(c("Thiessen", "BART"), function(model) {
    do.call(rbind, lapply(colnames(truth), function(class) {
      values <- truth[indices, class]
      data.frame(model = model, class = class, observation = indices,
                 estimate = values, lower = values / 2,
                 upper = (values + 1) / 2, truth = values)
    }))
  }))
  axes <- list()
  segments_drawn <- list()
  points_drawn <- list()
  outer_labels <- character()
  legend_entries <- character()
  legend_position <- NULL
  simulation$axis <- function(side, at, labels, ...) {
    axes[[length(axes) + 1L]] <<- labels
  }
  simulation$mtext <- function(text, side, outer, ...) {
    if (outer) outer_labels <<- c(outer_labels, text)
  }
  simulation$segments <- function(x0, y0, x1, y1, ...) {
    segments_drawn[[length(segments_drawn) + 1L]] <<- y0
  }
  simulation$points <- function(x, y, ..., pch, cex = 1) {
    points_drawn[[length(points_drawn) + 1L]] <<-
      list(x = x, y = y, pch = pch, cex = cex)
  }
  simulation$legend <- function(x, legend, ...) {
    legend_entries <<- legend
    legend_position <<- x
  }
  path <- tempfile(fileext = ".pdf")
  grDevices::pdf(path, width = 8, height = 10)
  on.exit({ grDevices::dev.off(); unlink(path) }, add = TRUE)
  simulation$plot_credible_intervals(intervals)
  expect_length(axes, 0L)
  expect_identical(outer_labels, c("Test observation", "Class probability"))
  expect_identical(legend_entries, c("AddiVortes", "BART", "True probability"))
  expect_identical(legend_position, "topleft")
  for (i in seq_along(colnames(truth))) {
    class <- colnames(truth)[i]
    expected <- indices[order(truth[indices, class], indices)]
    expect_equal(segments_drawn[[2L * i - 1L]], truth[expected, class] / 2)
    expect_equal(segments_drawn[[2L * i]], truth[expected, class] / 2)
    expect_identical(points_drawn[[3L * i - 2L]]$pch, 19)
    expect_identical(points_drawn[[3L * i - 1L]]$pch, 18)
    expect_equal(points_drawn[[3L * i - 1L]]$cex, 1.4)
    expect_identical(points_drawn[[3L * i]]$pch, 4)
  }
})
