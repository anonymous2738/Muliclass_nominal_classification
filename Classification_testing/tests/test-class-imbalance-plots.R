test_that("imbalance settings and comparative plots cover all target prevalences", {
  helper <- new.env(parent = globalenv())
  sys.source(file.path("..", "class_imbalance_plot_helpers.R"), envir = helper)

  expect_equal(length(helper$class_imbalance_settings), 4L)
  expect_equal(
    unname(helper$class_imbalance_settings),
    list(c(1 / 3, 1 / 3, 1 / 3), c(0.5, 0.3, 0.2),
         c(0.7, 0.2, 0.1), c(0.9, 0.08, 0.02))
  )
  expect_true(all(vapply(
    helper$class_imbalance_settings, function(target) {
      length(target) == 3L && all(target > 0) &&
        abs(sum(target) - 1) < 1e-12
    },
    logical(1)
  )))

  scores <- expand.grid(
    replicate = seq_len(4L),
    class_imbalance = names(helper$class_imbalance_settings),
    model = c("Thiessen", "BART"),
    KEEP.OUT.ATTRS = FALSE,
    stringsAsFactors = FALSE
  )
  scores$accuracy <- runif(nrow(scores), 0.3, 0.9)
  scores$macro_f1 <- runif(nrow(scores), 0.2, 0.8)
  scores$log_loss <- runif(nrow(scores), 0.5, 1.5)
  scores$brier <- runif(nrow(scores), 0.2, 0.8)
  scores$mspe <- runif(nrow(scores), 0.01, 0.1)
  scores$mspe_class_1 <- runif(nrow(scores), 0.01, 0.1)
  scores$mspe_class_2 <- runif(nrow(scores), 0.01, 0.1)
  scores$mspe_class_3 <- runif(nrow(scores), 0.01, 0.1)

  path <- tempfile(fileext = ".pdf")
  grDevices::pdf(path, width = 6, height = 5)
  on.exit({ grDevices::dev.off(); unlink(path) }, add = TRUE)
  scores$mspe <- runif(nrow(scores), 0.01, 0.1)
  expect_silent(helper$plot_class_imbalance_scores(scores, "accuracy"))
  scores <- rbind(
    scores,
    transform(
      scores[scores$model == "Thiessen", ],
      model = "Prevalence"
    )
  )
  expect_silent(helper$plot_class_imbalance_scores(scores, "mspe"))
  expect_silent(helper$plot_class_imbalance_mspe_by_class(scores))
  scores$model[scores$model == "Thiessen"] <- "AddiVortes"
  expect_silent(helper$plot_class_imbalance_scores(scores, "accuracy"))
})
