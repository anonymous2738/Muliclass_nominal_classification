test_that("simulation plots create 6-by-5 PDF files in the plot directory", {
  helper <- new.env(parent = globalenv())
  sys.source(file.path("..", "simulation_plot_helpers.R"), envir = helper)

  temporary_directory <- tempfile("simulation-plot-")
  dir.create(temporary_directory)
  previous_directory <- setwd(temporary_directory)
  on.exit({
    setwd(previous_directory)
    unlink(temporary_directory, recursive = TRUE)
  }, add = TRUE)

  path <- helper$save_simulation_plot("example", graphics::plot(1:3))

  expect_identical(
    path,
    file.path("Classification_testing", "simulation_plots", "example.pdf")
  )
  expect_true(file.exists(path))
  pdf_bytes <- readBin(path, "raw", n = file.info(path)$size)
  expect_true(length(pdf_bytes) > 0)
  page_size <- charToRaw("/MediaBox [0 0 432 360]")
  page_size_found <- any(vapply(
    seq_len(length(pdf_bytes) - length(page_size) + 1L),
    function(start) {
      all(pdf_bytes[start + seq_along(page_size) - 1L] == page_size)
    },
    logical(1)
  ))
  expect_true(page_size_found)

  custom_path <- helper$save_simulation_plot(
    "custom-size", graphics::plot(1:3), width = 12, height = 8
  )
  custom_pdf <- readBin(
    custom_path, "raw", n = file.info(custom_path)$size
  )
  custom_page_size <- charToRaw("/MediaBox [0 0 864 576]")
  expect_true(any(vapply(
    seq_len(length(custom_pdf) - length(custom_page_size) + 1L),
    function(start) {
      all(custom_pdf[start + seq_along(custom_page_size) - 1L] ==
            custom_page_size)
    },
    logical(1)
  )))
  expect_error(helper$save_simulation_plot(
    "invalid-size", graphics::plot(1:3), width = 0
  ), "positive finite")
})
