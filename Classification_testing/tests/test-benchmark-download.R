downloads <- new.env(parent = globalenv())
source(file.path("..", "benchmark_download.R"), local = downloads)

test_that("transient download errors are retried and reported", {
  path <- tempfile()
  on.exit(unlink(path), add = TRUE)
  calls <- 0L
  delays <- numeric()
  downloader <- function(url, destfile, mode, quiet) {
    calls <<- calls + 1L
    if (calls < 3L) stop("HTTP 503")
    writeLines("downloaded", destfile)
    0L
  }
  wait <- function(seconds) delays <<- c(delays, seconds)
  expect_message(
    downloads$download_benchmark_file("https://example.test/data", path,
                                      downloader = downloader, wait = wait),
    "HTTP 503"
  )
  expect_identical(calls, 3L)
  expect_equal(delays, c(1, 2))
  expect_identical(readLines(path), "downloaded")
})

test_that("exhausted or invalid downloads fail explicitly", {
  path <- tempfile()
  on.exit(unlink(path), add = TRUE)
  calls <- 0L
  downloader <- function(url, destfile, mode, quiet) {
    calls <<- calls + 1L
    stop("HTTP 503")
  }
  expect_error(
    suppressMessages(downloads$download_benchmark_file(
      "https://example.test/data", path, attempts = 3L,
      downloader = downloader, wait = function(seconds) NULL
    )),
    "Could not download https://example.test/data after 3 attempts: HTTP 503",
    fixed = TRUE
  )
  expect_identical(calls, 3L)
  expect_error(downloads$download_benchmark_file("url", path, attempts = 0L),
               "positive integer")
  expect_error(suppressMessages(downloads$download_benchmark_file(
    "url", path, attempts = 1L,
    downloader = function(...) 1L, wait = function(seconds) NULL
  )), "Download returned status 1")
})

test_that("parallel benchmark mapping preserves order and reports task failures", {
  items <- list(first = 2L, second = 3L, third = 4L)
  result <- downloads$benchmark_parallel_lapply(
    items, function(value) value * value, workers = 2L
  )
  expect_identical(result, list(first = 4L, second = 9L, third = 16L))

  expect_error(
    downloads$benchmark_parallel_lapply(
      list(broken = "bad", good = "ok"),
      function(value) {
        if (value == "bad") stop("invalid fixture")
        value
      },
      workers = 2L
    ),
    "broken: invalid fixture"
  )
})
