# Network errors are retried; parsing and dataset validation are not.
download_benchmark_file <- function(url, destination, attempts = 4L,
                                    downloader = utils::download.file,
                                    wait = Sys.sleep) {
  if (length(attempts) != 1L || !is.numeric(attempts) || !is.finite(attempts) ||
      attempts < 1L || attempts != floor(attempts)) {
    stop("attempts must be a positive integer.", call. = FALSE)
  }
  for (attempt in seq_len(attempts)) {
    error <- tryCatch({
      status <- downloader(url, destination, mode = "wb", quiet = TRUE)
      if (!identical(status, 0L) && !identical(status, 0)) {
        stop("Download returned status ", status, ".", call. = FALSE)
      }
      NULL
    }, error = identity)
    if (is.null(error)) return(invisible(destination))
    if (attempt < attempts) {
      delay <- 2^(attempt - 1L)
      message("Download failed for ", url, " (attempt ", attempt, "/", attempts,
              "): ", conditionMessage(error), "; retrying in ", delay, "s.")
      wait(delay)
    }
  }
  stop("Could not download ", url, " after ", attempts, " attempts: ",
       conditionMessage(error), call. = FALSE)
}

read_benchmark_remote <- function(url, reader, ...) {
  path <- tempfile()
  on.exit(unlink(path), add = TRUE)
  download_benchmark_file(url, path)
  reader(path, ...)
}

benchmark_parallel_lapply <- function(x, FUN, workers = 1L, labels = names(x)) {
  if (length(workers) != 1L || !is.numeric(workers) || !is.finite(workers) ||
      workers < 1L || workers != floor(workers)) {
    stop("workers must be a positive integer.", call. = FALSE)
  }
  if (!is.function(FUN)) {
    stop("FUN must be a function.", call. = FALSE)
  }
  if (is.null(labels)) {
    labels <- as.character(seq_along(x))
  }
  if (length(labels) != length(x) || anyNA(labels) || any(!nzchar(labels))) {
    stop("labels must contain one nonempty name per item.", call. = FALSE)
  }
  if (!length(x)) {
    return(list())
  }

  workers <- min(as.integer(workers), length(x))
  run_one <- function(index) {
    tryCatch(
      list(ok = TRUE, value = FUN(x[[index]])),
      error = function(error) {
        list(ok = FALSE, message = conditionMessage(error))
      }
    )
  }
  outcomes <- if (workers == 1L || .Platform$OS.type == "windows") {
    if (workers > 1L && .Platform$OS.type == "windows") {
      message("Parallel benchmark loading is unavailable on Windows; loading serially.")
    }
    lapply(seq_along(x), run_one)
  } else {
    parallel::mclapply(
      seq_along(x), run_one,
      mc.cores = workers, mc.preschedule = FALSE
    )
  }

  succeeded <- vapply(outcomes, function(outcome) {
    is.list(outcome) && isTRUE(outcome$ok)
  }, logical(1))
  if (any(!succeeded)) {
    failed <- which(!succeeded)
    failures <- vapply(failed, function(index) {
      outcome <- outcomes[[index]]
      detail <- if (is.list(outcome) && !is.null(outcome$message)) {
        outcome$message
      } else {
        paste(outcome, collapse = " ")
      }
      paste0(labels[index], ": ", detail)
    }, character(1))
    stop("Benchmark loading failed: ", paste(failures, collapse = "; "),
         call. = FALSE)
  }

  result <- lapply(outcomes, `[[`, "value")
  names(result) <- names(x)
  result
}
