# Additional nominal classification benchmarks. Source from the repository root.
# Each entry uses the same X/Y format as Benchmark_datasets. UCI and OpenML
# data are downloaded at run time, with retries for network failures. UCI source pages use
# https://archive.ics.uci.edu/dataset/<id>; OpenML pages use
# https://www.openml.org/d/<id> (page IDs are noted below).
# Complete cases are used, and identifier columns listed below are excluded.
# Some datasets contain repeated subjects, molecules, or books. The existing
# benchmark runner splits observations, not groups. In particular, mouse
# protein measurements and smartphone activities are repeated by subject.
# Collins is available for non-commercial use only.
if (!exists("benchmark_datasets", inherits = FALSE) || !is.list(benchmark_datasets)) {
  stop("Create the benchmark_datasets list before loading additional datasets.", call. = FALSE)
}
source("Classification_testing/benchmark_download.R", local = TRUE)

additional_benchmarks <- local({
  spec <- function(name, source, id, target, rows, classes, drop = character(),
                   files = character()) {
    list(
      name = name, source = source, id = id, target = target,
      rows = rows, classes = classes, drop = drop, files = files
    )
  }

  # Counts are after complete-case removal, and describe the downloaded files.
  datasets <- list(
    spec("BreastCancerRecurrence", "UCI", 14, "Class", 277, 2),
    spec("BreastCancerDiagnostic", "UCI", 17, "Diagnosis", 569, 2, "ID"),
    spec("CreditApproval", "UCI", 27, "A16", 653, 2),
    spec("ContraceptiveChoice", "UCI", 30, "contraceptive_method", 1473, 3),
    spec("Dermatology", "UCI", 33, "class", 358, 6),
    spec("Ecoli", "UCI", 39, "class", 336, 8, "Sequence"),
    spec("HabermanSurvival", "UCI", 43, "survival_status", 306, 2),
    spec("Musk", "UCI", 74, "class", 476, 2,
         c("molecule_name", "conformation_name")),
    spec("SpectfHeart", "UCI", 96, "diagnosis", 267, 2),
    spec("CongressionalVoting", "UCI", 105, "Class", 232, 2),
    spec("GermanCredit", "UCI", 144, "class", 1000, 2),
    spec("MammographicMass", "UCI", 161, "Severity", 830, 2),
    spec("BloodTransfusion", "UCI", 176, "Donated_Blood", 748, 2),
    spec("VertebralColumn", "UCI", 212, "class", 310, 3),
    spec("IndianLiver", "UCI", 225, "Selector", 579, 2),
    spec("Banknote", "UCI", 267, "class", 1372, 2),
    spec("ThoracicSurgery", "UCI", 277, "Risk1Yr", 470, 2),
    spec("WholesaleRegion", "UCI", 292, "Region", 440, 3),
    spec("DiabeticRetinopathy", "UCI", 329, "Class", 1151, 2),
    spec("ChronicKidney", "UCI", 336, "class", 158, 2),
    spec("HeartFailure", "UCI", 519, "death_event", 299, 2),
    spec("EarlyDiabetes", "UCI", 529, "class", 520, 2),
    spec("RiceVarieties", "UCI", 545, "Class", 3810, 2),
    spec("AlgerianForestFires", "UCI", 547, "Classes", 243, 2),
    spec("IranianChurn", "UCI", 563, "Churn", 3150, 2),
    # Interpolated class-specific features are excluded to avoid leakage.
    spec("ForestTypes", "UCIzip", "333/forest+type+mapping.zip", "class", 523, 4,
         c(paste0("pred_minus_obs_H_b", 1:9),
           paste0("pred_minus_obs_S_b", 1:9)),
         c("training.csv", "testing.csv")),
    spec("TurkishMusicEmotion", "UCIzip", "862/turkish+music+emotion.zip",
         "Class", 400, 4, files = "Acoustic Features.csv"),

    spec("HandwrittenDigitsKarhunen", "UCIdigits", "72/multiple+features.zip",
         "class", 2000, 10, files = "mfeat-kar"), # UCI 72; OpenML d/16
    spec("ImageSegmentation", "OpenML", 36, "class", 2310, 7), # d/36
    spec("SpliceJunctions", "OpenML", 46, "Class", 3190, 3, "Instance_name"), # d/46
    spec("Authorship", "OpenML", 52570, "Author", 841, 4, "BookID"), # d/458
    spec("LeafSpecies", "OpenML", 1590827, "Class", 340, 30, "V1"), # d/1482
    spec("Seeds", "OpenML", 1592291, "Class", 210, 3), # d/1499
    spec("SemeionDigits", "OpenML", 1592293, "Class", 1593, 10), # d/1501
    spec("RobotFailures", "OpenML", 1593712, "Class", 164, 5), # d/1520
    spec("CountryFlagReligion", "OpenML", 49810, "religion", 194, 8, "name"), # d/285
    spec("SmartphoneActivities", "OpenML", 1696325, "Activity", 180, 6, "Person"), # d/4153
    spec("BusinessDescriptions", "OpenML", 1586233, "Class", 1080, 9), # d/1468
    spec("MiceProtein", "OpenML", 17928620, "class", 552, 8,
         c("MouseID", "Genotype", "Treatment", "Behavior")), # d/40966
    spec("CorpusGenre", "OpenML", 17953251, "Corp.Genre", 1000, 30,
         c("Text", "Genre", "Corpus", "Counter")), # d/40971
    spec("SteelPlateFaults", "OpenML", 18151921, "target", 1941, 7) # d/40982
  )

  load_csv <- function(entry) {
    url <- if (entry$source == "UCI") {
      sprintf("https://archive.ics.uci.edu/static/public/%s/data.csv", entry$id)
    } else if (entry$source %in% c("UCIzip", "UCIdigits")) {
      sprintf("https://archive.ics.uci.edu/static/public/%s", entry$id)
    } else {
      sprintf("https://www.openml.org/data/get_csv/%s", entry$id)
    }
    read_data <- function(connection) {
      read.csv(
        connection, check.names = FALSE, strip.white = TRUE,
        na.strings = c("", "?", "NA", "NaN")
      )
    }
    if (entry$source %in% c("UCIzip", "UCIdigits")) {
      archive <- tempfile(fileext = ".zip")
      on.exit(unlink(archive), add = TRUE)
      download_benchmark_file(url, archive)
      if (entry$source == "UCIdigits") {
        data <- read.table(unz(archive, entry$files))
        if (nrow(data) != 2000L || ncol(data) != 64L) {
          stop(entry$name, ": unexpected UCI digit data shape at ", url, call. = FALSE)
        }
        # UCI orders the rows in ten blocks of 200 digits, from 0 to 9.
        data$class <- rep(seq_len(10L), each = 200L)
      } else {
        parts <- lapply(entry$files, function(file) read_data(unz(archive, file)))
        if (!length(parts) || any(!vapply(parts, function(part) {
          identical(names(part), names(parts[[1L]]))
        }, logical(1)))) {
          stop(entry$name, ": unexpected archive columns at ", url, call. = FALSE)
        }
        data <- do.call(rbind, parts)
      }
    } else {
      data <- read_benchmark_remote(url, read_data)
    }
    names(data) <- trimws(names(data))
    required_columns <- c(entry$target, entry$drop)
    if (any(vapply(required_columns, function(column) {
      sum(names(data) == column) != 1L
    }, logical(1)))) {
      stop(entry$name, ": unexpected source columns at ", url, call. = FALSE)
    }
    names(data) <- make.unique(names(data))
    if (nrow(data) < 150L || nrow(data) > 4000L) {
      stop(entry$name, ": source row count is outside 150-4000.", call. = FALSE)
    }
    for (column in names(data)) {
      if (is.character(data[[column]])) {
        data[[column]] <- trimws(data[[column]])
        data[[column]][data[[column]] %in% c("", "?", "NA", "NaN")] <- NA
      }
    }
    data <- data[, !names(data) %in% entry$drop, drop = FALSE]
    data <- data[complete.cases(data), , drop = FALSE]
    y <- factor(data[[entry$target]])
    if (nrow(data) != entry$rows || nlevels(y) != entry$classes ||
        any(table(y) < 2L)) {
      stop(
        entry$name, ": unexpected complete-case row or class counts; ",
        "check the source at ", url, call. = FALSE
      )
    }
    predictors <- data[, names(data) != entry$target, drop = FALSE]
    for (column in names(predictors)) {
      if (is.character(predictors[[column]])) {
        predictors[[column]] <- factor(predictors[[column]])
      }
    }
    varying <- vapply(predictors, function(column) length(unique(column)) > 1L, logical(1))
    predictors <- predictors[, varying, drop = FALSE]
    if (!ncol(predictors)) {
      stop(entry$name, ": no varying predictors remain.", call. = FALSE)
    }
    names(predictors) <- paste0("x", seq_len(ncol(predictors)))
    x <- model.matrix(~ . - 1, data = predictors)
    if (!is.numeric(x) || any(!is.finite(x))) {
      stop(entry$name, ": predictors must be finite numeric values.", call. = FALSE)
    }
    message(entry$name, ": ", nrow(x), " observations, ", nlevels(y), " classes.")
    list(X = x, Y = as.numeric(y))
  }

  dataset_names <- vapply(datasets, `[[`, character(1), "name")
  duplicates <- intersect(dataset_names, names(benchmark_datasets))
  if (length(duplicates)) {
    stop("Dataset name already exists: ", paste(duplicates, collapse = ", "),
         call. = FALSE)
  }
  available_cores <- parallel::detectCores(logical = FALSE)
  if (is.na(available_cores) || available_cores < 1L) {
    available_cores <- 1L
  }
  workers <- min(4L, as.integer(available_cores), length(datasets))
  message("Loading ", length(datasets), " additional datasets with up to ",
          workers, " workers.")
  result <- benchmark_parallel_lapply(
    datasets, load_csv, workers = workers, labels = dataset_names
  )
  names(result) <- dataset_names

  # Libras Movement: 360 observations, 15 classes.
  # https://archive.ics.uci.edu/dataset/181/libras+movement
  if ("LibrasMovement" %in% names(benchmark_datasets)) {
    stop("Dataset name already exists: LibrasMovement", call. = FALSE)
  }
  archive <- tempfile(fileext = ".zip")
  on.exit(unlink(archive), add = TRUE)
  download_benchmark_file(
    "https://archive.ics.uci.edu/static/public/181/libras+movement.zip",
    archive
  )
  libras <- read.csv(unz(archive, "movement_libras.data"), header = FALSE)
  y <- factor(libras[[ncol(libras)]])
  x <- as.matrix(libras[, -ncol(libras), drop = FALSE])
  if (nrow(x) != 360L || ncol(x) != 90L || nlevels(y) != 15L ||
      any(table(y) < 2L) || !is.numeric(x) || any(!is.finite(x))) {
    stop("LibrasMovement: unexpected data shape or labels.", call. = FALSE)
  }
  message("LibrasMovement: 360 observations, 15 classes.")
  result$LibrasMovement <- list(X = x, Y = as.numeric(y))
  result
})

benchmark_datasets[names(additional_benchmarks)] <- additional_benchmarks
rm(additional_benchmarks)
