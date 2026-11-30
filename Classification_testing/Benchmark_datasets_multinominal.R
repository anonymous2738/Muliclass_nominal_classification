# Nominal real-world classification benchmark catalogue
#
# Result: 51 canonical-distinct benchmark datasets grouped by observed class count:
#   K=3: 11, K=4: 10, K=5: 5, K=6: 7, K=7: 8, K>=8: 10.
# Every returned entry has:
#   X       numeric model matrix
#   Y       integer class codes 1,...,K
#   labels  original nominal class labels
#   groups  optional grouping variable (only where repeated subjects require it)
#
# Inclusion rules enforced on every returned entry:
#   * 150-4000 observations
#   * 3-100 input predictors before dummy expansion
#   * nominal, non-ordinal outcome
#   * real observations (no simulated/synthetic datasets)
#
# Canonical-distinct scope:
#   Each retained entry maps to a different underlying canonical raw dataset.
#   Alternative train/test partitions, per-video subtasks, and alternate split
#   definitions of the same observations are not counted as separate datasets.
#   Consequently, the seven Gesture Phase video files, the Landsat test-only
#   partition, the Image Segmentation train/test duplicates, and GesturePebbleZ2
#   (an alternate split of GesturePebbleZ1) are excluded. UCR series longer than
#   100 are deterministically interpolated to 90 predictors without changing the
#   underlying observations. Under this stricter rule, K=5, K=6, and K=7 have
#   fewer than ten qualifying datasets.
#
# One-time setup (uncomment if needed):
# install.packages(c(
#   "reticulate", "pmlbr", "MASS", "mlogit", "AER", "tidyr", "foreign",
#   "readxl", "palmerpenguins", "rrcov", "mlbench"
# ))
# reticulate::py_require("ucimlrepo")

.required_packages <- c(
  "reticulate", "pmlbr", "MASS", "mlogit", "AER", "tidyr", "foreign",
  "readxl", "palmerpenguins", "rrcov", "mlbench"
)
.missing_packages <- .required_packages[
  !vapply(.required_packages, requireNamespace, logical(1), quietly = TRUE)
]
if (length(.missing_packages)) {
  install.packages(.missing_packages)
  .missing_packages <- .required_packages[
    !vapply(.required_packages, requireNamespace, logical(1), quietly = TRUE)
  ]
  if (length(.missing_packages)) {
    stop(
      "Could not install required R packages: ",
      paste(.missing_packages, collapse = ", "),
      call. = FALSE
    )
  }
}

reticulate::py_require("ucimlrepo")

benchmark_datasets <- list()
benchmark_catalogue <- data.frame(
  name = character(), group = character(), n = integer(),
  predictors = integer(), classes = integer(), source = character(),
  note = character(), stringsAsFactors = FALSE
)

.mode <- function(z) {
  z <- z[!is.na(z) & z != "?"]
  if (!length(z)) stop("Cannot impute a column containing only missing values.")
  names(sort(table(z), decreasing = TRUE))[1L]
}

.impute <- function(z) {
  if (is.numeric(z) || is.integer(z)) {
    z[is.na(z)] <- stats::median(z, na.rm = TRUE)
    return(z)
  }
  z <- as.character(z)
  z[z %in% c("", "?", "NA", "NaN")] <- NA_character_
  z[is.na(z)] <- .mode(z)
  factor(z)
}

.check_expected <- function(actual, expected, what) {
  if (!is.na(expected) && actual != expected) {
    stop(what, ": expected ", expected, ", got ", actual, call. = FALSE)
  }
}

.as_benchmark <- function(X, Y, expected = c(NA, NA, NA),
                          drop = character(), groups = NULL) {
  X <- as.data.frame(X, check.names = TRUE, stringsAsFactors = FALSE)
  X <- X[, setdiff(names(X), drop), drop = FALSE]
  Y <- factor(unlist(Y, use.names = FALSE), ordered = FALSE)

  keep <- !is.na(Y)
  X <- X[keep, , drop = FALSE]
  Y <- droplevels(Y[keep])
  if (!is.null(groups)) groups <- groups[keep]

  X[] <- lapply(X, .impute)
  varying <- vapply(X, function(z) length(unique(z)) > 1L, logical(1))
  X <- X[, varying, drop = FALSE]

  n <- nrow(X)
  p <- ncol(X)
  k <- nlevels(Y)
  .check_expected(n, expected[1], "observations")
  .check_expected(p, expected[2], "predictors")
  .check_expected(k, expected[3], "classes")

  if (n < 150L || n > 4000L) stop("Observation limit failed: ", n)
  if (p < 3L || p > 100L) stop("Predictor limit failed: ", p)
  if (k < 3L) stop("At least three classes are required.")
  if (is.ordered(Y)) stop("Ordered outcomes are not allowed.")

  out <- list(
    X = stats::model.matrix(~ . - 1, data = X),
    Y = as.integer(Y),
    labels = levels(Y)
  )
  if (!is.null(groups)) out$groups <- groups
  out
}

.add <- function(name, group, object, source, note = "") {
  if (name %in% names(benchmark_datasets)) {
    stop("Duplicate benchmark name: ", name, call. = FALSE)
  }
  k <- length(object$labels)
  expected_group <- if (k >= 8L) "K>=8" else paste0("K=", k)
  if (!identical(group, expected_group)) {
    stop(name, ": group says ", group, " but observed classes imply ",
         expected_group, call. = FALSE)
  }
  benchmark_datasets[[name]] <<- object
  benchmark_catalogue <<- rbind(
    benchmark_catalogue,
    data.frame(
      name = name, group = group, n = nrow(object$X),
      predictors = attr(object, "original_predictors") %||% ncol(object$X),
      classes = k, source = source, note = note,
      stringsAsFactors = FALSE
    )
  )
  invisible(object)
}

`%||%` <- function(x, y) if (is.null(x)) y else x

.with_original_p <- function(object, p) {
  attr(object, "original_predictors") <- as.integer(p)
  object
}

.download <- function(url, dest) {
  old <- options(timeout = max(300, getOption("timeout")))
  on.exit(options(old), add = TRUE)
  last <- NULL
  for (attempt in 1:3) {
    ans <- try(utils::download.file(url, dest, mode = "wb", quiet = TRUE),
               silent = TRUE)
    if (!inherits(ans, "try-error") && file.exists(dest) && file.info(dest)$size > 0) {
      return(invisible(dest))
    }
    last <- ans
    Sys.sleep(attempt)
  }
  stop("Download failed after three attempts: ", url, "\n", last, call. = FALSE)
}

# Fetch from UCI through the official ucimlrepo Python client.
.uci <- local({
  repo <- NULL
  function(id, expected, target = NULL, drop = character(), group = NULL,
           group_transform = identity) {
    if (is.null(repo)) repo <<- reticulate::import("ucimlrepo")
    obj <- repo$fetch_ucirepo(id = as.integer(id))
    X <- as.data.frame(reticulate::py_to_r(obj$data$features), check.names = TRUE)
    T <- as.data.frame(reticulate::py_to_r(obj$data$targets), check.names = TRUE)
    groups <- NULL
    if (!is.null(group)) {
      ids <- as.data.frame(reticulate::py_to_r(obj$data$ids), check.names = TRUE)
      hit <- which(tolower(names(ids)) == tolower(group))
      if (length(hit) != 1L) stop("Group ID not found in UCI ", id, ": ", group)
      groups <- group_transform(ids[[hit]])
    }
    if (!is.null(target)) {
      hit <- which(tolower(names(T)) == tolower(target))
      if (length(hit) != 1L) stop("Target not found in UCI ", id, ": ", target)
      Y <- T[[hit]]
    } else if (ncol(T) == 1L) {
      Y <- T[[1L]]
    } else {
      M <- data.matrix(T)
      if (!all(M %in% c(0, 1), na.rm = TRUE)) {
        stop("Multiple non-one-hot targets in UCI dataset ", id)
      }
      Y <- names(T)[max.col(M, ties.method = "first")]
    }
    .with_original_p(
      .as_benchmark(X, Y, expected, drop, groups = groups), expected[2]
    )
  }
})

.pmlb <- function(name, expected, drop = character()) {
  d <- as.data.frame(pmlbr::fetch_data(name))
  .with_original_p(
    .as_benchmark(d[setdiff(names(d), "target")], d$target, expected, drop),
    expected[2]
  )
}

.read_csv_url <- function(url) {
  f <- tempfile(fileext = ".csv")
  on.exit(unlink(f), add = TRUE)
  .download(url, f)
  utils::read.csv(
    f, check.names = FALSE, stringsAsFactors = FALSE,
    na.strings = c("", "?", "NA", "NaN")
  )
}

.from_data <- function(d, target, expected, drop = character(), group = NULL) {
  names(d) <- trimws(names(d))
  find_col <- function(x) {
    hit <- which(tolower(names(d)) == tolower(x))
    if (length(hit) != 1L) stop("Column not found uniquely: ", x)
    names(d)[hit]
  }
  target_col <- find_col(target)
  drop_cols <- if (length(drop)) vapply(drop, find_col, character(1)) else character()
  groups <- if (!is.null(group)) d[[find_col(group)]] else NULL
  X <- d[, setdiff(names(d), c(target_col, drop_cols)), drop = FALSE]
  .with_original_p(.as_benchmark(X, d[[target_col]], expected, groups = groups), expected[2])
}

.from_csv <- function(url, target, expected, drop = character(), group = NULL) {
  .from_data(.read_csv_url(url), target, expected, drop, group)
}

.read_arff_url <- function(url) {
  f <- tempfile(fileext = ".arff")
  on.exit(unlink(f), add = TRUE)
  .download(url, f)
  lines <- readLines(f, warn = FALSE)
  lines <- sub(
    "^(\\s*@attribute\\s+.*)\\s+INTEGER\\s*$", "\\1 NUMERIC",
    lines, ignore.case = TRUE
  )
  writeLines(lines, f)
  foreign::read.arff(f)
}

.openml_file <- function(file_id, target, expected, drop = character(), group = NULL) {
  .from_data(
    .read_arff_url(sprintf("https://www.openml.org/data/v1/download/%s", file_id)),
    target, expected, drop, group
  )
}

.choice_long <- function(d, id, alt, chosen, varying, individual, expected) {
  d <- as.data.frame(d)
  ch <- d[[chosen]]
  chosen_rows <- if (is.logical(ch)) ch else
    tolower(as.character(ch)) %in% c("yes", "true", "1", "chosen")
  Y <- d[chosen_rows, c(id, alt), drop = FALSE]
  names(Y)[2] <- ".Y"
  Xv <- tidyr::pivot_wider(
    d[, c(id, alt, varying), drop = FALSE],
    id_cols = tidyselect::all_of(id),
    names_from = tidyselect::all_of(alt),
    values_from = tidyselect::all_of(varying), names_sep = "."
  )
  Xi <- d[!duplicated(d[[id]]), c(id, individual), drop = FALSE]
  Z <- Reduce(function(a, b) merge(a, b, by = id, sort = FALSE), list(Y, Xv, Xi))
  .with_original_p(
    .as_benchmark(Z[setdiff(names(Z), c(id, ".Y"))], Z$.Y, expected),
    expected[2]
  )
}

# ----------------------------------------------------------------------
# Core UCI/PMLB specifications
# ----------------------------------------------------------------------
.uci_specs <- list(
  list("Iris", "K=3", 53, c(150, 4, 3), "https://archive.ics.uci.edu/dataset/53/iris"),
  list("Wine", "K=3", 109, c(178, 13, 3), "https://archive.ics.uci.edu/dataset/109/wine"),
  list("BalanceScale", "K=3", 12, c(625, 4, 3), "https://archive.ics.uci.edu/dataset/12/balance+scale"),
  list("CMC", "K=3", 30, c(1473, 9, 3), "https://archive.ics.uci.edu/dataset/30/contraceptive+method+choice"),
  list("Splice", "K=3", 69, c(3190, 60, 3), "https://archive.ics.uci.edu/dataset/69"),
  list("Vertebral3C", "K=3", 212, c(310, 6, 3), "https://archive.ics.uci.edu/dataset/212/vertebral+column"),
  list("LandMines", "K=5", 763, c(338, 3, 5), "https://archive.ics.uci.edu/dataset/763/land+mines-1"),

  list("Glass", "K=6", 42, c(214, 9, 6), "https://archive.ics.uci.edu/dataset/42/glass+identification"),
  list("Dermatology", "K=6", 33, c(366, 34, 6), "https://archive.ics.uci.edu/dataset/33/dermatology"),
  list("Annealing", "K=5", 3, c(898, 18, 5), "https://archive.ics.uci.edu/dataset/3/annealing"),

  list("SteelPlates", "K=7", 198, c(1941, 27, 7), "https://archive.ics.uci.edu/dataset/198/steel+plates+faults"),

  list("Ecoli", "K>=8", 39, c(336, 7, 8), "https://archive.ics.uci.edu/dataset/39/ecoli"),
  list("Yeast", "K>=8", 110, c(1484, 8, 10), "https://archive.ics.uci.edu/dataset/110/yeast"),
  list("PrimaryTumor", "K>=8", 83, c(339, 17, 21), "https://archive.ics.uci.edu/dataset/83/primary+tumor"),
  list("Audiology", "K>=8", 8, c(200, 63, 24), "https://archive.ics.uci.edu/dataset/8/audiology+standardized")
)
for (s in .uci_specs) .add(s[[1]], s[[2]], .uci(s[[3]], s[[4]]), s[[5]])
rm(.uci_specs, s)

.add("HayesRoth", "K=3", .pmlb("hayes_roth", c(160, 4, 3)),
     "https://github.com/EpistasisLab/pmlb/tree/master/datasets/hayes_roth",
     "Uses the complete labeled PMLB representation; current UCI import includes 28 unlabeled test outcomes.")
.add("Vehicle", "K=4", .pmlb("vehicle", c(846, 18, 4)),
     "https://github.com/EpistasisLab/pmlb/tree/master/datasets/vehicle",
     "Uses the curated four-class representation; the current UCI import contains one malformed target label.")
.add("ImageSegmentation", "K=7", .pmlb("segmentation", c(2310, 18, 7)),
     "https://github.com/EpistasisLab/pmlb/tree/master/datasets/segmentation",
     "Uses the full train/test dataset rather than the test-only UCI import.")
.add("Soybean", "K>=8", local({
  data("Soybean", package = "mlbench", envir = environment())
  .with_original_p(.as_benchmark(
    Soybean[setdiff(names(Soybean), "Class")], Soybean$Class,
    c(683, 35, 19)), 35)
}), "https://search.r-project.org/CRAN/refmans/mlbench/html/Soybean.html")
.add("Seeds", "K=3", local({
  z <- tempfile(fileext = ".zip")
  td <- tempfile("seeds_")
  dir.create(td)
  on.exit(unlink(c(z, td), recursive = TRUE), add = TRUE)
  .download("https://archive.ics.uci.edu/static/public/236/seeds.zip", z)
  member <- utils::unzip(z, list = TRUE)$Name
  if (length(member) != 1L) stop("Unexpected Seeds archive contents.")
  utils::unzip(z, files = member, exdir = td)
  d <- utils::read.table(file.path(td, member), header = FALSE)
  .with_original_p(.as_benchmark(d[-ncol(d)], d[[ncol(d)]],
                                 c(210, 7, 3)), 7)
}), "https://archive.ics.uci.edu/dataset/236/seeds")
.add("WirelessIndoor", "K=4", local({
  z <- tempfile(fileext = ".zip")
  td <- tempfile("wireless_")
  dir.create(td)
  on.exit(unlink(c(z, td), recursive = TRUE), add = TRUE)
  .download("https://archive.ics.uci.edu/static/public/422/wireless+indoor+localization.zip", z)
  member <- utils::unzip(z, list = TRUE)$Name
  if (length(member) != 1L) stop("Unexpected WirelessIndoor archive contents.")
  utils::unzip(z, files = member, exdir = td)
  d <- utils::read.table(file.path(td, member), header = FALSE)
  .with_original_p(.as_benchmark(d[-ncol(d)], d[[ncol(d)]],
                                 c(2000, 7, 4)), 7)
}), "https://archive.ics.uci.edu/dataset/422")
.add("TurkishMusicEmotion", "K=4", local({
  z <- tempfile(fileext = ".zip")
  td <- tempfile("turkish_music_")
  dir.create(td)
  on.exit(unlink(c(z, td), recursive = TRUE), add = TRUE)
  .download("https://archive.ics.uci.edu/static/public/862/turkish+music+emotion.zip", z)
  members <- utils::unzip(z, list = TRUE)$Name
  hit <- members[basename(members) == "Acoustic Features.csv"]
  if (length(hit) != 1L) stop("Unexpected TurkishMusicEmotion archive contents.")
  utils::unzip(z, files = hit, exdir = td)
  d <- utils::read.csv(file.path(td, hit), check.names = TRUE)
  .with_original_p(.as_benchmark(d[setdiff(names(d), "Class")], d$Class,
                                 c(400, 50, 4)), 50)
}), "https://archive.ics.uci.edu/dataset/862/turkish+music+emotion")
.add("MovementLibras", "K>=8", local({
  z <- tempfile(fileext = ".zip")
  td <- tempfile("movement_libras_")
  dir.create(td)
  on.exit(unlink(c(z, td), recursive = TRUE), add = TRUE)
  .download("https://archive.ics.uci.edu/static/public/181/libras+movement.zip", z)
  members <- utils::unzip(z, list = TRUE)$Name
  hit <- members[basename(members) == "movement_libras.data"]
  if (length(hit) != 1L) stop("Unexpected MovementLibras archive contents.")
  utils::unzip(z, files = hit, exdir = td)
  d <- utils::read.table(file.path(td, hit), sep = ",", header = FALSE)
  .with_original_p(.as_benchmark(d[-ncol(d)], d[[ncol(d)]],
                                 c(360, 90, 15)), 90)
}), "https://archive.ics.uci.edu/dataset/181/libras+movement")

.add("NewThyroid", "K=3", .pmlb("new_thyroid", c(215, 5, 3)),
     "https://archive.ics.uci.edu/dataset/102/thyroid+disease")
.add("Flags", "K=5", .pmlb("flags", c(178, 43, 5)),
     "https://archive.ics.uci.edu/dataset/40/flags",
     "Uses the current curated five-class PMLB representation (178 observations, 43 predictors).")
.add("MiceProtein", "K>=8", .uci(
  342, c(1080, 77, 8), target = "class",
  drop = c("Genotype", "Treatment", "Behavior"),
  group = "MouseID", group_transform = function(id) sub("_.*$", "", id)
), "https://archive.ics.uci.edu/dataset/342/mice+protein+expression",
"MouseID is grouped by mouse identifier (the prefix before '_'); MouseID and the three variables used to define the class are excluded from predictors.")
.add("ForestType", "K=4", local({
  z <- tempfile(fileext = ".zip")
  td <- tempfile("forest_type_")
  dir.create(td)
  on.exit(unlink(c(z, td), recursive = TRUE), add = TRUE)
  .download("https://archive.ics.uci.edu/static/public/333/forest+type+mapping.zip", z)
  members <- utils::unzip(z, list = TRUE)$Name
  splits <- members[basename(members) %in% c("training.csv", "testing.csv")]
  if (length(splits) != 2L) stop("Unexpected ForestType archive contents.")
  utils::unzip(z, files = splits, exdir = td)
  d <- do.call(rbind, lapply(splits, function(member) {
    utils::read.csv(file.path(td, member), check.names = TRUE)
  }))
  .with_original_p(.as_benchmark(
    d[setdiff(names(d), c(
      "class", paste0("pred_minus_obs_H_b", 1:9),
      paste0("pred_minus_obs_S_b", 1:9)
    ))],
    d$class, c(523, 9, 4)
  ), 9)
}), "https://archive.ics.uci.edu/dataset/333/forest+type+mapping",
"Eighteen class-specific interpolated-difference columns are excluded to avoid target leakage.")

# ----------------------------------------------------------------------
# Package and tabular-source entries
# ----------------------------------------------------------------------
.add("Vowel", "K>=8", local({
  data("Vowel", package = "mlbench", envir = environment())
  Vowel <- droplevels(stats::na.omit(Vowel))
  speaker <- Vowel$V1
  Vowel$V1 <- NULL  # speaker identifier
  .with_original_p(.as_benchmark(
    Vowel[setdiff(names(Vowel), "Class")], Vowel$Class,
    c(990, 9, 11), groups = speaker), 9)
}), "https://doi.org/10.24432/C58P4S",
"Speaker identifier is excluded from predictors and retained for speaker-grouped splits.")

.add("Penguins", "K=3", local({
  data("penguins", package = "palmerpenguins", envir = environment())
  d <- stats::na.omit(penguins)
  .with_original_p(.as_benchmark(d[setdiff(names(d), "species")], d$species,
                                 c(333, 7, 3)), 7)
}), "https://allisonhorst.github.io/palmerpenguins/")

.add("WholesaleRegion", "K=3", .from_csv(
  "https://archive.ics.uci.edu/static/public/292/data.csv",
  "Region", c(440, 7, 3)
), "https://archive.ics.uci.edu/dataset/292/wholesale+customers",
"Region is the nominal target; Channel remains one of the seven predictors.")

.add("Crabs4", "K=4", local({
  data("crabs", package = "MASS", envir = environment())
  y <- interaction(crabs$sp, crabs$sex, drop = TRUE)
  .with_original_p(.as_benchmark(crabs[c("FL", "RW", "CL", "CW", "BD")],
                                 y, c(200, 5, 4)), 5)
}), "https://stat.ethz.ch/R-manual/R-devel/library/MASS/html/crabs.html",
"Nominal species-by-sex groups.")

.add("Fishing", "K=4", local({
  data("Fishing", package = "mlogit", envir = environment())
  .with_original_p(.as_benchmark(Fishing[setdiff(names(Fishing), "mode")],
                                 Fishing$mode, c(1182, 9, 4)), 9)
}), "https://search.r-project.org/CRAN/refmans/mlogit/html/Fishing.html")

.add("Catsup", "K=4", local({
  data("Catsup", package = "mlogit", envir = environment())
  .with_original_p(.as_benchmark(Catsup[setdiff(names(Catsup), c("id", "choice"))],
                                 Catsup$choice, c(2798, 12, 4)), 12)
}), "https://rdrr.io/cran/mlogit/")

.add("Cracker", "K=4", local({
  data("Cracker", package = "mlogit", envir = environment())
  .with_original_p(.as_benchmark(Cracker[setdiff(names(Cracker), c("id", "choice"))],
                                 Cracker$choice, c(3292, 12, 4)), 12)
}), "https://rdrr.io/cran/mlogit/")

.add("TravelMode", "K=4", local({
  data("TravelMode", package = "AER", envir = environment())
  .choice_long(TravelMode, "individual", "mode", "choice",
               c("wait", "vcost", "travel", "gcost"),
               c("income", "size"), c(210, 17, 4))
}), "https://cran.r-project.org/package=AER")

.add("Authorship", "K=4", .openml_file(
  52570, "Author", c(841, 69, 4), drop = "BookID", group = "BookID"
), "https://www.openml.org/d/458",
"BookID is retained for grouped resampling but excluded from predictors; review the source licence before redistribution.")

.add("Heating", "K=5", local({
  data("Heating", package = "mlogit", envir = environment())
  .with_original_p(.as_benchmark(
    Heating[setdiff(names(Heating), c("idcase", "depvar"))],
    Heating$depvar, c(900, 19, 5)), 19)
}), "https://github.com/cran/mlogit/blob/master/man/Heating.Rd")

.add("RobotFailuresLP5", "K=5", .openml_file(
  1593712, "Class", c(164, 90, 5)
), "https://www.openml.org/d/1520",
"LP5 is represented by 15 sequential measurements of six force/torque variables.")

.add("SmartphoneActivities", "K=6", .openml_file(
  1696325, "Activity", c(180, 66, 6), drop = "Person", group = "Person"
), "https://www.openml.org/d/4153",
"Use groups for subject-grouped resampling; Person is not a predictor.")

.add("CPS1985Occupation", "K=6", local({
  data("CPS1985", package = "AER", envir = environment())
  .with_original_p(.as_benchmark(
    CPS1985[setdiff(names(CPS1985), "occupation")], CPS1985$occupation,
    c(534, 10, 6)), 10)
}), "https://vincentarelbundock.github.io/Rdatasets/doc/AER/CPS1985.html",
"Outcome is six unordered occupation categories.")

.add("HC", "K=7", local({
  data("HC", package = "mlogit", envir = environment())
  .with_original_p(.as_benchmark(HC[setdiff(names(HC), "depvar")],
                                 HC$depvar, c(250, 17, 7)), 17)
}), "https://rdrr.io/cran/mlogit/man/HC.html")

.add("FishCatch", "K=7", local({
  data("fish", package = "rrcov", envir = environment())
  .with_original_p(.as_benchmark(fish[setdiff(names(fish), "Species")],
                                 fish$Species, c(159, 6, 7)), 6)
}), "https://search.r-project.org/CRAN/refmans/rrcov/html/fish.html",
"Seven fish species from Lake Laengelmavesi, Finland.")

.add("DateFruit", "K=7", local({
  z <- tempfile(fileext = ".zip")
  td <- tempfile("date_fruit_")
  dir.create(td)
  on.exit(unlink(c(z, td), recursive = TRUE), add = TRUE)
  .download("https://www.muratkoklu.com/datasets/vtdhnd06.php", z)
  members <- utils::unzip(z, list = TRUE)$Name
  xlsx <- members[basename(members) == "Date_Fruit_Datasets.xlsx"]
  if (length(xlsx) != 1L) stop("Unexpected DateFruit archive contents.")
  utils::unzip(z, files = xlsx, exdir = td)
  d <- as.data.frame(readxl::read_excel(file.path(td, xlsx)))
  .with_original_p(.as_benchmark(d[setdiff(names(d), "Class")], d$Class,
                                 c(898, 34, 7)), 34)
}), "https://www.muratkoklu.com/datasets/")

# ----------------------------------------------------------------------
# UCR/UEA real-world time-series tasks, represented by 90 numeric points
# ----------------------------------------------------------------------
.read_ucr_ts <- function(path) {
  lines <- trimws(readLines(path, warn = FALSE))
  data_line <- which(tolower(lines) == "@data")
  if (!length(data_line)) stop("No @data marker in ", path)
  lines <- lines[(data_line[1L] + 1L):length(lines)]
  lines <- lines[nzchar(lines) & !startsWith(lines, "#")]
  parts <- strsplit(lines, ":", fixed = TRUE)
  y <- vapply(parts, function(z) tail(z, 1L), character(1))
  series <- lapply(parts, function(z) {
    if (length(z) != 2L) stop("Only univariate .ts files are supported: ", path)
    as.numeric(strsplit(z[1L], ",", fixed = TRUE)[[1L]])
  })
  list(series = series, y = y)
}

.resample_series <- function(z, p = 90L) {
  z <- as.numeric(z)
  ok <- is.finite(z)
  if (sum(ok) < 2L) stop("A time series has fewer than two finite values.")
  if (!all(ok)) {
    z <- stats::approx(which(ok), z[ok], xout = seq_along(z),
                       rule = 2, ties = "ordered")$y
  }
  stats::approx(seq_along(z), z, xout = seq(1, length(z), length.out = p),
                ties = "ordered")$y
}

.ucr <- function(name, expected_n, expected_k, p = 90L) {
  url <- sprintf("https://www.timeseriesclassification.com/aeon-toolkit/%s.zip", name)
  zf <- tempfile(fileext = ".zip")
  td <- tempfile("ucr_")
  dir.create(td)
  on.exit(unlink(c(zf, td), recursive = TRUE), add = TRUE)
  .download(url, zf)
  utils::unzip(zf, exdir = td)
  files <- list.files(td, recursive = TRUE, full.names = TRUE)

  tsv <- files[grepl(
    paste0("(^|/)", name, "_(TRAIN|TEST)\\.tsv$"),
    files, ignore.case = TRUE
  )]
  if (length(tsv)) {
    parts <- lapply(tsv, function(f) utils::read.delim(f, header = FALSE,
                                                       check.names = FALSE))
    d <- do.call(rbind, parts)
    y <- d[[1L]]
    series <- lapply(seq_len(nrow(d)), function(i) as.numeric(d[i, -1L]))
  } else {
    ts <- files[grepl(
      paste0("(^|/)", name, "_(TRAIN|TEST)\\.ts$"),
      files, ignore.case = TRUE
    )]
    if (length(ts) != 2L) stop(name, ": expected train/test .ts or .tsv files.")
    parts <- lapply(ts, .read_ucr_ts)
    y <- unlist(lapply(parts, `[[`, "y"), use.names = FALSE)
    series <- unlist(lapply(parts, `[[`, "series"), recursive = FALSE)
  }

  X <- t(vapply(series, .resample_series, numeric(p), p = p))
  .with_original_p(.as_benchmark(X, y, c(expected_n, p, expected_k)), p)
}

.ucr_specs <- list(
  list("OSULeaf90", "K=6", "OSULeaf", 442, 6,
       "Leaf outlines; 200 train and 242 test cases."),
  list("Symbols90", "K=6", "Symbols", 1020, 6,
       "Pen-motion traces from people copying symbols."),
  list("GesturePebbleZ1_90", "K=6", "GesturePebbleZ1", 304, 6,
       "Smart-watch gesture traces; use subject-aware evaluation if IDs are recovered."),
  list("Plane90", "K=7", "Plane", 210, 7,
       "Seven fighter-aircraft outline classes."),
  list("FishOutline90", "K=7", "Fish", 350, 7,
       "Seven fish-outline classes."),
  list("InlineSkate90", "K=7", "InlineSkate", 650, 7,
       "Real inline-skating motion traces; source says identities are assumed labels.")
)
for (s in .ucr_specs) {
  .add(s[[1]], s[[2]], .ucr(s[[3]], s[[4]], s[[5]], 90L),
       sprintf("https://www.timeseriesclassification.com/description.php?Dataset=%s", s[[3]]),
       paste0(s[[6]], " Original series are interpolated to 90 predictors."))
}
rm(.ucr_specs, s)

# ----------------------------------------------------------------------
# Remaining K>=8 tabular representations
# ----------------------------------------------------------------------
.add("Leaf", "K>=8", local({
  z <- tempfile(fileext = ".zip")
  td <- tempfile("leaf_")
  dir.create(td)
  on.exit(unlink(c(z, td), recursive = TRUE), add = TRUE)
  .download("https://archive.ics.uci.edu/static/public/288/leaf.zip", z)
  files <- utils::unzip(z, list = TRUE)$Name
  csv <- files[grepl("(^|/)leaf\\.csv$", files, ignore.case = TRUE)][1L]
  utils::unzip(z, files = csv, exdir = td)
  d <- utils::read.csv(file.path(td, csv), header = FALSE)
  .with_original_p(.as_benchmark(d[3:16], d[[1]], c(340, 14, 30)), 14)
}), "https://archive.ics.uci.edu/dataset/288/leaf",
"Specimen identifier is excluded.")

.add("HandwrittenDigitsKarhunen", "K>=8", local({
  z <- tempfile(fileext = ".zip")
  on.exit(unlink(z), add = TRUE)
  .download("https://archive.ics.uci.edu/static/public/72/multiple+features.zip", z)
  files <- utils::unzip(z, list = TRUE)$Name
  kar <- files[grepl("(^|/)mfeat-kar$", files, ignore.case = TRUE)][1L]
  d <- utils::read.table(unz(z, kar))
  y <- rep(0:9, each = 200L)
  .with_original_p(.as_benchmark(d, y, c(2000, 64, 10)), 64)
}), "https://archive.ics.uci.edu/dataset/72/multiple+features",
"Karhunen-Loeve representation; 200 handwritten samples for each digit 0-9.")

# ----------------------------------------------------------------------
# Final validation and convenient summaries
# ----------------------------------------------------------------------
.group_order <- c("K=3", "K=4", "K=5", "K=6", "K=7", "K>=8")
benchmark_catalogue$group <- factor(benchmark_catalogue$group,
                                    levels = .group_order, ordered = TRUE)
benchmark_catalogue <- benchmark_catalogue[
  order(benchmark_catalogue$group, benchmark_catalogue$name),
]
rownames(benchmark_catalogue) <- NULL

benchmark_counts <- table(benchmark_catalogue$group)
.expected_counts <- c("K=3" = 11L, "K=4" = 10L, "K=5" = 5L,
                      "K=6" = 7L, "K=7" = 8L, "K>=8" = 10L)
stopifnot(
  length(benchmark_datasets) == nrow(benchmark_catalogue),
  identical(as.integer(benchmark_counts), as.integer(.expected_counts)),
  all(benchmark_catalogue$n >= 150L & benchmark_catalogue$n <= 4000L),
  all(benchmark_catalogue$predictors >= 3L & benchmark_catalogue$predictors <= 100L),
  all(vapply(benchmark_datasets, function(z) {
    is.matrix(z$X) && is.numeric(z$X) && all(is.finite(z$X)) &&
      is.integer(z$Y) && min(z$Y) == 1L && max(z$Y) == length(z$labels)
  }, logical(1)))
)

message("Loaded ", length(benchmark_datasets),
        " canonical-distinct nominal real-world benchmark datasets.")
print(benchmark_counts)
print(benchmark_catalogue)
