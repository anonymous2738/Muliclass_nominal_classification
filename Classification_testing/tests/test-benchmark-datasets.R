test_that("nominal benchmark datasets load with verified shapes", {
  skip_if_not(identical(Sys.getenv("THIESSEN_TEST_BENCHMARK_DATASETS"), "1"))
  skip_if_not_installed("mlbench")

  old_dir <- getwd()
  on.exit(setwd(old_dir), add = TRUE)
  setwd(file.path("..", ".."))
  env <- new.env(parent = globalenv())
  source("Classification_testing/Benchmark_datasets", local = env)
  datasets <- env$benchmark_datasets

  excluded <- c(
    "BalanceScale", "CarEvaluation", "HeartDisease", "ObesityLevels",
    "HepatitisC", "EntranceExam", "TeachingAssistant", "WebsitePhishing",
    "Thyroid", "SyntheticControl", "AutoUniv", "MonksProblems", "TicTacToe",
    "PlantSpeciesMargin", "DNA"
  )
  expect_false(any(excluded %in% names(datasets)))
  for (dataset in datasets) {
    expect_true(is.matrix(dataset$X) && is.numeric(dataset$X))
    expect_true(is.numeric(dataset$Y))
    expect_identical(nrow(dataset$X), length(dataset$Y))
    expect_true(nrow(dataset$X) >= 150L && nrow(dataset$X) <= 4000L)
    expect_true(all(is.finite(dataset$X)) && all(is.finite(dataset$Y)))
    expect_gte(min(table(dataset$Y)), 2L)
  }
  expected <- list(
    ForestTypes = c(523L, 9L, 4L),
    TurkishMusicEmotion = c(400L, 50L, 4L),
    HandwrittenDigitsKarhunen = c(2000L, 64L, 10L),
    SmartphoneActivities = c(180L, 66L, 6L),
    CountryFlagReligion = c(194L, 46L, 8L),
    MiceProtein = c(552L, 77L, 8L),
    BusinessDescriptions = c(1080L, 856L, 9L),
    CorpusGenre = c(1000L, 19L, 30L)
  )
  for (name in names(expected)) {
    dataset <- datasets[[name]]
    expect_identical(
      c(nrow(dataset$X), ncol(dataset$X), length(unique(dataset$Y))),
      expected[[name]], info = name
    )
  }
  expect_identical(datasets$HandwrittenDigitsKarhunen$Y,
                   as.numeric(rep(1:10, each = 200L)))
})
