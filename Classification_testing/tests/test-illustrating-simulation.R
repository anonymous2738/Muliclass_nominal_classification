source(file.path("..", "Simulation_Study.R"))

test_that("stratified folds use every training observation once", {
  y <- factor(rep(letters[1:3], c(10, 11, 12)))
  folds <- stratified_folds(y, 3L, 7L)
  expect_length(folds, length(y))
  expect_true(all(table(y, folds) > 0))
  expect_identical(folds, stratified_folds(y, 3L, 7L))
  expect_error(stratified_folds(factor(c("a", "a", "b")), 2L, 7L),
               "Each training class")
})

test_that("oracle probabilities recover the symmetric null model", {
  H <- -contr.helmert(3)
  H <- sweep(H, 2L, sqrt(colSums(H^2)), "/")
  oracle <- oracle_probabilities(matrix(0, 2L, 2L), H, diag(2L), 30000L, 1L)
  expect_equal(rowSums(oracle), c(1, 1))
  expect_true(all(abs(oracle - 1 / 3) < 0.02))
  expect_identical(oracle, oracle_probabilities(matrix(0, 2L, 2L), H, diag(2L),
                                                30000L, 1L))
})

test_that("class utility shifts induce and score class imbalance", {
  data <- simulate_study_data(5000L, 3L, 4L, 0, 0, 17L,
                              class_imbalance = 4)
  prevalence <- prop.table(table(data$y))
  expect_gt(prevalence["Class_1"], prevalence["Class_2"])
  expect_gt(prevalence["Class_2"], prevalence["Class_3"])
  expect_equal(data$class_offsets, c(0, -2, -4))

  oracle <- oracle_probabilities(matrix(0, 1L, 2L), data$H, data$covariance,
                                30000L, 18L, data$class_offsets)
  expect_gt(oracle[1L, 1L], oracle[1L, 2L])
  expect_gt(oracle[1L, 2L], oracle[1L, 3L])
  expect_error(simulate_study_data(30L, 3L, 4L, 1, 0.4, 17L, -1),
               "finite nonnegative")

  probability <- rbind(c(0.8, 0.1, 0.1), c(0.1, 0.8, 0.1),
                       c(0.1, 0.1, 0.8), c(0.8, 0.1, 0.1))
  truth <- factor(c(1L, 2L, 3L, 3L), levels = 1:3)
  expect_equal(unname(probability_scores(probability, truth)["balanced_accuracy"]),
               (1 + 1 + 0.5) / 3)
})

test_that("Bayesian probability diagnostics use real retained draws from two chains", {
  for (package in c("thiessen", "bartisan", "future", "future.apply", "posterior")) {
    skip_if_not_installed(package)
  }
  skip_if_not(thiessen::core_experimental())
  data <- simulate_study_data(100L, 3L, 4L, 1, 0.4, 17L)
  config <- study_config
  config$final_burn <- 4L
  config$final_draws <- 11L
  config$bartisan_final_burn <- 5L
  config$bartisan_final_draws <- 12L
  config$thiessen_chains <- 2L
  config$thiessen_threads <- 2L
  config$bartisan_chains <- 2L
  config$bartisan_threads <- 2L
  config$bartisan_probability_replicates <- 100L
  for (method in c("Thiessen", "bartisan")) {
    params <- as.list(study_grids[[method]][1L, , drop = FALSE])
    if (method == "Thiessen") params$tessellations <- 2L else params$trees <- 2L
    result <- suppressWarnings(fit_predict_study(
      method, data$x[1:90, ], data$y[1:90], data$x[91:100, ], params,
      config, 123L, final = TRUE
    ))
    expected_draws <- if (method == "bartisan") 24L else 22L
    expect_equal(dim(result$posterior), c(expected_draws, 10L, 3L))
    expect_equal(result$probability, apply(result$posterior, c(2L, 3L), mean))
    diagnostic <- suppressWarnings(prediction_diagnostics(result$posterior, 2L))
    expect_gt(diagnostic[["valid"]], 0)
    expect_true(is.finite(diagnostic[["max_rhat"]]))
    expect_true(is.finite(diagnostic[["min_bulk_ess"]]))
  }
})

test_that("bartisan CV uses its own burn-in and draw settings", {
  for (package in c("bartisan", "future")) skip_if_not_installed(package)
  data <- simulate_study_data(60L, 3L, 4L, 1, 0.4, 17L)
  config <- study_config
  config$cv_burn <- 20L
  config$cv_draws <- 20L
  config$bartisan_cv_burn <- 2L
  config$bartisan_cv_draws <- 3L
  config$bartisan_chains <- 1L
  config$bartisan_threads <- 1L
  config$bartisan_probability_replicates <- 30L
  params <- list(trees = 2L, k = 1)
  x <- data$x[1:50, , drop = FALSE]
  y <- data$y[1:50]
  newx <- data$x[51:60, , drop = FALSE]
  actual <- fit_predict_study("bartisan", x, y, newx, params, config, 123L)
  set.seed(123L)
  fit <- with_bartisan_workers(1L, 1L, bartisan::bartisan(
    Y ~ ., data = data.frame(Y = y, x),
    family = bartisan::multinomial(
      link = "probit", reference = levels(y)[1L], replicates = 30L
    ),
    num_trees = 2L, k = 1, num_burn = 2L, num_draws = 3L,
    chains = 1L, verbose = FALSE
  ))
  expected <- predict(fit, newdata = as.data.frame(newx), type = "prob")
  expect_equal(actual$probability, expected[, levels(y), drop = FALSE])
})

test_that("all methods complete CV and produce valid held-out results", {
  for (package in c("thiessen", "bartisan", "BART", "ranger", "e1071",
                    "xgboost", "future", "future.apply")) {
    skip_if_not_installed(package)
  }
  skip_if_not(thiessen::core_experimental())
  config <- study_config
  config$classes <- c(3L, 4L)
  config$repetitions <- 1L
  config$n_train <- 90L
  config$n_test <- 12L
  config$p <- 4L
  config$folds <- 2L
  config$oracle_simulations <- 1000L
  config$cv_burn <- 1L
  config$cv_draws <- 2L
  config$final_burn <- 1L
  config$final_draws <- 3L
  config$bartisan_cv_burn <- 1L
  config$bartisan_cv_draws <- 2L
  config$bartisan_final_burn <- 1L
  config$bartisan_final_draws <- 3L
  config$thiessen_chains <- 1L
  config$thiessen_threads <- 1L
  config$bartisan_chains <- 1L
  config$bartisan_threads <- 1L
  config$bartisan_probability_replicates <- 30L
  config$rf_trees <- 10L
  config$threads <- 1L
  config$output_dir <- tempfile("illustrating-study-")
  on.exit(unlink(config$output_dir, recursive = TRUE), add = TRUE)
  grids <- lapply(study_grids, function(grid) grid[1L, , drop = FALSE])
  grids$RF <- study_grids$RF[1:2, , drop = FALSE]
  grids$Thiessen$tessellations <- 2L
  grids$bartisan$trees <- 2L
  grids$mbart$trees <- 2L
  grids$XGBoost$nrounds <- 2L
  invisible(capture.output(results <- run_study(config, grids)))
  expect_equal(nrow(results$scores), 12L)
  expect_setequal(results$scores$method, names(grids))
  expect_true(all(is.finite(as.matrix(results$scores[, c("accuracy", "log_loss", "brier")]))))
  expect_equal(length(results$tuning), 12L)
  expect_true(all(vapply(results$tuning, function(grid) sum(grid$selected) == 1L,
                         logical(1))))
  for (grid in results$tuning) {
    expect_equal(grid$cv_log_loss[grid$selected], min(grid$cv_log_loss))
  }
  expect_equal(nrow(results$uncertainty), 2L * 12L * (3L + 4L))
  expect_true(all(results$uncertainty$lower <= results$uncertainty$upper))
  expect_true(all(results$uncertainty$truth >= 0 & results$uncertainty$truth <= 1))
  expect_true(file.exists(file.path(config$output_dir, "study_results.rds")))
  expect_true(file.exists(file.path(config$output_dir, "study_plots.pdf")))
  expect_equal(nrow(results$diagnostics), 4L)
  expect_true(all(is.na(results$diagnostics$max_rhat)))
  expect_equal(readRDS(file.path(config$output_dir, "study_results.rds"))$scores,
               results$scores)
})
