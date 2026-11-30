test_that("parallel benchmarking tunes and scores all five methods reproducibly", {
  for (package in c("thiessen", "BART", "ranger", "e1071", "xgboost", "progressr")) {
    skip_if_not_installed(package)
  }
  skip_if_not(thiessen::core_experimental())
  skip_if_not("x_test" %in% names(formals(getS3method(
    "thiessen", "default", envir = asNamespace("thiessen")
  ))))

  x <- cbind(seq_len(60), sin(seq_len(60)), c(1, rep(0, 59)))
  env <- new.env(parent = globalenv())
  env$benchmark_datasets <- list(
    binary = list(X = x, Y = rep(1:2, length.out = nrow(x))),
    nominal = list(X = x, Y = rep(1:3, length.out = nrow(x)))
  )
  script <- parse(file.path("..", "Initial_benchmarking_testing.R"))
  assignment_index <- function(name) {
    which(vapply(script, function(expr) {
      is.call(expr) && identical(expr[[1L]], as.name("<-")) &&
        identical(expr[[2L]], as.name(name))
    }, logical(1)))
  }
  start <- assignment_index("result_rows")
  end <- assignment_index("benchmark")
  for (expr in script) {
    if (is.call(expr) && identical(expr[[1]], as.name("<-")) &&
        identical(expr[[2]], as.name("result_rows"))) break
    eval(expr, env)
  }
  expect_identical(env$num_iterations, 20L)
  expect_identical(env$num_cores, 2L)
  expect_true(env$thiessen_chains >= 1L)
  expect_true(env$bart_chains >= 1L)
  env$num_iterations <- 2L
  env$num_cores <- 2L
  env$cv_folds <- 2L
  env$thiessen_chains <- 1L
  env$bart_chains <- 1L
  env$thiessen_burn_in <- 0L
  env$thiessen_draws <- 2L
  env$cv_thiessen_burn_in <- 0L
  env$cv_thiessen_draws <- 2L
  env$cv_bart_burn_in <- 1L
  env$cv_bart_draws <- 2L
  env$bart_burn_in <- 1L
  env$bart_draws <- 2L

  expect_equal(env$study_grids$Thiessen,
               expand.grid(tessellations = 200L, k = c(1, 3),
                           omega = c(1.5, 3), lambda_c = c(2, 4),
                           sigma_c = c(0.4, 0.8),
                           categorical_prediction_sims = 32L))
  expect_equal(env$study_grids$mbart,
               expand.grid(trees = c(50L, 200L), base = c(0.95, 0.99),
                           power = c(2, 3), k = c(1, 3)))
  expect_equal(nrow(env$study_grids$RF), 256L)
  expect_equal(nrow(env$study_grids$SVM), 48L)
  expect_equal(nrow(env$study_grids$XGBoost), 72L)
  for (method in c("RF", "SVM", "XGBoost")) {
    expect_equal(nrow(unique(env$study_grids[[method]])),
                 nrow(env$study_grids[[method]]))
  }
  expect_setequal(unique(env$study_grids$SVM$kernel), c("radial", "polynomial"))
  for (name in names(env$benchmark_datasets)) {
    data <- env$split_dataset(env$benchmark_datasets[[name]], name, 41L)
    thiessen_parameters <- list(tessellations = 2L, k = 1, omega = 1.5,
                                lambda_c = 4, sigma_c = 0.4,
                                categorical_prediction_sims = 7L)
    actual_thiessen <- env$fit_thiessen(data, 73L, thiessen_parameters, cv = TRUE)
    outcome <- if (length(data$class_levels) == 2L) thiessen::probit_outcome() else
      thiessen::categorical_outcome(categories = length(data$class_levels))
    control <- thiessen::thiessen_control(
      outcome = outcome,
      mean_params = thiessen::term_params(
        tessellations = 2L, k = 1, lambda_c = 4,
        geometry = thiessen::geometry_params(sigma_c = 0.4),
        structure = thiessen::structure_params(omega = 1.5)
      ),
      general_params = thiessen::general_params(
        burn_in = 0L, draws = 2L, categorical_prediction_sims = 7L
      )
    )
    set.seed(73L)
    reference_thiessen <- thiessen::thiessen(
      data$x_train, data$y_train, control = control, seed = 73L,
      chains = 1L, threads = 1L, x_test = data$x_test
    )
    if (length(data$class_levels) == 2L) {
      p <- predict(reference_thiessen, type = "mean")
      expected_thiessen <- cbind(1 - p, p)
      colnames(expected_thiessen) <- data$class_levels
    } else {
      expected_thiessen <- predict(reference_thiessen, type = "probs")
    }
    expect_equal(actual_thiessen, expected_thiessen[, data$class_levels, drop = FALSE])
    env$thiessen_chains <- 2L
    actual_final_thiessen <- env$fit_thiessen(
      data, 73L, thiessen_parameters, parallel_worker = TRUE
    )
    set.seed(73L)
    reference_final_thiessen <- thiessen::thiessen(
      data$x_train, data$y_train, control = control, seed = 73L,
      chains = 2L, threads = 1L, x_test = data$x_test
    )
    if (length(data$class_levels) == 2L) {
      p <- predict(reference_final_thiessen, type = "mean")
      expected_final_thiessen <- cbind(1 - p, p)
      colnames(expected_final_thiessen) <- data$class_levels
    } else {
      expected_final_thiessen <- predict(reference_final_thiessen, type = "probs")
    }
    expect_equal(actual_final_thiessen,
                 expected_final_thiessen[, data$class_levels, drop = FALSE])
    expect_equal(env$fit_thiessen(data, 73L, thiessen_parameters, cv = TRUE),
                 expected_thiessen[, data$class_levels, drop = FALSE])
    env$thiessen_chains <- 1L

    bart_parameters <- list(trees = 3L, k = 1, base = 0.99, power = 3)
    env$bart_chains <- 1L
    invisible(capture.output(actual_bart <- env$fit_bart(data, 73L, bart_parameters,
                                                        cv = TRUE)))
    set.seed(73L)
    invisible(capture.output(reference_bart <- BART::mbart(
      x.train = data$x_train, y.train = as.integer(data$y_train),
      x.test = data$x_test, ntree = 3L, nskip = 1L, ndpost = 2L,
      keepevery = 1L, k = 1, base = 0.99, power = 3, mc.cores = 1L, seed = 73L
    )))
    expected_bart <- matrix(reference_bart$prob.test.mean, nrow(data$x_test),
                            byrow = TRUE, dimnames = list(NULL, data$class_levels))
    expect_equal(actual_bart, expected_bart)
    env$bart_burn_in <- 2L
    env$bart_draws <- 3L
    invisible(capture.output(final_bart <- env$fit_bart(
      data, 73L, bart_parameters, parallel_worker = TRUE
    )))
    set.seed(73L)
    invisible(capture.output(reference_final <- BART::mbart(
      x.train = data$x_train, y.train = as.integer(data$y_train), x.test = data$x_test,
      ntree = 3L, nskip = 2L, ndpost = 3L, keepevery = 1L,
      k = 1, base = 0.99, power = 3, mc.cores = 1L, seed = 73L
    )))
    expect_equal(final_bart, matrix(reference_final$prob.test.mean, nrow(data$x_test),
                                    byrow = TRUE, dimnames = list(NULL, data$class_levels)))
    env$bart_chains <- 2L
    set.seed(73L)
    second_seed <- sample.int(.Machine$integer.max - 1L, 1L)
    second_seed <- second_seed + as.integer(second_seed >= 73L)
    reference_chains <- lapply(c(73L, second_seed), function(chain_seed) {
      set.seed(chain_seed)
      invisible(capture.output(fit <- BART::mbart(
        x.train = data$x_train, y.train = as.integer(data$y_train),
        x.test = data$x_test, ntree = 3L, nskip = 2L, ndpost = 3L,
        keepevery = 1L, k = 1, base = 0.99, power = 3,
        mc.cores = 1L, seed = chain_seed
      )))
      matrix(fit$prob.test.mean, nrow(data$x_test), byrow = TRUE,
             dimnames = list(NULL, data$class_levels))
    })
    invisible(capture.output(multi_bart <- env$fit_bart(
      data, 73L, bart_parameters, parallel_worker = TRUE
    )))
    expect_equal(multi_bart, (reference_chains[[1L]] + reference_chains[[2L]]) / 2)
    invisible(capture.output(repeated_bart <- env$fit_bart(
      data, 73L, bart_parameters, parallel_worker = TRUE
    )))
    expect_identical(multi_bart, repeated_bart)
    invisible(capture.output(cv_bart <- env$fit_bart(data, 73L, bart_parameters, cv = TRUE)))
    expect_equal(cv_bart, expected_bart)
    env$bart_chains <- 1L
    env$bart_burn_in <- 1L
    env$bart_draws <- 2L

    forest_parameters <- list(mtry_fraction = 0.6, min_node_size = 5L,
                              sample_fraction = 0.8, num_trees = 10L,
                              replace = FALSE, use_extratrees = TRUE)
    actual_forest <- env$fit_random_forest(data, 73L, forest_parameters, cv = TRUE)
    set.seed(73L)
    reference_forest <- ranger::ranger(
      y ~ ., data = data.frame(y = data$y_train, data$x_train, check.names = FALSE),
      probability = TRUE, seed = 73L,
      mtry = max(1L, as.integer(floor(0.6 * ncol(data$x_train)))),
      min.node.size = 5L, sample.fraction = 0.8, num.trees = 10L,
      replace = FALSE, splitrule = "extratrees", num.threads = 1L
    )
    expected_forest <- predict(reference_forest, data = as.data.frame(data$x_test),
                               num.threads = 1L)$predictions
    expect_equal(actual_forest, expected_forest[, data$class_levels, drop = FALSE])

    for (kernel in c("radial", "polynomial")) {
      svm_parameters <- list(kernel = kernel, cost = 2, gamma = 0.1,
                             degree = 2L, coef0 = 1)
      actual <- env$fit_svm(data, 73L, svm_parameters, cv = TRUE)
      set.seed(73L)
      reference <- e1071::svm(
        data$x_train, data$y_train, kernel = kernel, probability = TRUE,
        cost = 2, gamma = 0.1, degree = 2L, coef0 = 1, scale = TRUE
      )
      expected <- attr(predict(reference, data$x_test, probability = TRUE), "probabilities")
      expect_equal(actual, expected[, data$class_levels, drop = FALSE])
    }

    xgb_parameters <- list(max_depth = 2L, eta = 0.1, nrounds = 3L,
                           subsample = 0.7, colsample_bytree = 0.7)
    actual <- env$fit_xgboost(data, 73L, xgb_parameters, cv = TRUE)
    set.seed(73L)
    reference <- xgboost::xgb.train(
      params = list(objective = "multi:softprob", num_class = length(data$class_levels),
                    max_depth = 2L, eta = 0.1, subsample = 0.7,
                    colsample_bytree = 0.7, tree_method = "hist",
                    nthread = 1L, seed = 73L),
      data = xgboost::xgb.DMatrix(data$x_train, label = as.integer(data$y_train) - 1L),
      nrounds = 3L, verbose = 0
    )
    expected <- predict(reference, xgboost::xgb.DMatrix(data$x_test))
    colnames(expected) <- data$class_levels
    expect_equal(actual, expected)
    expect_equal(rowSums(actual), rep(1, nrow(data$x_test)), tolerance = 1e-6)
  }

  env$study_grids <- list(
    Thiessen = expand.grid(tessellations = 2L, k = 1, omega = 1, lambda_c = 2,
                           sigma_c = c(0.4, 0.8),
                           categorical_prediction_sims = 7L),
    mbart = expand.grid(trees = c(2L, 3L), k = 1, base = 0.95, power = 2),
    RF = expand.grid(mtry_fraction = c(0.3, 1), min_node_size = 1L,
                     sample_fraction = 0.8, num_trees = 10L,
                     replace = FALSE, use_extratrees = TRUE),
    SVM = expand.grid(kernel = c("radial", "polynomial"), cost = 1,
                      gamma = 0.1, degree = 2L, coef0 = 1,
                      stringsAsFactors = FALSE),
    XGBoost = expand.grid(max_depth = c(2L, 3L), eta = 0.1, nrounds = 3L,
                          subsample = 0.7, colsample_bytree = 0.7)
  )
  checkpoint_paths <- character()
  on.exit(unlink(checkpoint_paths), add = TRUE)
  run_script <- function(cores, path = tempfile(fileext = ".rds")) {
    env$num_cores <- cores
    env$results_file <- path
    checkpoint_paths <<- c(checkpoint_paths, path)
    suppressMessages(invisible(capture.output(
      for (expr in as.list(script)[seq.int(start, end)]) {
        eval(expr, env)
        if (is.call(expr) && identical(expr[[1L]], as.name("<-")) &&
            identical(expr[[2L]], as.name("cluster"))) {
          expect_length(env$cluster, cores)
        }
      }
    )))
    env$benchmark
  }
  datasets <- env$benchmark_datasets
  env$benchmark_datasets <- c(
    datasets["binary"],
    list(invalid = list(X = matrix(1, 10, 1), Y = rep(1:2, 5)))
  )
  expect_error(run_script(1L), "invalid has no varying predictors")
  expect_error(parallel::clusterCall(env$cluster, identity, TRUE))
  expect_identical(env$results_summary_full$Dataset, "binary")
  partial <- readRDS(env$results_file)
  expect_identical(partial$completed_datasets, "binary")
  expect_identical(partial, env$benchmark)
  expect_equal(nrow(partial$results), 10L)
  expect_identical(partial$results_summary_full$Dataset, "binary")
  expect_true(all(partial$cv_results$dataset == "binary"))
  partial_path <- env$results_file
  expect_error(run_script(1L, partial_path), "already exists")
  expect_identical(readRDS(partial_path), partial)

  original_split <- env$split_dataset
  env$split_dataset <- local({
    split <- original_split
    function(dataset, name, seed, quiet = FALSE) {
      if (name == "invalid") {
        stop(structure(list(message = "simulated interrupt"),
                       class = c("interrupt", "condition")))
      }
      split(dataset, name, seed, quiet)
    }
  })
  interrupted <- tryCatch(run_script(1L), interrupt = function(error) TRUE)
  expect_true(interrupted)
  expect_error(parallel::clusterCall(env$cluster, identity, TRUE))
  interrupted_checkpoint <- readRDS(env$results_file)
  expect_identical(interrupted_checkpoint$completed_datasets, "binary")
  expect_identical(interrupted_checkpoint, env$benchmark)
  env$split_dataset <- original_split
  env$benchmark_datasets <- datasets

  env$saveRDS <- function(object, file, ...) {
    if (length(object$completed_datasets) > 1L) stop("simulated write failure")
    base::saveRDS(object, file, ...)
  }
  expect_error(run_script(1L), "simulated write failure")
  expect_error(parallel::clusterCall(env$cluster, identity, TRUE))
  after_write_failure <- readRDS(env$results_file)
  expect_identical(after_write_failure$completed_datasets, "binary")
  expect_identical(after_write_failure, env$benchmark)
  expect_false(any(startsWith(
    list.files(dirname(env$results_file), all.files = TRUE),
    paste0(".", basename(env$results_file), "_")
  )))
  rm("saveRDS", envir = env)

  expect_error(run_script(1L, file.path(tempfile(), "results.rds")),
               "directory does not exist")
  original_methods <- env$methods
  env$methods <- lapply(env$methods, function(method) {
    function(data, ...) {
      matrix(1 / length(data$class_levels), nrow(data$x_test), length(data$class_levels),
             dimnames = list(NULL, data$class_levels))
    }
  })
  env$benchmark_datasets <- list(
    rare = list(X = matrix(seq_len(4), ncol = 1L), Y = c(1, 1, 2, 2))
  )
  no_cv <- run_script(1L)
  expect_equal(nrow(no_cv$cv_results), 0L)
  expect_true("sigma_c" %in% names(readRDS(env$results_file)$cv_results))
  expect_true("categorical_prediction_sims" %in% names(no_cv$cv_results))
  expect_true(all(no_cv$results$cv_status == "skipped_rare_class"))
  env$methods <- original_methods
  env$benchmark_datasets <- datasets

  original_grid <- env$study_grids$Thiessen
  env$study_grids$Thiessen$omega <- 3
  env$benchmark_datasets <- datasets["binary"]
  env$num_iterations <- 1L
  fallback <- run_script(1L)
  expect_equal(nrow(fallback$results), 5L)
  expect_true(all(fallback$results$cv_status[
    fallback$results$method == "AddiVortes"
  ] == "skipped_invalid_omega"))
  expect_false(any(fallback$cv_results$method == "AddiVortes"))
  env$study_grids$Thiessen <- original_grid
  env$benchmark_datasets <- datasets
  env$num_iterations <- 2L

  env$thiessen_chains <- 2L
  env$bart_chains <- 2L
  serial <- run_script(1L)
  parallel <- run_script(2L)
  expect_identical(readRDS(env$results_file), parallel)
  expect_identical(parallel$completed_datasets, c("binary", "nominal"))
  comparable <- c("dataset", "replicate", "method", "accuracy", "balanced_accuracy")
  expect_identical(serial$results[comparable], parallel$results[comparable])
  expect_identical(serial$test_prevalence, parallel$test_prevalence)
  expect_identical(serial$mean_results, parallel$mean_results)
  expect_equal(nrow(parallel$results), 2L * 5L * 2L)
  expect_equal(nrow(parallel$test_prevalence), 2L * (2L + 3L))
  expect_identical(dimnames(parallel$mean_results),
                   list(c("binary", "nominal"),
                        c("RF", "AddiVortes", "BART", "SVM", "XGBoost")))
  expect_equal(env$results_summary_full,
               data.frame(Dataset = rownames(parallel$mean_results),
                          parallel$mean_results, row.names = NULL,
                          check.names = FALSE))
  expect_true(all(parallel$results$cv_status == "tuned"))
  expect_setequal(unique(parallel$cv_results$sigma_c[
    parallel$cv_results$method == "AddiVortes"
  ]), c(0.4, 0.8))
  expect_true(all(is.na(parallel$cv_results$sigma_c[
    parallel$cv_results$method != "AddiVortes"
  ])))
  expect_true(all(parallel$cv_results$categorical_prediction_sims[
    parallel$cv_results$method == "AddiVortes"
  ] == 7L))
  expect_true(all(is.na(parallel$cv_results$categorical_prediction_sims[
    parallel$cv_results$method != "AddiVortes"
  ])))
  expect_true(all(parallel$results$n_chains[
    parallel$results$method %in% c("AddiVortes", "BART")
  ] == 2L))
  expect_true(all(is.na(parallel$results$n_chains[
    !parallel$results$method %in% c("AddiVortes", "BART")
  ])))
  for (dataset in names(env$benchmark_datasets)) {
    for (method in names(env$methods)) {
      cv <- parallel$cv_results[parallel$cv_results$dataset == dataset &
                                  parallel$cv_results$method == method, ]
      expect_equal(nrow(cv), 2L)
      expect_equal(which(cv$selected), which.max(cv$cv_accuracy))
      chosen <- cv[cv$selected, , drop = FALSE]
      rows <- parallel$results[parallel$results$dataset == dataset &
                                 parallel$results$method == method, ]
      fields <- switch(method, AddiVortes = c("tessellations", "k", "omega", "lambda_c",
                                               "sigma_c", "categorical_prediction_sims"),
                       BART = c("trees", "k", "base", "power"),
                       RandomForest = c("mtry_fraction", "min_node_size", "sample_fraction",
                                        "num_trees", "replace", "use_extratrees"),
                       SVM = c("kernel", "cost", "gamma", "degree", "coef0"),
                       XGBoost = c("max_depth", "eta", "nrounds", "subsample",
                                   "colsample_bytree"))
      for (field in fields) expect_true(all(rows[[field]] == chosen[[field]]))
    }
    data <- env$split_dataset(env$benchmark_datasets[[dataset]], dataset, 10001L)
    folds <- env$make_cv_folds(data$y_train, 2L, 10002L)
    chosen_svm <- parallel$cv_results[
      parallel$cv_results$dataset == dataset & parallel$cv_results$method == "SVM" &
        parallel$cv_results$selected, , drop = FALSE
    ]
    params <- as.list(chosen_svm[, c("kernel", "cost", "gamma", "degree", "coef0"),
                                 drop = FALSE])
    fold_scores <- vapply(1:2, function(fold) {
      train <- which(folds != fold)
      validation <- which(folds == fold)
      keep <- apply(data$x_train[train, , drop = FALSE], 2L,
                    function(column) min(column) < max(column))
      fold_data <- list(
        x_train = data$x_train[train, keep, drop = FALSE],
        y_train = data$y_train[train],
        x_test = data$x_train[validation, keep, drop = FALSE],
        y_test = data$y_train[validation],
        class_levels = data$class_levels
      )
      probabilities <- env$fit_svm(fold_data, 30000L + fold, params, cv = TRUE)
      unname(env$score_probabilities(probabilities, fold_data$y_test, "SVM")["accuracy"])
    }, numeric(1))
    expect_equal(chosen_svm$cv_accuracy, mean(fold_scores))
  }
  expect_true(all(parallel$mean_summary$replicates == 2L))
  for (i in seq_len(nrow(parallel$mean_summary))) {
    summary <- parallel$mean_summary[i, ]
    rows <- parallel$results[parallel$results$dataset == summary$dataset &
                               parallel$results$method == summary$method, ]
    expect_equal(summary$mean_accuracy, mean(rows$accuracy))
    expect_equal(summary$sd_accuracy, sd(rows$accuracy))
    expect_equal(summary$mean_balanced_accuracy, mean(rows$balanced_accuracy))
    expect_equal(summary$mean_fit_predict_seconds, mean(rows$fit_predict_seconds))
  }
  env$benchmark <- parallel
  graphics_file <- tempfile(fileext = ".pdf")
  grDevices::pdf(graphics_file)
  on.exit({
    grDevices::dev.off()
    unlink(graphics_file)
  }, add = TRUE)
  invisible(capture.output(for (expr in as.list(script)[-(seq_len(end))]) eval(expr, env)))
  expect_true(all(c("SVM", "XGBoost") %in% colnames(env$relative_accuracy)))
  expect_true(all(c("SVM_seconds", "XGBoost_seconds") %in% colnames(env$combined)))
  expect_equal(env$average_ranks,
               rowMeans(apply(-parallel$mean_results, 1L, rank, ties.method = "average")))
})
