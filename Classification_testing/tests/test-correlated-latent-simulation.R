script <- parse(file.path("..", "Simulation_study_correlated_latent_variables.R"))
simulation <- new.env(parent = globalenv())
generator <- Filter(function(expr) {
  is.call(expr) && identical(expr[[1L]], as.name("<-")) &&
    identical(expr[[2L]], as.name("simulate_multiclass_omega"))
}, as.list(script))
stopifnot(length(generator) == 1L)
eval(generator[[1L]], simulation)

test_that("a missing AddiVortes native library fails before fitting", {
  skip_if_not_installed("thiessen")
  skip_if_not_installed("AddiVortes", minimum_version = "1.0.0")
  skip_if_not_installed("BART")
  skip_if_not_installed("bartisan")
  skip_if_not_installed("ranger")
  skip_if_not_installed("progressr")
  env <- new.env(parent = globalenv())
  env$getLoadedDLLs <- function() list()
  eval(script[[1L]], env)
  eval(script[[2L]], env)
  eval(script[[3L]], env)
  expect_error(eval(script[[4L]], env),
               "native library.*Restart R")
})

test_that("the generator uses a normalized covariance and Thiessen's basis", {
  omega <- matrix(c(1, 0.6, 0.6, 2), 2)
  actual <- simulation$simulate_multiclass_omega(300L, 3L, 4L, omega, seed = 12L)
  repeat_sim <- simulation$simulate_multiclass_omega(300L, 3L, 4L, omega, seed = 12L)
  expect_identical(actual, repeat_sim)
  expect_equal(sum(diag(actual$Omega)), 2)
  expect_equal(actual$Omega, 2 * omega / sum(diag(omega)))

  set.seed(12L)
  x <- matrix(rnorm(300L * 4L), nrow = 300L, ncol = 4L)
  colnames(x) <- paste0("X", 1:4)
  mean <- cbind(
    1.2 * sin(x[, 1]) + 0.7 * x[, 2] * x[, 3] - 0.45 * (x[, 4]^2 - 1),
    1.2 * sin(x[, 2]) + 0.7 * x[, 3] * x[, 4] - 0.45 * (x[, 1]^2 - 1)
  )
  errors <- matrix(rnorm(300L * 2L), nrow = 300L) %*% chol(actual$Omega)
  H <- rbind(c(1 / sqrt(2), 1 / sqrt(6)),
             c(-1 / sqrt(2), 1 / sqrt(6)),
             c(0, -2 / sqrt(6)))
  expected <- max.col((mean + errors) %*% t(H), ties.method = "first")
  expect_identical(actual$X, x)
  expect_identical(as.integer(actual$Y), expected)
  expect_identical(levels(actual$Y), paste0("Class_", 1:3))
  equal <- simulation$simulate_multiclass_omega(300L, 3L, 4L, diag(2), seed = 12L)
  expect_identical(actual$X, equal$X)
  expect_true(any(actual$Y != equal$Y))
  expect_error(simulation$simulate_multiclass_omega(30, 2, 4, diag(1)))
  expect_error(simulation$simulate_multiclass_omega(30, 3, 3, diag(2)))
  expect_error(simulation$simulate_multiclass_omega(30, 3, 4, matrix(1, 2, 2)))
  expect_error(simulation$simulate_multiclass_omega(30, 3, 4, diag(3)))
})

test_that("the single-run script fits and scores all five methods", {
  skip_if_not_installed("thiessen")
  skip_if_not_installed("AddiVortes", minimum_version = "1.0.0")
  skip_if_not_installed("BART")
  skip_if_not_installed("bartisan")
  skip_if_not_installed("ranger")
  skip_if_not_installed("progressr")
  skip_if_not_installed("future")
  skip_if_not_installed("future.apply")
  skip_if_not(thiessen::core_experimental())
  for (K in c(3L, 10L)) {
    env <- new.env(parent = globalenv())
    settings <- list(
      K = K, n_train = 160L, n_test = 40, p = 4L,
      latent_variances = seq(0.5, 1.5, length.out = K - 1L),
      thiessen_tessellations = 2L, thiessen_burn_in = 1L, thiessen_draws = 2L,
      thiessen_chains = if (K == 3L) 2L else 1L,
      thiessen_threads = if (K == 3L) 2L else 1L,
      thiessen_k = 6, thiessen_lambda_c = 2, thiessen_omega = 1.5,
      AddiVortes_tessellations = 2L, AddiVortes_burn_in = 1L,
      AddiVortes_draws = 2L,
      AddiVortes_chains = if (K == 3L) 2L else 1L,
      AddiVortes_threads = if (K == 3L) 2L else 1L,
      bart_trees = 3L, bart_burn_in = 1L, bart_draws = 2L,
      bart_chains = if (K == 3L) 2L else 1L,
      bart_threads = if (K == 3L) 2L else 1L,
      bartisan_trees = 3L, bartisan_burn_in = 1L, bartisan_draws = 2L,
      bartisan_chains = if (K == 3L) 2L else 1L,
      bartisan_threads = if (K == 3L) 2L else 1L,
      bartisan_probability_replicates = 20L,
      rf_trees = 10L
    )
    invisible(capture.output(for (expr in script) {
      if (is.call(expr) && identical(expr[[1L]], as.name("<-")) &&
          identical(expr[[2L]], as.name("time_thiessen"))) {
        previous_progress_option <- getOption("progressr.enable")
        progress_output <- capture.output(eval(expr, env), type = "message")
        expect_match(paste(progress_output, collapse = ""), "100%")
        expect_identical(getOption("progressr.enable"), previous_progress_option)
      } else if (is.call(expr) && identical(expr[[1L]], as.name("<-")) &&
          is.symbol(expr[[2L]]) && as.character(expr[[2L]]) %in% names(settings)) {
        assign(as.character(expr[[2L]]), settings[[as.character(expr[[2L]])]], env)
      } else {
        eval(expr, env)
      }
    }))
    expect_identical(env$results$method,
                     c("Thiessen", "AddiVortes_CRAN", "BART", "bartisan",
                       "RandomForest"))
    expect_equal(diag(env$simulation$Omega),
                 seq(0.5, 1.5, length.out = K - 1L))
    expect_equal(sum(diag(env$simulation$Omega)), K - 1L)
    expect_equal(unname(cov2cor(env$simulation$Omega)),
                 unname(env$latent_correlation))
    expect_equal(nrow(env$results), 5L)
    expect_equal(env$control$mean_params$k, 6)
    expect_equal(env$control$mean_params$lambda_c, 2)
    expect_equal(env$control$mean_params$structure$omega, 1.5)
    expect_identical(env$Model_AddiVortes_CRAN$task, "multinomial")
    expect_identical(env$Model_AddiVortes_CRAN$classLevels, levels(env$Y_train))
    expect_equal(env$Model_AddiVortes_CRAN$mPerLatent, 2L)
    expect_length(env$Model_AddiVortes_CRAN$posteriorTess, 2L)
    expect_equal(env$Model_AddiVortes$n_chains, env$thiessen_chains)
    expect_length(env$Model_AddiVortes_CRAN_chains, env$AddiVortes_chains)
    expect_length(env$Model_BART_chains, env$bart_chains)
    expect_equal(env$probabilities_cran,
                 Reduce(`+`, env$probabilities_cran_chains) / env$AddiVortes_chains)
    expect_equal(env$probabilities_bart,
                 Reduce(`+`, env$probabilities_bart_chains) / env$bart_chains)
    expect_equal(nrow(env$bartisan_sigma_draws), 2L * env$bartisan_chains)
    expect_equal(dim(env$bartisan_Omega_draws),
                 c(K - 1L, K - 1L, 2L * env$bartisan_chains))
    expect_equal(sum(diag(env$bartisan_Omega_estimate)), K - 1L)
    A <- sweep(env$H[-1L, , drop = FALSE], 2L, env$H[1L, ], "-")
    for (draw in seq_len(nrow(env$bartisan_sigma_draws))) {
      sigma <- matrix(0, K - 1L, K - 1L)
      position <- 1L
      for (i in seq_len(K - 1L)) for (j in seq_len(i)) {
        sigma[i, j] <- sigma[j, i] <- env$bartisan_sigma_draws[draw, position]
        position <- position + 1L
      }
      recovered <- A %*% env$bartisan_Omega_draws[, , draw] %*% t(A)
      recovered <- (K - 1L) * recovered / sum(diag(recovered))
      expect_equal(unname(recovered), unname(sigma), tolerance = 1e-8)
      expect_gt(min(eigen(env$bartisan_Omega_draws[, , draw],
                          symmetric = TRUE)$values), 0)
    }
    expect_equal(env$Model_RF$num.trees, 10L)
    expect_true(all(is.finite(as.matrix(env$results[, -1L]))))
    for (i in seq_along(env$probabilities)) {
      probability <- env$probabilities[[i]]
      expect_identical(dim(probability), c(40L, K))
      expect_identical(colnames(probability), levels(env$Y_train))
      expect_equal(rowSums(probability), rep(1, 40L))
      expect_equal(env$results$accuracy[i],
                   mean(max.col(probability, ties.method = "first") == env$truth))
      expect_equal(env$results$log_loss[i],
                   -mean(log(pmax(probability[env$observed], 1e-15))))
      expect_equal(env$results$brier[i],
                   mean(rowSums((probability - env$one_hot)^2)))
    }

    if (env$bart_chains == 1L) {
      set.seed(env$fit_seed)
      invisible(capture.output(thiessen_reference <- thiessen::thiessen(
        env$X_train, env$Y_train, x_test = env$X_test, control = env$control,
        chains = env$thiessen_chains, threads = env$thiessen_threads,
        seed = env$fit_seed
      )))
      expect_equal(env$probabilities_thiessen,
                   predict(thiessen_reference, type = "probs")[
                     , levels(env$Y_train), drop = FALSE])
      set.seed(env$fit_seed)
      invisible(capture.output(reference <- BART::mbart(
        x.train = env$X_train, y.train = as.integer(env$Y_train), x.test = env$X_test,
        ntree = 3L, nskip = 1L, ndpost = 2L, keepevery = 1L,
        mc.cores = 1L, seed = env$fit_seed
      )))
      expect_equal(env$probabilities_bart,
                   matrix(reference$prob.test.mean, nrow = 40L, byrow = TRUE,
                          dimnames = list(NULL, levels(env$Y_train))))
      set.seed(env$fit_seed)
      invisible(capture.output({
        addi_reference <- AddiVortes::AddiVortes(
          y = env$Y_train, x = env$X_train, m = 2L,
          totalMCMCIter = 3L, mcmcBurnIn = 1L, thinning = 1L,
          showProgress = FALSE
        )
        addi_probability <- predict(addi_reference, newdata = env$X_test,
                                    type = "response", showProgress = FALSE)
      }))
      expect_equal(env$probabilities_cran, addi_probability)
    }

    if (K == 3L) {
      expect_false(identical(env$probabilities_cran_chains[[1L]],
                             env$probabilities_cran_chains[[2L]]))
      expect_false(identical(env$probabilities_bart_chains[[1L]],
                             env$probabilities_bart_chains[[2L]]))
      set.seed(env$fit_seed)
      invisible(capture.output(bartisan_sequential <- env$with_chain_workers(
        2L, 1L, bartisan::bartisan(
          Y ~ ., data = data.frame(Y = env$Y_train, env$X_train),
          family = bartisan::multinomial(
            link = "probit", reference = levels(env$Y_train)[1L], replicates = 20L
          ),
          num_trees = 3L, num_burn = 1L, num_draws = 2L, chains = 2L
        )
      )))
      expect_equal(env$Model_bartisan$aux, bartisan_sequential$aux)
      fit <- function(chain) stats::rnorm(10L)
      original_plan <- class(future::plan())
      sequential <- env$run_independent_chains(2L, 1L, fit, 123L)
      parallel <- env$run_independent_chains(2L, 2L, fit, 123L)
      expect_identical(sequential, parallel)
      expect_false(identical(parallel[[1L]], parallel[[2L]]))
      expect_error(suppressWarnings(env$run_independent_chains(
        2L, 2L, function(chain) stop("chain failed"), 123L
      )), "chain failed")
      expect_identical(class(future::plan()), original_plan)
    }
  }
})
