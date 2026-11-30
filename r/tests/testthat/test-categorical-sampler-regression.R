test_that("categorical sampler retains the original seeded posterior states", {
  skip_if_not(core_experimental())
  skip_if_not(
    Sys.info()[["sysname"]] == "Linux" && R.version$arch == "x86_64",
    "the posterior state is bit-exact on x86_64-unknown-linux-gnu only"
  )
  set.seed(20261109, kind = "Mersenne-Twister", normal.kind = "Inversion",
           sample.kind = "Rejection")
  classes <- c(3L, 8L, 15L)
  datasets <- lapply(classes, function(k) {
    x <- matrix(runif(4000L), ncol = 10L)
    list(x = x, y = factor(rep(seq_len(k), length.out = nrow(x))), k = k)
  })

  test_that("a 30-class sampler retains its seeded posterior state", {
    skip_if_not(core_experimental())
    skip_if_not(
      Sys.info()[["sysname"]] == "Linux" && R.version$arch == "x86_64",
      "the posterior state is bit-exact on x86_64-unknown-linux-gnu only"
    )
    x <- matrix(((seq_len(4000L) * 37) %% 997) / 997, ncol = 10L)
    y <- factor(rep(seq_len(30L), length.out = nrow(x)))
    control <- thiessen_control(
      outcome = categorical_outcome(categories = 30L), tessellations = 50L,
      general_params = general_params(burn_in = 20L, draws = 25L)
    )
    fit <- thiessen(x, y, control, seed = 41L, chains = 1L)
    path <- tempfile()
    on.exit(unlink(path), add = TRUE)
    writeBin(fit$state$payload, path)
    expect_identical(unname(tools::md5sum(path)),
                     "474a59f3d05416c602e5fd26241dbc93")
  })
  expected <- c(
    "1262d283752a51ca343e28984bf037aa",
    "8ee07a0944b26d7dd23a9cd3f9d38fb1",
    "7d883332b8a2fc255244a8ff9d485e98"
  )
  path <- tempfile()
  on.exit(unlink(path), add = TRUE)
  for (i in seq_along(datasets)) {
    data <- datasets[[i]]
    control <- thiessen_control(
      outcome = categorical_outcome(categories = data$k),
      mean_params = term_params(
        tessellations = 15, k = 3, lambda_c = 4,
        structure = structure_params(omega = 3),
        geometry = geometry_params(sigma_c = 0.8)
      ),
      general_params = general_params(burn_in = 10, draws = 20)
    )
    fit <- thiessen(data$x, data$y, control, seed = 41, chains = 1)
    writeBin(fit$state$payload, path)
    expect_identical(unname(tools::md5sum(path)), expected[i],
                     info = paste(data$k, "classes"))
  }
})
