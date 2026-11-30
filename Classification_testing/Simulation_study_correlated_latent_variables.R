for (package in c("thiessen", "AddiVortes", "BART", "bartisan", "ranger", "progressr")) {
  if (!requireNamespace(package, quietly = TRUE)) {
    stop("Install the ", package, " package before running the simulation.")
  }
}
if (getNamespaceVersion("AddiVortes") < "1.0.0") {
  stop("Classification requires AddiVortes >= 1.0.0. ",
       "Run install.packages('AddiVortes') and restart R.")
}
addi_dll <- getNamespaceInfo(asNamespace("AddiVortes"), "DLLs")[["AddiVortes"]]
if (is.null(addi_dll) ||
    !identical(addi_dll, getLoadedDLLs()[["AddiVortes"]]) ||
    !all(c("addi_vortes_mcmc_cpp", "addi_vortes_predict_cpp") %in%
         names(getDLLRegisteredRoutines(addi_dll)$.Call))) {
  stop("The loaded AddiVortes native library is missing classification routines. ",
       "Restart R completely and rerun the script.")
}
if (!all(c("categorical_outcome", "core_experimental") %in%
         getNamespaceExports("thiessen")) || !thiessen::core_experimental()) {
  stop("Install the local thiessen package with THIESSEN_EXPERIMENTAL=1.")
}
if (!"x_test" %in% names(formals(getS3method(
  "thiessen", "default", envir = asNamespace("thiessen")
)))) {
  stop("The installed thiessen package does not support x_test.")
}

# Generate nonlinear multiclass data with correlated latent errors.
simulate_multiclass_omega <- function(n, K, p, Omega, signal = 1, seed = NULL) {
  if (length(K) != 1L || !is.numeric(K) || !is.finite(K) ||
      K < 3L || K != floor(K)) {
    stop("K must be an integer of at least 3.")
  }
  if (length(p) != 1L || !is.numeric(p) || !is.finite(p) ||
      p < 4L || p != floor(p)) {
    stop("p must be an integer of at least 4.")
  }
  if (length(n) != 1L || !is.numeric(n) || !is.finite(n) ||
      n < 1L || n != floor(n)) {
    stop("n must be a positive integer.")
  }
  if (length(signal) != 1L || !is.numeric(signal) || !is.finite(signal)) {
    stop("signal must be one finite number.")
  }
  d <- K - 1L
  if (!is.matrix(Omega) || !is.numeric(Omega) ||
      !all(dim(Omega) == c(d, d)) || any(!is.finite(Omega)) ||
      !isSymmetric(Omega, tol = 1e-10)) {
    stop("Omega must be a finite symmetric (K - 1) by (K - 1) matrix.")
  }
  Omega <- (Omega + t(Omega)) / 2
  if (any(eigen(Omega, symmetric = TRUE, only.values = TRUE)$values <= 0)) {
    stop("Omega must be positive definite.")
  }
  Omega <- d * Omega / sum(diag(Omega))
  if (!is.null(seed)) set.seed(seed)

  # Match Thiessen's normalized Helmert contrast basis.
  H <- -stats::contr.helmert(K)
  H <- sweep(H, 2L, sqrt(colSums(H^2)), "/")
  X <- matrix(rnorm(n * p), nrow = n, ncol = p)
  colnames(X) <- paste0("X", seq_len(p))
  F <- matrix(0, nrow = n, ncol = d)
  for (q in seq_len(d)) {
    a <- (q - 1L) %% p + 1L
    b <- q %% p + 1L
    c <- (q + 1L) %% p + 1L
    e <- (q + 2L) %% p + 1L
    F[, q] <- signal * (1.2 * sin(X[, a]) + 0.7 * X[, b] * X[, c] -
                          0.45 * (X[, e]^2 - 1))
  }
  errors <- matrix(rnorm(n * d), nrow = n, ncol = d) %*% chol(Omega)
  utilities <- (F + errors) %*% t(H)
  Y <- factor(max.col(utilities, ties.method = "first"),
              levels = seq_len(K), labels = paste0("Class_", seq_len(K)))
  list(X = X, Y = Y, Omega = Omega)
}




# Fixed simulation and model settings.
K <- 4L
rho <- 0                    # AR(1) correlation between latent contrasts
latent_variances <- seq(1, 1, length.out = K - 1L) # Relative variances
n_train <- 200L
n_test <- 200L
p <- 10L
signal <- 1
data_seed <- 10001L
fit_seed <- 20001L

# Generate one dataset and use the same train/test split for all methods.
if (length(latent_variances) != K - 1L || !is.numeric(latent_variances) ||
    any(!is.finite(latent_variances)) || any(latent_variances <= 0)) {
  stop("latent_variances must contain K - 1 positive finite values.")
}
if (length(rho) != 1L || !is.numeric(rho) || !is.finite(rho) || abs(rho) >= 1) {
  stop("rho must be a finite number strictly between -1 and 1.")
}
latent_correlation <- outer(seq_len(K - 1L), seq_len(K - 1L),
                            function(i, j) rho^abs(i - j))
Omega <- latent_correlation * outer(sqrt(latent_variances), sqrt(latent_variances))
simulation <- simulate_multiclass_omega(
  n = n_train + n_test, K = K, p = p, Omega = Omega,
  signal = signal, seed = data_seed
)
X_train <- simulation$X[seq_len(n_train), , drop = FALSE]
Y_train <- simulation$Y[seq_len(n_train)]
X_test <- simulation$X[n_train + seq_len(n_test), , drop = FALSE]
Y_test <- simulation$Y[n_train + seq_len(n_test)]
print(table(Y_train))
cat("True latent covariance (trace normalized to K - 1):\n")
print(round(simulation$Omega, 3))
true_correlation <- cov2cor(simulation$Omega)
print(round(true_correlation, 3))
H <- -contr.helmert(K)
H <- sweep(H, 2, sqrt(colSums(H^2)), "/")

class_error_correlation <- cov2cor(H %*% simulation$Omega %*% t(H))
dimnames(class_error_correlation) <- list(levels(simulation$Y), levels(simulation$Y))

print(round(class_error_correlation, 3))

# Burn-in and retained draws are per chain. Threads limit simultaneous chains.
# Multiple chains for AddiVortes, BART or bartisan require future and future.apply.
thiessen_tessellations <- 200L
thiessen_burn_in <- 2500L
thiessen_draws <- 2500L
thiessen_chains <- 1L
thiessen_threads <- 1L
AddiVortes_tessellations <- 200L    # Per latent dimension, so K - 1 ensembles
AddiVortes_burn_in <- 250L
AddiVortes_draws <- 250L
AddiVortes_chains <- 4L
AddiVortes_threads <- 4L
bart_trees <-200L
bart_burn_in <- 2500L
bart_draws <- 2500L
bart_chains <- 4L
bart_threads <- 4L
bartisan_trees <- 200L              # Per non-reference class
bartisan_burn_in <- 250L
bartisan_draws <- 250L             # Retained per chain
bartisan_chains <- 1L
bartisan_threads <- 1L
bartisan_probability_replicates <- 200L # Monte Carlo draws for probabilities
rf_trees <- 500L

# Thiessen prior hyperparameters
thiessen_k <- 1             # Larger values shrink class probabilities more
thiessen_lambda_c <- 5        # Prior rate for the number of cell centres
thiessen_omega <- NULL      # Dimension prior; NULL uses min(3, p)

chain_settings <- c(thiessen_chains, thiessen_threads, AddiVortes_chains,
                    AddiVortes_threads, bart_chains, bart_threads,
                    bartisan_chains, bartisan_threads)
if (length(chain_settings) != 8L || !is.numeric(chain_settings) ||
    any(!is.finite(chain_settings)) || any(chain_settings < 1) ||
    any(chain_settings != floor(chain_settings))) {
  stop("Chain and thread settings must each be a positive whole number.")
}
if (any(c(AddiVortes_chains, bart_chains, bartisan_chains) > 1L)) {
  for (package in c("future", "future.apply")) {
    if (!requireNamespace(package, quietly = TRUE)) {
      stop("Install the ", package, " package to run multiple chains.")
    }
  }
}

with_chain_workers <- function(chains, threads, expr) {
  if (chains == 1L) return(force(expr))
  previous_plan <- future::plan()
  on.exit(future::plan(previous_plan), add = TRUE)
  future::plan(future::multisession, workers = min(chains, threads))
  force(expr)
}

run_independent_chains <- function(chains, threads, fit, seed) {
  if (chains == 1L) return(list(fit(1L)))
  with_chain_workers(chains, threads, future.apply::future_lapply(
    seq_len(chains), fit, future.seed = seed
  ))
}



if (any(table(Y_train) == 0L)) {
  stop("Every class must occur in the training data to fit the classifiers.")
}

# Thiessen: categorical classification with identity Helmert-contrast covariance.
control <- thiessen::thiessen_control(
  outcome = thiessen::categorical_outcome(categories = K),
  mean_params = thiessen::term_params(
    tessellations = thiessen_tessellations,
    k = thiessen_k,
    lambda_c = thiessen_lambda_c,
    structure = thiessen::structure_params(omega = thiessen_omega)
  ),
  general_params = thiessen::general_params(
    burn_in = thiessen_burn_in, draws = thiessen_draws
  )
)
fit_thiessen_with_progress <- function(...) {
  previous_options <- options(progressr.enable = TRUE)
  on.exit(options(previous_options), add = TRUE)
  progressr::with_progress(
    thiessen::thiessen(...),
    handlers = progressr::handler_txtprogressbar(clear = FALSE),
    enable = TRUE
  )
}
set.seed(fit_seed)
time_thiessen <- system.time({
  Model_AddiVortes <- fit_thiessen_with_progress(
    X_train, Y_train, x_test = X_test, control = control,
    chains = thiessen_chains, threads = thiessen_threads, seed = fit_seed
  )
  probabilities_thiessen <- predict(Model_AddiVortes, type = "probs")
})[["elapsed"]]
probabilities_thiessen <- probabilities_thiessen[, levels(Y_train), drop = FALSE]

# CRAN AddiVortes: multinomial probit with independent baseline-class contrasts.
set.seed(fit_seed)
time_cran <- system.time({
  addi_fits <- run_independent_chains(
    AddiVortes_chains, AddiVortes_threads, function(chain) {
      model <- AddiVortes::AddiVortes(
        y = Y_train, x = X_train, m = AddiVortes_tessellations,
        totalMCMCIter = AddiVortes_burn_in + AddiVortes_draws,
        mcmcBurnIn = AddiVortes_burn_in, thinning = 1L, showProgress = TRUE
      )
      probability <- predict(model, newdata = X_test, type = "response",
                             showProgress = TRUE)
      list(model = model, probability = probability)
    }, fit_seed
  )
})[["elapsed"]]
Model_AddiVortes_CRAN_chains <- lapply(addi_fits, `[[`, "model")
# The individual fits remain available for chain diagnostics.
Model_AddiVortes_CRAN <- Model_AddiVortes_CRAN_chains[[1L]]
probabilities_cran_chains <- lapply(addi_fits, function(fit) {
  probability <- fit$probability
  if (!is.matrix(probability) || !all(dim(probability) == c(n_test, K)) ||
      !setequal(colnames(probability), levels(Y_train))) {
    stop("CRAN AddiVortes returned unexpected class probabilities.")
  }
  probability[, levels(Y_train), drop = FALSE]
})
probabilities_cran <- Reduce(`+`, probabilities_cran_chains) / AddiVortes_chains

# BART: multinomial classification.
set.seed(fit_seed)
time_bart <- system.time({
  Model_BART_chains <- run_independent_chains(
    bart_chains, bart_threads, function(chain) {
      BART::mbart(
        x.train = X_train, y.train = as.integer(Y_train), x.test = X_test,
        ntree = bart_trees, nskip = bart_burn_in, ndpost = bart_draws,
        keepevery = 1L, mc.cores = 1L, seed = fit_seed
      )
    }, fit_seed
  )
  probabilities_bart_chains <- lapply(Model_BART_chains, function(model) {
    if (length(model$prob.test.mean) != n_test * K) {
      stop("BART returned an unexpected number of class probabilities.")
    }
    matrix(model$prob.test.mean, nrow = n_test, byrow = TRUE,
           dimnames = list(NULL, levels(Y_train)))
  })
  probabilities_bart <- Reduce(`+`, probabilities_bart_chains) / bart_chains
})[["elapsed"]]
Model_BART <- Model_BART_chains[[1L]]

# bartisan: multinomial probit BART with a sampled latent covariance.
set.seed(fit_seed)
time_bartisan <- system.time({
  Model_bartisan <- with_chain_workers(bartisan_chains, bartisan_threads,
    bartisan::bartisan(
    Y ~ ., data = data.frame(Y = Y_train, X_train),
    family = bartisan::multinomial(
      link = "probit", reference = levels(Y_train)[1L],
      replicates = bartisan_probability_replicates
    ),
    num_trees = bartisan_trees, num_burn = bartisan_burn_in,
    num_draws = bartisan_draws, chains = bartisan_chains, verbose = TRUE
  ))
  probabilities_bartisan <- predict(
    Model_bartisan, newdata = as.data.frame(X_test), type = "prob"
  )
})[["elapsed"]]
if (!is.matrix(probabilities_bartisan) ||
    !all(dim(probabilities_bartisan) == c(n_test, K)) ||
    !setequal(colnames(probabilities_bartisan), levels(Y_train))) {
  stop("bartisan returned unexpected class probabilities.")
}
probabilities_bartisan <- probabilities_bartisan[, levels(Y_train), drop = FALSE]

# Convert each reference-class covariance draw to the simulation's Helmert basis.
bartisan_sigma_draws <- Model_bartisan$aux
sigma_names <- unlist(lapply(seq_len(K - 1L), function(i) {
  paste0("sigma", i, seq_len(i))
}), use.names = FALSE)
if (!is.matrix(bartisan_sigma_draws) ||
    nrow(bartisan_sigma_draws) != bartisan_draws * bartisan_chains ||
    !identical(colnames(bartisan_sigma_draws), sigma_names) ||
    any(!is.finite(bartisan_sigma_draws))) {
  stop("bartisan returned unexpected covariance draws.")
}
bartisan_A_inverse <- solve(sweep(H[-1L, , drop = FALSE], 2L, H[1L, ], "-"))
bartisan_Omega_draws <- array(0, c(K - 1L, K - 1L, nrow(bartisan_sigma_draws)))
for (draw in seq_len(nrow(bartisan_sigma_draws))) {
  Sigma <- matrix(0, K - 1L, K - 1L)
  position <- 1L
  for (i in seq_len(K - 1L)) {
    for (j in seq_len(i)) {
      Sigma[i, j] <- Sigma[j, i] <- bartisan_sigma_draws[draw, position]
      position <- position + 1L
    }
  }
  transformed <- bartisan_A_inverse %*% Sigma %*% t(bartisan_A_inverse)
  bartisan_Omega_draws[, , draw] <- (K - 1L) * transformed / sum(diag(transformed))
}
bartisan_Omega_estimate <- apply(bartisan_Omega_draws, c(1L, 2L), mean)
cat("bartisan posterior mean Omega in Helmert coordinates (trace normalized):\n")
print(round(bartisan_Omega_estimate, 3))

# Random forest: probability predictions.
set.seed(fit_seed)
time_rf <- system.time({
  Model_RF <- ranger::ranger(
    Y ~ ., data = data.frame(Y = Y_train, X_train), probability = TRUE,
    num.trees = rf_trees, num.threads = 1L, seed = fit_seed
  )
  probabilities_rf <- predict(
    Model_RF, data = as.data.frame(X_test), num.threads = 1L
  )$predictions
})[["elapsed"]]
probabilities_rf <- probabilities_rf[, levels(Y_train), drop = FALSE]

# Compare accuracy, log loss, multiclass Brier score and elapsed time.
probabilities <- list(
  Thiessen = probabilities_thiessen,
  AddiVortes_CRAN = probabilities_cran,
  BART = probabilities_bart,
  bartisan = probabilities_bartisan,
  RandomForest = probabilities_rf
)
truth <- as.integer(Y_test)
observed <- cbind(seq_along(truth), truth)
one_hot <- matrix(0, nrow = n_test, ncol = K)
one_hot[observed] <- 1
scores <- t(vapply(probabilities, function(probability) {
  if (any(!is.finite(probability)) || any(probability < 0) ||
      any(probability > 1) || any(abs(rowSums(probability) - 1) > 1e-6)) {
    stop("A model returned invalid class probabilities.")
  }
  c(
    accuracy = mean(max.col(probability, ties.method = "first") == truth),
    log_loss = -mean(log(pmax(probability[observed], 1e-15))),
    brier = mean(rowSums((probability - one_hot)^2))
  )
}, numeric(3)))
results <- data.frame(
  method = rownames(scores), scores,
  fit_predict_seconds = c(time_thiessen, time_cran, time_bart, time_bartisan, time_rf),
  row.names = NULL
)
print(results)
