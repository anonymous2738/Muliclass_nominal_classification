class_imbalance_settings <- list(
  Balanced = c(1 / 3, 1 / 3, 1 / 3),
  Mild = c(0.50, 0.30, 0.20),
  Moderate = c(0.70, 0.20, 0.10),
  Severe = c(0.90, 0.08, 0.02)
)

class_imbalance_labels <- c(
  Balanced = "Balanced (1/3, 1/3, 1/3)",
  Mild = "Mild (0.50, 0.30, 0.20)",
  Moderate = "Moderate (0.70, 0.20, 0.10)",
  Severe = "Severe (0.90, 0.08, 0.02)"
)

plot_class_imbalance_scores <- function(scores, metric) {
  metric_labels <- c(
    accuracy = "Accuracy", mspe = "MSPE",
    mspe_class_1 = "Class 1 MSPE",
    mspe_class_2 = "Class 2 MSPE",
    mspe_class_3 = "Class 3 MSPE"
  )
  metric <- match.arg(metric, names(metric_labels))
  metric_label <- metric_labels[[metric]]
  addi_model <- if ("AddiVortes" %in% scores$model) {
    "AddiVortes"
  } else {
    "Thiessen"
  }
  is_mspe <- startsWith(metric, "mspe")
  models <- c(addi_model, "BART", if (is_mspe) "Prevalence")
  model_labels <- c("AddiVortes", "BART",
                    if (is_mspe) "Prevalence baseline")
  settings <- names(class_imbalance_settings)
  colours <- c("steelblue", "darkorange", "firebrick", "darkorchid")
  model_centres <- seq_along(models)
  offsets <- seq(-0.3, 0.3, length.out = length(settings))
  positions <- rep(model_centres, each = length(settings)) +
    rep(offsets, times = length(models))

  old_par <- graphics::par(no.readonly = TRUE)
  on.exit(graphics::par(old_par), add = TRUE)
  graphics::par(mar = c(5, 4, 2, 1))
  values <- unlist(lapply(models, function(model) {
    lapply(settings, function(setting) {
      scores[[metric]][scores$model == model &
                         scores$class_imbalance == setting]
    })
  }), recursive = FALSE)
  graphics::boxplot(
    values, at = positions, xaxt = "n",
    col = rep(colours, times = length(models)),
    ylim = if (metric == "accuracy") c(0, 1) else NULL,
    ylab = metric_label, xlab = "", outline = FALSE
  )
  graphics::axis(1, at = model_centres, labels = model_labels)
  graphics::legend(
    if (is_mspe) "topleft" else "topright",
    legend = unname(class_imbalance_labels[settings]),
    fill = colours, title = "Target class proportions",
    bty = "n", cex = 0.68
  )
}

plot_class_imbalance_mspe_by_class <- function(scores) {
  for (metric in paste0("mspe_class_", 1:3)) {
    plot_class_imbalance_scores(scores, metric)
  }
}
