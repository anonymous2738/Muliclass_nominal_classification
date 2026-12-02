save_simulation_plot <- function(name, expr, width = 6, height = 5) {
  if (length(width) != 1L || !is.numeric(width) || !is.finite(width) ||
      width <= 0 || length(height) != 1L || !is.numeric(height) ||
      !is.finite(height) || height <= 0) {
    stop("width and height must be positive finite numbers.")
  }
  output_dir <- file.path("Classification_testing", "simulation_plots")
  if (!dir.exists(output_dir) &&
      !dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)) {
    stop("Could not create simulation plot directory: ", output_dir)
  }

  path <- file.path(output_dir, paste0(name, ".pdf"))
  grDevices::pdf(path, width = width, height = height)
  on.exit(grDevices::dev.off(), add = TRUE)
  force(expr)
  invisible(path)
}
