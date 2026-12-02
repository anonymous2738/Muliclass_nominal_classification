# Class-imbalance variant of the multiclass study. Run from the repository root
# with Rscript Classification_testing/Simulation_study_class_imbalance.R.
source(file.path("Classification_testing", "Simulation_Study.R"))

study_config$class_imbalance <- 3
study_config$output_dir <- file.path(
  "Classification_testing", "simulation_results", "class_imbalance"
)

study_results <- run_study()
plot_study(study_results)
print(aggregate(cbind(accuracy, balanced_accuracy, log_loss, brier,
                      train_min_class_prevalence, test_min_class_prevalence) ~
                  K + method,
                study_results$scores, mean))
