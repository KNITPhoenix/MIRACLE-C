# Evaluation scripts and results

- [`Discrimination/`](Discrimination/): AUROC and sensitivity at prespecified false positive rates.
- [`Calibration/`](Calibration/): Prevalence standardized Brier score, log-loss, ECE, calibration curve and regression based summaries.
- [`Decision Curve Analysis/`](Decision%20Curve%20Analysis/): Decision curve net benefit at fixed **predicted risk** thresholds and corresponding visualizations.
- [`Uncertainty/`](Uncertainty/): 95% CI calculation for all metrics.
- [`Subgroup Reliability/`](Subgroup_reliability/): Subgroup reliability performance on subgroups created using clinical features combinations.

These metrics require actual patient level probability outputs and binary PPC labels for scientific replication of the main manuscript. Those files are not included because of patient privacy and institutional governance. Synthetic data can exercise functions, but their performance metrics have **no clinical meaning**.

**Critical distinction:** 0.20 FPR in ROC analysis is *not* a predicted 20% risk threshold for DCA. Prevalence dependent metrics in the study were standardized to source cohort PPC prevalence 812/3094. Bootstrap intervals used patient level resampling with the design specified in Methods.