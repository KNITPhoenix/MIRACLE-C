# Post-hoc probability calibration of original MIRACLE variants

[`weighted_fitting_post_hoc_calibration.py`](weighted_fitting_post_hoc_calibration.py/) implements validation based comparison of calibration methods for original MIRACLE–DS, MIRACLE–Llama and MIRACLE–OpenBioLLM probabilities.

1. Provide **authorized** labels/logits/probabilities for the correct patient split.
2. Fit calibrators on validation split only. Ensure sample-weight definitions match the manuscript's intended source-cohort prevalence. Do not fit on held-out test outcomes.
3. Apply the fixed calibrator to test logits/probabilities and evaluate the **same** output conventions and prevalence weighting as MIRACLE-C.
4. Compare Brier score, log-loss, ECE, calibration-in-the-large, slope and clinical decision thresholds. AUROC should be unchanged by strictly monotone mappings.
5. Temperature scaling runs collapsed to near 0.5 in the study. Near constant predictions can make fitted calibration slopes or intercepts degenerate.

The file contains local path placeholders and should be run only after configuring paths, checking column names and verifying the correct model variant.