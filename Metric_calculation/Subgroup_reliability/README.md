## Subgroup reliability analysis

This directory contains the evaluation pipeline for assessing MIRACLE-C and comparator models across clinically relevant patient subgroups in the held-out, outcome enriched test split. The analysis examines discrimination, probability accuracy, calibration and clinical decision utility, together with sampling uncertainty and paired model differences.

### Overview of the files

| File | Description |
|:---|:---|
| [`aligned_predictions_generator.py`](aligned_predictions_generator.py) | Combines saved model predictions into a patient level CSV and exports clinical metadata. |
| [`categorical_decode_grouping_script.py`](categorical_decode_grouping_script.py) | Decodes clinical categorical variables and derives subgroup definitions from the 17 clinical features. |
| [`subgroup_analysis.py`](subgroup_analysis.py) | Computes subgroup metrics, percentile bootstrap confidence intervals, paired differences and forest plots. |
| [`better_forest_plot.py`](better_forest_plot.py) | Generates additional better AUROC and paired ΔAUROC forest plots from the saved results. |
| [`config.json`](config.json) | Specifies input paths, model columns, subgroup definitions to evaluate, thresholds, prevalence and bootstrap settings. |
| [`data/`](data/) | Contains the clinical feature list, categorical vocabulary and output directory for subgroup reliability. |

### Evaluation methodology

- **Subgroups:** Age, recorded gender, BMI, FEV1, DLCO, smoking status and pack-years, prior cardiothoracic surgery, preoperative chemotherapy and radiation, ECOG, ASA, tumor size, clinical T/N/M stage, and surgical procedure. Each feature is evaluated separately. Main forest plots focus on age, recorded gender, FEV1, DLCO, and procedure.
- **Discrimination:** Unweighted AUROC and maximum sensitivity at empirical subgroup FPR ≤ 0.20 and 0.30.
- **Probability accuracy and calibration:** Prevalence weighted Brier score, log-loss, five-bin ECE, mean predicted risk, observed-minus-predicted risk, and, where estimable, calibration-in-the-large (CITL), joint calibration intercept and slope.
- **Clinical utility:** Net benefit, net benefit relative to treat-all and net interventions avoided per 100 patients at predicted risk thresholds of 0.10, 0.20 and 0.30.
- **Prevalence adjustment:** Full test outcome weights standardize estimates to the source-cohort PPC prevalence (812/3094, approximately 26.24%). These same weights are retained within each subgroup. Subgroup prevalence is not forced to equal the overall prevalence.
- **Uncertainty:** 2,000 outcome stratified patient-level bootstrap replicates (seed 2026), shared across models and subgroups, with 95% percentile confidence intervals and paired differences (MIRACLE-C minus comparator).

By default, non missing subgroups require at least 30 patients and 10 patients per outcome class. Regression based calibration is restricted to configured models (MIRACLE-C by default), with at least 70 patients and 25 per class. Confidence intervals are flagged when too few valid bootstrap estimates are available.

### Outputs

| Output | Description |
|:---|:---|
| `subgroup_main_table.csv` | Compact summary of selected metrics and main subgroups. |
| `*.png` | Forest plots for estimable metrics and model comparisons. |

### Interpretation and data availability

Subgroup specific ROC operating points are descriptive and do not represent a common deployed risk threshold. Optional fixed cutoffs must be supplied from validation split, never estimated on the held-out test split. Paired differences are exploratory, without multiplicity adjustment. They do not establish equivalence, fairness, or external validity. Intervals reflect test sample uncertainty conditional on fixed predictions and target prevalence, not uncertainty from model training.

Patient-level predictions and clinical metadata are not distributed because of patient privacy and institutional governance. Synthetic inputs may be used to test the pipeline but cannot reproduce clinically meaningful results.